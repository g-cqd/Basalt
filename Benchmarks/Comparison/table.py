"""Prints what `bench.py measure` wrote as the head-to-head table.

`summarise.py` reads a different shape — the per-step list a decode probe
writes — so this reads the measurement record itself and reports, per model,
the ratio of Basalt's median to llama.cpp's for prefill and for a decode step.
Below one is a win, because both are *times*.
"""

import json
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "results/measurement.json"
record = json.load(open(path))

print("valid:", record.get("valid"), "| reasons:", record.get("invalid_reasons"))
for key in ("state_at_start", "state_at_end"):
    state = record.get("gate", {}).get(key)
    if state:
        print(
            key,
            {
                field: state.get(field)
                for field in (
                    "power_source",
                    "thermal_state",
                    "low_power_mode",
                    "load_1",
                    "probe_ratio",
                )
            },
        )
print()

by_model: dict[str, dict[str, dict]] = {}
for cell in record["cells"]:
    by_model.setdefault(cell["model"], {})[cell["engine"]] = cell

header = (
    f"{'model':<34} {'pp ms':>8} {'llama':>8} {'ratio':>7}   "
    f"{'tg ms':>8} {'llama':>8} {'ratio':>7}"
)
print(header)
print("-" * len(header))
wins = []
for model, engines in by_model.items():
    basalt, llama = engines.get("basalt"), engines.get("llama.cpp")
    if not basalt or not llama:
        print(f"{model:<34} missing {sorted(engines)}")
        continue

    def median(cell, field):
        return cell["warm"][field]["median"]

    pp = median(basalt, "prefill_seconds") * 1000
    lpp = median(llama, "prefill_seconds") * 1000
    tg = median(basalt, "decode_step_seconds") * 1000
    ltg = median(llama, "decode_step_seconds") * 1000
    print(
        f"{model:<34} {pp:>8.1f} {lpp:>8.1f} {pp / lpp:>7.3f}   "
        f"{tg:>8.3f} {ltg:>8.3f} {tg / ltg:>7.3f}"
    )
    if pp / lpp < 1:
        wins.append(f"{model} prefill {pp / lpp:.3f}")
    if tg / ltg < 1:
        wins.append(f"{model} decode {tg / ltg:.3f}")

print()
print("cells below 1.000 (Basalt faster):")
for win in wins:
    print("  ", win)

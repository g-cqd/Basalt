"""Prints what `bench.py measure` wrote as the head-to-head table.

`summarise.py` reads a different shape — the per-step list a decode probe
writes — so this reads the measurement record itself and reports, per model,
the ratio of Basalt's median to its opponent's for prefill and for a decode
step. Below one is a win, because both are *times*.

**The opponent is per row, not per table, and that is a property of the
engines.** llama.cpp has no safetensors reader and `mlx_lm.gguf` only exports,
so a GGUF row is Basalt against llama.cpp and an MLX row is Basalt against
mlx-lm. This script used to take `llama.cpp` from every row and print
`missing ['basalt', 'mlx-lm']` for the one row that had the other opponent —
which dropped the fairest comparison in the record, the one where the opponent
is the format's own reference implementation, out of the summary of it. The
opponent now comes from the cell, and the column says which it was.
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
    f"{'model':<34} {'vs':<10} {'pp ms':>8} {'them':>8} {'ratio':>7}   "
    f"{'tg ms':>8} {'them':>8} {'ratio':>7}"
)
print(header)
print("-" * len(header))
wins = []
for model, engines in by_model.items():
    basalt = engines.get("basalt")
    opponents = sorted(name for name in engines if name != "basalt")
    if not basalt or len(opponents) != 1:
        print(f"{model:<34} missing {sorted(engines)}")
        continue
    name = opponents[0]
    them = engines[name]

    def median(cell, field):
        return cell["warm"][field]["median"]

    pp = median(basalt, "prefill_seconds") * 1000
    tpp = median(them, "prefill_seconds") * 1000
    tg = median(basalt, "decode_step_seconds") * 1000
    ttg = median(them, "decode_step_seconds") * 1000
    print(
        f"{model:<34} {name:<10} {pp:>8.1f} {tpp:>8.1f} {pp / tpp:>7.3f}   "
        f"{tg:>8.3f} {ttg:>8.3f} {tg / ttg:>7.3f}"
    )
    if pp / tpp < 1:
        wins.append(f"{model} prefill {pp / tpp:.3f} vs {name}")
    if tg / ttg < 1:
        wins.append(f"{model} decode {tg / ttg:.3f} vs {name}")

print()
print("cells below 1.000 (Basalt faster):")
for win in wins:
    print("  ", win)
if not wins:
    print("   none")

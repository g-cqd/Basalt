#!/usr/bin/env python3
"""Print the shape and provenance of a result file without dumping the runs.

A measurement record carries every individual repetition, so `cat` is useless on
it. This shows the parts a reader checks first: whether it is valid, what it was
taken against, and what the harness thinks it measured.
"""

import json
import sys
from pathlib import Path


def fmt(stat: dict) -> str:
    """Median with an inter-quartile range, never a mean with a deviation.

    The spread is printed as an explicit q1-q3 interval rather than a +/- so
    that an asymmetric distribution -- which is what thermal throttling
    produces -- cannot be misread as a symmetric error bar.
    """
    if not stat or stat.get("n", 0) == 0:
        return "no data"
    return (
        f"median {stat['median'] * 1000:8.3f} ms   "
        f"IQR [{stat['q1'] * 1000:.3f}, {stat['q3'] * 1000:.3f}] ms   "
        f"n={stat['n']}"
    )


def fmt_joules(stat: dict) -> str:
    if not stat or stat.get("n", 0) == 0:
        return "no data"
    return (
        f"median {stat['median']:8.4f} J    "
        f"IQR [{stat['q1']:.4f}, {stat['q3']:.4f}] J    "
        f"n={stat['n']}"
    )


path = Path(sys.argv[1] if len(sys.argv) > 1 else "results/measurement.json")
d = json.loads(path.read_text())

print(f"=== {path.name} ===")
print("kind:", d.get("kind"))
if "valid" in d:
    print("valid:", d["valid"])
    for reason in d.get("invalid_reasons", []):
        print("  INVALID:", reason)

p = d["provenance"]
print("\n-- provenance --")
print("  basalt   :", p["basalt_commit"])
print("  llama.cpp:", p["llamacpp_commit"])
print("  os       :", p["os"]["product_version"], p["os"]["build_version"], p["os"]["machine"])
print("  flags    :", p["llamacpp_build_flags"])
for name, meta in p["models"].items():
    print(f"  model    : {Path(name).name} {meta['quantisation_from_name']} "
          f"{meta['bytes']} B sha256={meta['sha256'][:16]}...")

if d.get("kind") == "correctness":
    print("\n-- correctness --")
    print("  all_match:", d["all_match"])
    print("  basalt cannot load:", d.get("models_basalt_cannot_load"))
    for f in d["findings"]:
        if not f.get("basalt_supported", True):
            print(f"  {f['model']}: UNSUPPORTED ({f['basalt_refusal']})")
            continue
        print(f"  {f['model']}: text_match={f['generated_text_match']} "
              f"prompt_tokens_match={f['prompt_tokens_match']} "
              f"prompt={len(f['basalt_prompt_tokens'])} tokens/"
              f"{f['basalt_prompt_byte_count']} bytes "
              f"generated={len(f['basalt_generated_tokens'])} tokens/"
              f"{f['basalt_generated_byte_count']} bytes")
    sys.exit(0)

print("\n-- gate --")
print("  max_load_1:", d["gate"]["max_load_1"], " max_probe_ratio:", d["gate"]["max_probe_ratio"])
print("  idle:", f"{d['idle_watts']:.2f} W (spread "
      f"{d['idle_baseline']['relative_spread'] * 100:.0f}% of median)")
print("  soak:", f"{d['soak']['seconds']:.0f}s, {d['soak']['iterations']} iterations")

print("\n-- cells --")
for c in d["cells"]:
    print(f"  {c['engine']:10} {c['model']} ({c['quantisation']}) "
          f"reps={c['repetitions']} contaminated={c['any_contaminated']}")
    print(f"    ttft         : {fmt(c['warm']['time_to_first_token_seconds'])}"
          f"{'  [DERIVED]' if c['ttft_is_derived'] else ''}")
    print(f"    prefill      : {fmt(c['warm']['prefill_seconds'])}")
    print(f"    decode/token : {fmt(c['warm']['decode_step_seconds'])}"
          f"{'  [MEAN ONLY]' if c['decode_is_mean_only'] else ''}")
    # Printed next to it, always, so nobody quotes the line above without
    # seeing that the two engines' statistics are not the same statistic.
    print(f"    decode  mean : {fmt(c['warm']['decode_step_seconds_mean_matched'])}"
          f"  [mean on both engines]")
    e = c["energy"]
    if e.get("available"):
        print(f"    J/token gross: {fmt_joules(e['gross_joules_per_token'])}")
        print(f"    J/token net  : {fmt_joules(e['net_joules_per_token'])}  "
              f"(idle {e['idle_watts_subtracted']:.2f} W removed)")

print("\n-- caveats --")
for caveat in d["caveats"]:
    print("  *", caveat)

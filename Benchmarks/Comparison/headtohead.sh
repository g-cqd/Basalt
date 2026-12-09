#!/bin/bash
# Basalt against llama.cpp, alternated, on one quantisation, right now.
#
# The stored `measurement.json` was taken on another day, and this machine's GPU
# clock is not the same on every day -- so a comparison against a recorded number
# charges one engine for a thermal state the other never saw. Both engines are
# run here in the same minutes, alternating, exactly as `ab.sh` alternates two
# builds and for the same reason.
#
# The flags are `bench.py`'s, so that this measures the same configuration the
# gated harness does: raw completion, greedy three ways, fixed token count.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
MODEL="${MODEL:-/tmp/basalt-models/SmolLM2-135M-Instruct-Q4_0.gguf}"
REPS="${REPS:-5}"
TOKENS="${TOKENS:-64}"
LLAMA="${LLAMA:-/tmp/llamacpp/build/bin/llama-completion}"
# shellcheck source=env_state.sh
source "$HERE/env_state.sh"
env_snapshot before

for i in $(seq 1 "$REPS"); do
    "$ROOT/Benchmarks/.build/release/BasaltRun" --model "$MODEL" --prompt-file "$HERE/prompt-long.txt" \
        --tokens "$TOKENS" --ctx 1024 --prefill-chunk 512 --ignore-eos --measure-prefill \
        --json "/tmp/h2h-basalt-$i.json" >/dev/null 2>&1
    "$LLAMA" -m "$MODEL" -f "$HERE/prompt-long.txt" -no-cnv --no-escape \
        -n "$TOKENS" --temp 0 --top-k 1 -s 0 --ignore-eos \
        -c 1024 -b 512 -ub 512 -fa on -ngl 99 -t 4 --no-warmup \
        >"/tmp/h2h-llama-$i.txt" 2>&1
done

python3 - "$REPS" <<'PY'
import json, re, statistics, sys

reps = int(sys.argv[1])
decode, device, prefill, prefill_device = [], [], [], []
for i in range(1, reps + 1):
    with open(f"/tmp/h2h-basalt-{i}.json") as handle:
        record = json.load(handle)
    decode.append(statistics.median(record["timing"]["decode_step_seconds"]) * 1000)
    device.append(record["region"]["decode_device_seconds"] * 1000)
    prefill.append(record["timing"]["prefill_seconds"] * 1000)
    prefill_device.append(record["region"]["prefill_device_seconds"] * 1000)

llama_decode, llama_prefill = [], []
for i in range(1, reps + 1):
    text = open(f"/tmp/h2h-llama-{i}.txt").read()
    got = re.search(r"eval time\s*=\s*([\d.]+) ms /\s*(\d+) runs", text)
    if got:
        llama_decode.append(float(got.group(1)) / int(got.group(2)))
    got = re.search(r"prompt eval time\s*=\s*([\d.]+) ms /\s*(\d+) tokens", text)
    if got:
        llama_prefill.append(float(got.group(1)))

print(f"basalt     decode {statistics.median(decode):7.3f} ms wall / "
      f"{statistics.median(device):7.3f} ms device    "
      f"prefill {statistics.median(prefill):7.2f} / {statistics.median(prefill_device):7.2f} ms")
if llama_decode:
    print(f"llama.cpp  decode {statistics.median(llama_decode):7.3f} ms            "
          f"           prefill {statistics.median(llama_prefill):7.2f} ms")
PY
env_snapshot after

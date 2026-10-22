#!/bin/bash
# One configuration, several times, so a single noisy process does not decide a
# number. Prints one line per repetition and a median at the end.
#
# The machine this runs on is not idle, so wall time is an upper bound and
# device time is not: `decode_device_seconds` comes from the command buffer's own
# GPU clock and is unaffected by what else is scheduled. Both are printed for
# exactly that reason.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
MODEL="${MODEL:-/tmp/basalt-models/SmolLM2-135M-Instruct-Q4_0.gguf}"
REPS="${REPS:-5}"
TOKENS="${TOKENS:-64}"
EXTRA="${EXTRA:---measure-prefill}"

for i in $(seq 1 "$REPS"); do
    "$ROOT/Benchmarks/.build/release/BasaltRun" \
        --model "$MODEL" \
        --prompt-file "$HERE/prompt-long.txt" \
        --tokens "$TOKENS" --ctx 1024 --prefill-chunk 512 --ignore-eos \
        $EXTRA --json "/tmp/rep-$i.json" >/dev/null 2>&1
done

python3 - "$REPS" <<'PY'
import json, statistics, sys

reps = int(sys.argv[1])
decode, device, prefill, prefill_device = [], [], [], []
for i in range(1, reps + 1):
    with open(f"/tmp/rep-{i}.json") as handle:
        record = json.load(handle)
    decode.append(statistics.median(record["timing"]["decode_step_seconds"]) * 1000)
    device.append(record["region"]["decode_device_seconds"] * 1000)
    if record["timing"]["prefill_seconds"] is not None:
        prefill.append(record["timing"]["prefill_seconds"] * 1000)
    prefill_device.append(record["region"]["prefill_device_seconds"] * 1000)
    print(f"  rep {i}: decode {decode[-1]:7.3f} ms wall / {device[-1]:7.3f} ms device"
          + (f"   prefill {prefill[-1]:8.2f} / {prefill_device[-1]:8.2f}" if prefill else ""))

print(f"MEDIAN decode  wall {statistics.median(decode):7.3f} ms   "
      f"device {statistics.median(device):7.3f} ms   "
      f"host {statistics.median(decode) - statistics.median(device):7.3f} ms")
if prefill:
    print(f"MEDIAN prefill wall {statistics.median(prefill):7.2f} ms   "
          f"device {statistics.median(prefill_device):7.2f} ms")
PY

#!/bin/bash
# Two builds, alternated, so a drifting machine cannot be mistaken for a change.
#
# **Why alternation rather than one run of each.** Device time is independent of
# what else is *scheduled*, which is what makes it the trustworthy figure on a
# busy machine — but it is not independent of the GPU's clock, and a sustained
# hour of prefills lowers that. Measuring A five times and then B five times
# charges B for the drift. Alternating charges both equally.
#
# usage: ab.sh /path/to/binaryA /path/to/binaryB [repetitions]
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
A="$1"
B="$2"
REPS="${3:-5}"
MODEL="${MODEL:-/tmp/basalt-models/SmolLM2-135M-Instruct-Q4_0.gguf}"
# shellcheck source=env_state.sh
source "$HERE/env_state.sh"
env_snapshot before

run() {
    "$1" --model "$MODEL" --prompt-file "$HERE/prompt-long.txt" \
        --tokens "${TOKENS:-32}" --ctx 1024 --prefill-chunk 512 --ignore-eos --measure-prefill \
        --json "$2" >/dev/null 2>&1
}

for i in $(seq 1 "$REPS"); do
    run "$A" "/tmp/ab-a-$i.json"
    run "$B" "/tmp/ab-b-$i.json"
done

python3 - "$REPS" "${LABEL_A:-A}" "${LABEL_B:-B}" <<'PY'
import json, statistics, sys

reps, names = int(sys.argv[1]), (sys.argv[2], sys.argv[3])
for side, name in zip("ab", names):
    decode, device, prefill, prefill_device = [], [], [], []
    for i in range(1, reps + 1):
        with open(f"/tmp/ab-{side}-{i}.json") as handle:
            record = json.load(handle)
        decode.append(statistics.median(record["timing"]["decode_step_seconds"]) * 1000)
        device.append(record["region"]["decode_device_seconds"] * 1000)
        prefill.append(record["timing"]["prefill_seconds"] * 1000)
        prefill_device.append(record["region"]["prefill_device_seconds"] * 1000)
    print(f"{name:20} decode {statistics.median(decode):7.3f} wall / "
          f"{statistics.median(device):7.3f} device = "
          f"{statistics.median(decode) - statistics.median(device):6.3f} host   "
          f"prefill {statistics.median(prefill):7.2f} / "
          f"{statistics.median(prefill_device):7.2f}")
PY
env_snapshot after

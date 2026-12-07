#!/usr/bin/env bash
# Runs a SwiftSE benchmark in two phases so the model and the builds never hold memory at the same time:
#   1. the server, at utility QoS with one slot, generates every answer;
#   2. the server stops (freeing the model's ~7 GB), and every answer is built and tested at background QoS.
#
#   phases.sh MODEL.gguf RUNNER [RUNNER ARGS...]
#   phases.sh ~/Models/basalt/Ornith-1.5-9B-Q5_K_M.gguf swiftse.py --package /tmp/aemi-bench \
#       --tasks data/aemi-f02b6c6-functions.jsonl --split dev --out ~/bench/runs/base/functions-dev.jsonl
#
# BASALT (the server binary), PORT and CTX may be set in the environment. Re-running resumes both phases.
set -euo pipefail

model=$1
runner=$2
shift 2
here=$(cd "$(dirname "$0")" && pwd)
basalt=${BASALT:-$here/../../Serve/.build/release/basalt}
port=${PORT:-8765}
ctx=${CTX:-14336}

if lsof -nP -iTCP:"$port" -sTCP:LISTEN >/dev/null 2>&1; then
    echo "port $port is already in use; stop that server first" >&2
    exit 1
fi

taskpolicy -c utility "$basalt" --model "$model" --serve --port "$port" --ctx "$ctx" --slots 1 \
    >"${TMPDIR:-/tmp}/swiftse-server.log" 2>&1 &
server=$!
trap 'kill "$server" 2>/dev/null || true' EXIT
until curl -fs -o /dev/null "http://127.0.0.1:$port/v1/models"; do
    if ! kill -0 "$server" 2>/dev/null; then
        echo "the server exited; see ${TMPDIR:-/tmp}/swiftse-server.log" >&2
        exit 1
    fi
    sleep 2
done

python3 "$here/$runner" generate --server "http://127.0.0.1:$port" "$@"
kill "$server"
wait "$server" 2>/dev/null || true
trap - EXIT

python3 "$here/$runner" check "$@"

#!/usr/bin/env bash
# Starts a Basalt server for MODEL (utility QoS, one slot), runs COMMAND against it, and stops it, whatever happens.
#
#   withserver.sh MODEL.gguf COMMAND [ARGS...]
#   withserver.sh edited.gguf python3 swiftse.py likelihood --package /tmp/aemi-bench --tasks t.jsonl --out ll.jsonl
#
# BASALT (the server binary), PORT and CTX may be set in the environment.
set -euo pipefail

model=$1
shift
here=$(cd "$(dirname "$0")" && pwd)
basalt=${BASALT:-$here/../../Serve/.build/release/basalt}
port=${PORT:-8765}
ctx=${CTX:-12288}

if lsof -nP -iTCP:"$port" -sTCP:LISTEN >/dev/null 2>&1; then
    echo "port $port is already in use; stop that server first" >&2
    exit 1
fi
taskpolicy -c utility "$basalt" --model "$model" --serve --port "$port" --ctx "$ctx" --slots 1 \
    >"${TMPDIR:-/tmp}/swiftse-server.log" 2>&1 &
server=$!
trap 'kill "$server" 2>/dev/null || true; wait "$server" 2>/dev/null || true' EXIT
until curl -fs -o /dev/null "http://127.0.0.1:$port/v1/models"; do
    if ! kill -0 "$server" 2>/dev/null; then
        echo "the server exited; see ${TMPDIR:-/tmp}/swiftse-server.log" >&2
        exit 1
    fi
    sleep 2
done
"$@"

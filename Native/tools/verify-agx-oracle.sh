#!/usr/bin/env bash
# Developer-only oracle cross-check: builds agx_llvm_oracle.c against macOS GPUCompiler.framework
# libLLVM.dylib, probes AGX2 & AGX3 TableGen counts, and verifies every word in Native/evidence/agx2/words.tsv.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="/tmp/basalt-agx-llvm-oracle"

clang -O2 -Wall -Wextra -o "$BIN" "$ROOT/tools/agx_llvm_oracle.c"
"$BIN" probe

WORDS="$ROOT/crates/agx/tests/corpus/g14s/words.tsv"
if [ -f "$WORDS" ]; then
    "$BIN" verify-tsv agx2 g14s "$WORDS"
fi

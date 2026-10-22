#!/bin/bash
# Everything the comparison needs, built from source, with the versions pinned.
#
# The baseline lives in /tmp and not in this repository on purpose: a checkout
# of a competing engine is not this project's history, and vendoring it would
# make "which commit did we compare against" a question about our git log
# instead of about theirs.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASALT_ROOT="$(cd "$HERE/../.." && pwd)"

# The commit the baseline was measured at. Pinned rather than tracking master,
# because "llama.cpp" is not a version and a comparison against a moving target
# cannot be reproduced. Change this deliberately, and re-run `verify` when you
# do -- an upstream kernel change can alter greedy output.
LLAMA_COMMIT="${LLAMA_COMMIT:-c060ca974c773c7c3d17fd1b66dc9d312bc292c0}"
LLAMA_DIR=/tmp/llamacpp

echo "==> llama.cpp @ $LLAMA_COMMIT"
if [ ! -d "$LLAMA_DIR/src/.git" ]; then
    mkdir -p "$LLAMA_DIR"
    git clone https://github.com/ggml-org/llama.cpp "$LLAMA_DIR/src"
fi
git -C "$LLAMA_DIR/src" fetch --depth 200 origin "$LLAMA_COMMIT" 2>/dev/null || true
git -C "$LLAMA_DIR/src" checkout --quiet "$LLAMA_COMMIT"

# Metal on, embedded metallib (so there is no runtime search path to get wrong),
# Accelerate on for the CPU fallback, BLAS off because Accelerate already
# provides it and having both is a silent double-dispatch. Server and tests off
# to keep the build short; they are not measured.
cmake -B "$LLAMA_DIR/build" -S "$LLAMA_DIR/src" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_METAL=ON \
    -DGGML_METAL_EMBED_LIBRARY=ON \
    -DGGML_ACCELERATE=ON \
    -DGGML_BLAS=OFF \
    -DLLAMA_CURL=OFF \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_SERVER=OFF \
    -DLLAMA_BUILD_TOOLS=ON

# `llama-completion` is this revision's raw text-completion tool; what used to
# be `llama-cli` now needs the server target, which is not built here.
cmake --build "$LLAMA_DIR/build" --target llama-bench llama-completion llama-tokenize -j "${JOBS:-4}"

echo "==> instruments"
clang -O2 -Wall -o "$HERE/socwatt" "$HERE/socwatt.c" \
    -framework CoreFoundation -framework IOKit -lIOReport
clang -O2 -Wall -o "$HERE/diestate" "$HERE/diestate.m" \
    -framework Foundation -framework IOKit

echo "==> basalt-run (release)"
swift build --package-path "$BASALT_ROOT/Benchmarks" -c release --product BasaltRun

echo
echo "Built. Next:"
echo "  $HERE/bench.py verify      # correctness; safe on a busy machine"
echo "  $HERE/bench.py calibrate   # ONLY on an idle machine"
echo "  $HERE/bench.py measure     # refuses unless the machine is quiet"

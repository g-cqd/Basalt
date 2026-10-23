#!/usr/bin/env bash
# Offline code-generation differential corpus: same shape and source except the scalar literal.
set -euo pipefail
native="$(cd "$(dirname "$0")/.." && pwd)"
package="$(dirname "$native")"
if [[ $# != 1 || -e "$1" ]]; then
    echo "usage: $0 NEW_OUTPUT_DIRECTORY" >&2
    exit 2
fi
scratch="$(mktemp -d "${TMPDIR:-/tmp}/basalt-ane-scalar-code.XXXXXX")"
trap 'rm -rf "$scratch"' EXIT
clang -O2 -Wall -Wextra -Werror -fobjc-arc -framework Foundation \
    "$package/Scripts/probes/ane-compile.m" -o "$scratch/ane-compile"
mkdir -p "$1"
output="$(cd "$1" && pwd)"
for arch in h13g h14g h15g; do
    mkdir "$output/$arch"
    for source in "$native"/crates/ane/tests/scale/programs/*.mil; do
        name="$(basename "$source" .mil)"
        "$scratch/ane-compile" "$source" "$output/$arch/$name.hwx" "$arch"
    done
done
(cd "$output" && shasum -a 256 */*.hwx > SHA256SUMS)

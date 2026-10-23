#!/usr/bin/env bash
# Capture six ordinary-JIT scalar kernels on the current machine into a NEW directory.
set -euo pipefail
native="$(cd "$(dirname "$0")/.." && pwd)"
package="$(dirname "$native")"
if [[ $# != 1 || -e "$1" ]]; then
    echo "usage: $0 NEW_OUTPUT_DIRECTORY" >&2
    exit 2
fi
scratch="$(mktemp -d "${TMPDIR:-/tmp}/basalt-ane-scale.XXXXXX")"
trap 'rm -rf "$scratch"' EXIT
clang -O2 -Wall -Wextra -Werror -fobjc-arc -framework Foundation -framework IOSurface -framework IOKit \
    -I "$package/Sources/CBasaltANE/include" "$package/Scripts/probes/ane-scale-semantics.m" \
    "$package/Sources/CBasaltANE/CBasaltANE.m" -o "$scratch/ane-scale"
mkdir -p "$1"
output="$(cd "$1" && pwd)"
printf '# case\tscalar\tcoefficient_binary16\n' > "$output/cases.tsv"
for row in "three 3 4200" "fraction 3.1 4233" "onepointone 1.1 3c66" \
           "nearone 1.0005 3c01" "negative_fraction -3.1 c233" "negative_three -3 c200"; do
    read -r name scalar bits <<< "$row"
    printf '%s\t%s\t%s\n' "$name" "$scalar" "$bits" >> "$output/cases.tsv"
    "$scratch/ane-scale" "$scalar" "$output/$name"
done > "$output/results.txt"
sw_vers > "$output/platform.txt"
uname -m >> "$output/platform.txt"
(cd "$output" && shasum -a 256 *.bin > SHA256SUMS)

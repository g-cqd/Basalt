#!/bin/bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
out="${1:?usage: build.sh NEW_OUTPUT_DIRECTORY}"
[[ ! -e "$out" ]] || { echo "output must not exist" >&2; exit 2; }
mkdir -p "$out";out="$(cd "$out" && pwd)"
flags=(-O3 -Wall -Wextra -Werror -fobjc-arc)
clang "${flags[@]}" -I "$root/Sources/CBasaltANE/include" -c "$root/Sources/CBasaltANE/CBasaltANE.m" -o "$out/ane.o"
clang -O3 -Wall -Wextra -Werror -I "$root/Sources/CBasaltMeter/include" -c "$root/Sources/CBasaltMeter/CBasaltMeter.c" -o "$out/meter.o"
clang++ "${flags[@]}" -std=c++20 -fno-fast-math -ffp-contract=off \
  -I "$root/Sources/CBasaltANE/include" -I "$root/Sources/CBasaltMeter/include" \
  "$here/Worker.mm" "$here/Data.mm" "$here/CPU.mm" "$here/Metal.mm" "$here/ANE.mm" "$out/ane.o" "$out/meter.o" \
  -framework Foundation -framework Metal -framework Accelerate -framework IOSurface -framework IOKit -lIOReport \
  -o "$out/kernel-race"
clang -O3 -Wall -Wextra -Werror "$root/Benchmarks/Comparison/diestate.m" -framework Foundation -framework IOKit -o "$out/diestate"
xcrun metal -std=metal3.2 -O3 -c "$here/kernels.metal" -o "$out/compiled.air"
xcrun metallib "$out/compiled.air" -o "$out/compiled.metallib"
target=""
case "$(/usr/sbin/sysctl -n machdep.cpu.brand_string):$(sw_vers -buildVersion)" in
  "Apple M1:26B5101f") target=g13g-26B5101f;;
  "Apple M2 Pro:26B5112a") target=g14s-26B5112a;;
esac
if [[ -n "$target" ]];then
  (cd "$root/Native";cargo build --release --bin agxasm)
  asm="$root/Native/target/release/agxasm"
  printf '%s\n' "$target" > "$out/agx-target"
  "$asm" library "$target" "$out/interface.metallib"
  "$asm" launch-check "$here/scale-f32.agx" 4096 16384 16384 4096
  "$asm" launch-check "$here/scale-f16.agx" 2048 8192 8192 2048
  for mode in f32 f16;do "$asm" pack "$target" "$here/scale-$mode.agx" "$out/scale-$mode.metalar";done
fi
sw_vers > "$out/platform.txt"
xcrun metal --version >> "$out/platform.txt"
clang++ --version >> "$out/platform.txt"
(cd "$out";shasum -a 256 kernel-race compiled.metallib *.metalar 2>/dev/null > SHA256SUMS) || [[ -z "$target" ]]
printf 'built %s\n' "$out"

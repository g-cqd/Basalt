#!/bin/bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
out="${1:?usage: build.sh NEW_OUTPUT_DIRECTORY}"
[[ ! -e "$out" ]] || { echo "output must not exist" >&2; exit 2; }
mkdir -p "$out";out="$(cd "$out" && pwd)"
flags=(-O3 -Wall -Wextra -Werror -fobjc-arc)
san=()
if [[ "${KERNEL_RACE_ASAN:-0}" == 1 ]];then san=(-fsanitize=address,undefined);printf "address,undefined\n" > "$out/sanitized";fi
flags+=("${san[@]}")
clang "${flags[@]}" -I "$root/Sources/CBasaltANE/include" -c "$root/Sources/CBasaltANE/CBasaltANE.m" -o "$out/ane.o"
clang -O3 -Wall -Wextra -Werror "${san[@]}" -I "$root/Sources/CBasaltMeter/include" -c "$root/Sources/CBasaltMeter/CBasaltMeter.c" -o "$out/meter.o"
clang++ "${flags[@]}" -std=c++20 -fno-fast-math -ffp-contract=off \
  -I "$root/Sources/CBasaltANE/include" -I "$root/Sources/CBasaltMeter/include" \
  "$here/Worker.mm" "$here/Data.mm" "$here/CPU.mm" "$here/Metal.mm" "$here/ANE.mm" "$here/MPS.mm" "$out/ane.o" "$out/meter.o" \
  -framework Foundation -framework Metal -framework MetalPerformanceShaders -framework Accelerate -framework IOSurface -framework IOKit -lIOReport \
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
  "$asm" dense-check 278528 16384 16 256 4096
  "$asm" dense-tiled2-check 278528 16384 8 256 4096
  "$asm" dense-pack "$target" "$out/dense256s16.metalar"
  "$asm" dense4-pack "$target" "$out/dense256s16-four.metalar"
  "$asm" dense-loop-pack "$target" "$out/dense256s16-loop.metalar"
  "$asm" dense4-loop-pack "$target" "$out/dense256s16-four-loop.metalar"
  "$asm" dense-tiled2-pack "$target" "$out/dense256s16-tiled2.metalar"
  "$asm" launch-check "$here/scale-f32.agx" 4096 16384 16384 4096
  "$asm" launch-check "$here/scale-f16.agx" 2048 8192 8192 2048
  for mode in f32 f16 map-f32 map-f16 wide-f32 wide-f16 native-f32 native-f16;do "$asm" pack "$target" "$here/scale-$mode.agx" "$out/scale-$mode.metalar";done
fi
sw_vers > "$out/platform.txt"
xcrun metal --version >> "$out/platform.txt"
clang++ --version >> "$out/platform.txt"
files=(kernel-race diestate compiled.metallib)
if [[ -n "$target" ]];then files+=(dense256s16-four.metalar dense256s16.metalar dense256s16-loop.metalar dense256s16-four-loop.metalar dense256s16-tiled2.metalar agx-target interface.metallib scale-f32.metalar scale-f16.metalar scale-map-f32.metalar scale-map-f16.metalar scale-wide-f32.metalar scale-wide-f16.metalar scale-native-f32.metalar scale-native-f16.metalar);fi
(cd "$out";shasum -a 256 "${files[@]}" > SHA256SUMS)
printf 'built %s\n' "$out"

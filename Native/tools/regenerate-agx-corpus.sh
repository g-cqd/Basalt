#!/bin/sh
# Rebuilds crates/agx/tests/corpus/<arch> from Basalt's Metal sources: every compute kernel, function constants
# specialised at head widths 64/128/256, translated offline by metal-tt, its machine code extracted by agxdump,
# and the reference's reading written as golden files. Run after a toolchain update and read the diff: a golden
# that changes means the compiler changed, and that is a finding, not noise.
#
# usage: tools/regenerate-agx-corpus.sh APPLEGPU_CHECKOUT [ARCH]      (ARCH defaults to g14s)
set -eu
cd "$(dirname "$0")/.."
applegpu=${1:?usage: regenerate-agx-corpus.sh APPLEGPU_CHECKOUT [ARCH]}
arch=${2:-g14s}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

toolchain=$(dirname "$(dirname "$(xcrun -f metal)")")
tt=$(find "$toolchain" /var/run/com.apple.security.cryptexd/mnt -name metal-tt -path '*usr/bin*' 2>/dev/null | head -1)
[ -x "$tt" ] || { echo "metal-tt not found; install the Metal toolchain (xcodebuild -downloadComponent MetalToolchain)" >&2; exit 2; }

sources=../Sources/BasaltMetal
for file in "$sources"/*.metal; do
    xcrun metal -std=metal3.2 -O3 -I "$sources" -c "$file" -o "$work/$(basename "$file" .metal).air"
done
xcrun metallib "$work"/*.air -o "$work/basalt.metallib"

cat > "$work/list.swift" <<'SWIFT'
import Foundation
import Metal
let device = MTLCreateSystemDefaultDevice()!
let library = try device.makeLibrary(URL: URL(fileURLWithPath: CommandLine.arguments[1]))
for name in library.functionNames.sorted() {
    let constants = library.makeFunction(name: name)!.functionConstantsDictionary.keys.sorted()
    print(([name] + constants).joined(separator: " "))
}
SWIFT
swiftc -O "$work/list.swift" -o "$work/list"
"$work/list" "$work/basalt.metallib" > "$work/functions.txt"

python3 - "$work" <<'PY'
import json, os, sys
work = sys.argv[1]
libraries = {"paths": [{"label": "Basalt", "path": "./basalt.metallib"}], "specialized_functions": []}
pipelines = []
for line in open(os.path.join(work, "functions.txt")):
    name, *constants = line.split()
    if not constants:
        pipelines.append((name, f"alias:Basalt#{name}"))
        continue
    for width in (64, 128, 256):
        label = f"{name}__{constants[0]}_{width}"
        libraries["specialized_functions"].append({
            "label": label, "function": f"alias:Basalt#{name}",
            "constant_values": [{"id_type": "FunctionConstantName", "id": constants[0],
                                 "value_type": "ConstantUInt", "value": {"data": width}}]})
        pipelines.append((label, f"alias:{label}#{name}"))
os.makedirs(os.path.join(work, "scripts"))
for label, reference in pipelines:
    script = {"libraries": libraries, "pipelines": {"compute_pipelines": [{"compute_function": reference}]}}
    json.dump(script, open(os.path.join(work, "scripts", f"{label}.mtlp-json"), "w"))
PY

cargo build --release --quiet --bin agxdump
# Built beside the corpus and swapped in only when complete, so a failure leaves the old corpus untouched.
out=crates/agx/tests/corpus/$arch
fresh="$work/corpus"
mkdir -p "$fresh"
for script in "$work"/scripts/*.mtlp-json; do
    label=$(basename "$script" .mtlp-json)
    # -L: the scripts name the library by a relative path, resolved against the search path, not the script.
    "$tt" -arch "applegpu_$arch" -platform_version macos 27.0 27.0 -L "$work" -o "$work/$label.bin" \
        "$script" "$work/basalt.metallib" 2>"$work/$label.log" \
        || { cat "$work/$label.log" >&2; exit 1; }
    target/release/agxdump text "$work/$label.bin" "$fresh/$label.text"
done
python3 tools/golden_agx2.py "$applegpu" "$fresh" "$fresh"/*.text
python3 tools/golden_agx2_edits.py "$applegpu" > "$fresh/edits.tsv"
python3 tools/golden_agx2_immediates.py "$applegpu" > "$fresh/immediates.tsv"
python3 tools/golden_agx2_assembly.py "$applegpu" > "$fresh/assembly.tsv"
python3 tools/golden_agx2_io.py "$applegpu" > "$fresh/io.tsv"
rm -rf "$out" && mkdir -p "$(dirname "$out")" && mv "$fresh" "$out"

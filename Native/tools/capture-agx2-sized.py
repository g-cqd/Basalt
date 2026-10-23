#!/usr/bin/env python3
"""Emit resized archives and a precompiled interface library; evaluate with guards in fresh processes.

usage: capture-agx2-sized.py AGXASM AGXDUMP PROBE CAPTURED_ENVELOPE NEW_OUTPUT_DIRECTORY [scratch]
This route loads a precompiled library and an emitted archive; it does not call makeLibrary(source:),
addComputePipelineFunctions or serialize. Loading still uses makeBinaryArchive with a file URL;
driver/compiler internals are not traced.
"""
import hashlib
import pathlib
import shutil
import struct
import subprocess
import sys
import tempfile

assembler, dumper, probe = [pathlib.Path(arg).resolve() for arg in sys.argv[1:4]]
target = sys.argv[4]
assert sys.argv[6:] in ([], ["scratch"]), "unknown capture mode"
scratch_mode = bool(sys.argv[6:])
output = pathlib.Path(sys.argv[5]).resolve()
expected = {"g13g-26B5101f": ("Apple M1", "26B5101f", "m1-26B5101f"),
            "g14s-26B5112a": ("Apple M2 Pro", "26B5112a", "m2pro-26B5112a")}
assert target in expected
cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
build = subprocess.check_output(["sw_vers", "-buildVersion"], text=True).strip()
assert (cpu, build) == expected[target][:2], "this capture requires the exact verified part/build"
output.mkdir()
(output / "cases").mkdir()
native = pathlib.Path(__file__).resolve().parents[1]
programs = native / "kernels/agx2/sized"
base = native / "crates/agx/tests/hardware/complete" / expected[target][2]
for name in ("x.bin", "y.bin"):
    shutil.copyfile(base / name, output / name)
library = output / "interface.metallib"
subprocess.run([assembler, "library", target, library], check=True)
counts = [1, 3, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 4095, 4096, 4097, 65535, 65536]
variants = []
for program in sorted(programs.glob("*.agx")):
    name = program.stem
    if (name == "bilinear-residual") != scratch_mode:
        continue
    shutil.copyfile(program, output / program.name)
    cases = [(n, 1.0 if name == "fma-chain-max" else 1.5) for n in counts]
    if name != "fma-chain-max":
        cases += [(33, value) for value in (0.0, -1.5, 3.0)]
    variants.append((name, output / program.name, cases))
# Alignment-boundary cases are written as ordinary explicit source, not hidden repeat directives.
product = (programs / "product-chain.agx").read_text()
start = product.index("fadd32.long")
end = product.index("store_f32")
for steps in (() if scratch_mode else (1, 3, 4, 30)):
    name = f"product-chain-{steps}"
    program = output / f"{name}.agx"
    prefix = product[:start].splitlines(keepends=True)
    prefix[0] = f"// Alignment probe: {steps} additions, {46 + 6*steps} complete body bytes.\n"
    program.write_text("".join(prefix) + "fadd32.long r0, r0.discard, 0.5\n" * steps + product[end:])
    variants.append((name, program, [(65, 1.5)]))
if scratch_mode:
    source = (programs / "bilinear-residual.agx").read_text()
    for register in (3,4,5,6):
        name = f"bilinear-r{register}"
        program = output / f"{name}.agx"
        variant = source.replace("r7",f"r{register}").replace("// 52-byte body", "// 58-byte body")
        variant = variant.replace("fmul32.long",f"fadd32.long r{register}, r{register}.discard, {(register-2)*0.5}\nfmul32.long")
        program.write_text(variant)
        variants.append((name,program,[(65,value) for value in (0.0,1.5,-1.5,3.0)]))
else:
    control = output / "control.agx"
    shutil.copyfile(native / "kernels/agx2/complete/control/axpy.agx", control)
    variants.append(("control", control, [(65, 1.5)]))
results = []
with tempfile.TemporaryDirectory(prefix="basalt-agx-sized-inputs-") as scratch, (output / "cases.tsv").open("x") as table:
    table.write("# id\tprogram\telements\tscale\tcompletion\n")
    x_path, y_path = pathlib.Path(scratch) / "x.bin", pathlib.Path(scratch) / "y.bin"
    x_data, y_data = (output / "x.bin").read_bytes(), (output / "y.bin").read_bytes()
    for name, program, cases in variants:
        body_path = output / f"{name}.bin"
        archive = output / f"{name}.metalar"
        subprocess.run([assembler, "kernel", program, body_path], check=True)
        subprocess.run([assembler, "pack", target, program, archive], check=True)
        subprocess.run([dumper, "text", archive, output / f"{name}.text"], check=True)
        body = body_path.read_bytes()
        assert (output / f"{name}.text").read_bytes() == bytes(64) + body
        results.append(f"{name}\t{len(body)}\t{archive.stat().st_size}")
        for count, scale in cases:
            subprocess.run([assembler, "launch-check", program, str(count), str(count*4), str(count*4), str(count)],
                           check=True, stdout=subprocess.DEVNULL)
            x_path.write_bytes(x_data[:count*4]); y_path.write_bytes(y_data[:count*4])
            bits = struct.unpack("<I", struct.pack("<f", scale))[0]
            label = f"{name}-n{count}-a{bits:08x}"
            completion = subprocess.check_output([probe, "--guarded", library, archive, body.hex(), body.hex(),
                x_path, y_path, str(scale), output / "cases" / label], text=True).strip()
            table.write(f"{label}\t{name}\t{count}\t{scale}\t{completion}\n"); table.flush()
(output / "images.tsv").write_text("# program\tbody_bytes\tarchive_bytes\n" + "\n".join(results) + "\n")
(output / "platform.txt").write_text(subprocess.check_output(["sw_vers"], text=True) + cpu + "\n")
abi = "xy_a_v3; general-register words=8" if scratch_mode else "xy_a_v2 except legacy control"
provenance = f"envelope={target}\nabi={abi}\ninterface_library=precompiled\nsource_compile_api=not_called\n"
provenance += "Metadata otherwise remains captured; container/span fields relocated; scratch mode sets resource field 0 to 8. No general schema.\n"
for label, path in [("assembler", assembler), ("dumper", dumper), ("probe", probe)]:
    provenance += f"{label}_sha256={hashlib.sha256(path.read_bytes()).hexdigest()}\n"
(output / "provenance.txt").write_text(provenance)
with (output / "SHA256SUMS").open("x") as sums:
    for path in sorted(output.rglob("*")):
        if path.is_file() and path.name != "SHA256SUMS":
            sums.write(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(output)}\n")
print("captured variable bodies and precompiled-interface loads; correctness only, not a benchmark")

#!/usr/bin/env python3
"""Capture complete typed AGX2 bodies with guards and boundary-sized exact 1D launches.

usage: capture-agx2-complete.py AGXASM AGXDUMP AGXWORD PROBE NEW_OUTPUT_DIRECTORY
Every executable instruction is assembled; only the original compiler metadata envelope is retained.
"""
import hashlib
import pathlib
import shutil
import struct
import subprocess
import sys
import tempfile

assembler, dumper, word_tool, probe = [pathlib.Path(arg).resolve() for arg in sys.argv[1:5]]
output = pathlib.Path(sys.argv[5]).resolve()
output.mkdir()
(output / "cases").mkdir()
native = pathlib.Path(__file__).resolve().parents[1]
programs = native / "kernels/agx2/complete"
source = native.parent / "Scripts/probes/agx-axpy.metal"
archive = output / "envelope.metalar"
subprocess.run([probe, "--capture", source, archive], check=True)
subprocess.run([dumper, "text", archive, output / "compiler.text"], check=True)
control = programs / "control/axpy.agx"
shutil.copyfile(control, output / "control.agx")
subprocess.run([assembler, "kernel", control, output / "control.bin"], check=True)
original = (output / "control.bin").read_bytes()
assert (output / "compiler.text").read_bytes() == bytes(64) + original, "unrecognised compiler envelope"
container = archive.read_bytes()
assert container.count(original) == 1
file_offset = container.index(original)
xs = [((i * 37 % 257) - 128) / 8 for i in range(65536)]
ys = [((i * 13 % 97) - 48) / 8 for i in range(65536)]
seeds = [(-0.0, 0.0), (0.0, -0.0), (-0.0, -0.0), (0.0, 0.0),
         (0.5, -0.25), (0.5, -0.5), (0.5, -1.25), (16.0, -6.0), (-16.0, 6.0)]
for i, (x, y) in enumerate(seeds):
    xs[i], ys[i] = x, y
x_bytes, y_bytes = struct.pack("<65536f", *xs), struct.pack("<65536f", *ys)
(output / "x.bin").write_bytes(x_bytes)
(output / "y.bin").write_bytes(y_bytes)
counts = [1, 3, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 4095, 4096, 4097, 65535, 65536]
variants = [("control", control, archive, original, [(4096, 1.5), (33, 0.0), (33, -1.5), (33, 3.0)])]
for program in sorted(programs.glob("*.agx")):
    name = program.stem
    shutil.copyfile(program, output / program.name)
    subprocess.run([assembler, "kernel", program, output / f"{name}.bin"], check=True)
    subprocess.run([assembler, "kernel-splice", output / "compiler.text", control, program,
                    output / f"{name}.text"], check=True)
    body = (output / f"{name}.bin").read_bytes()
    assert len(body) == len(original) == 46
    patched = container[:file_offset] + body + container[file_offset + len(original):]
    path = output / f"{name}.metalar"
    path.write_bytes(patched)
    cases = [(count, 1.5) for count in counts] + [(33, scale) for scale in (0.0, -1.5, 3.0)]
    variants.append((name, program, path, body, cases))

with tempfile.TemporaryDirectory(prefix="basalt-agx-guard-inputs-") as scratch, (output / "cases.tsv").open("x") as table:
    table.write("# id\tprogram\telements\tscale\tcompletion\n")
    x_path, y_path = pathlib.Path(scratch) / "x.bin", pathlib.Path(scratch) / "y.bin"
    for name, program, path, body, cases in variants:
        for count, scale in cases:
            subprocess.run([assembler, "launch-check", program, str(count), str(count*4), str(count*4), str(count)],
                           check=True, stdout=subprocess.DEVNULL)
            x_path.write_bytes(x_bytes[:count*4])
            y_path.write_bytes(y_bytes[:count*4])
            scale_bits = struct.unpack("<I", struct.pack("<f", scale))[0]
            label = f"{name}-n{count}-a{scale_bits:08x}"
            completion = subprocess.check_output([probe, "--guarded", source, path, body.hex(), body.hex(),
                x_path, y_path, str(scale), output / "cases" / label], text=True).strip()
            table.write(f"{label}\t{name}\t{count}\t{scale}\t{completion}\n")
            table.flush()
# Controlled negative: the static kernel profile must reject writes to x. Then bypass only our
# static validator in this research probe, redirecting a store into the allocated x payload (not OOB),
# to prove the dynamic read-only/guard gate actually fails after completed GPU execution.
negative = output / "negative"
negative.mkdir()
invalid_source = (programs / "product-affine.agx").read_text().replace("store_f32 y, r1, r0", "store_f32 x, r1, r0")
(negative / "invalid.agx").write_text(invalid_source)
rejected = subprocess.run([assembler, "kernel", negative / "invalid.agx", negative / "must-not-exist.bin"],
                          capture_output=True, text=True)
assert rejected.returncode != 0 and not (negative / "must-not-exist.bin").exists()
(negative / "static-result.txt").write_text(f"exit={rejected.returncode}\n{rejected.stderr}")
good_body = (output / "product-affine.bin").read_bytes()
store = good_body[-10:-2]
bad_store = bytes.fromhex(subprocess.check_output([word_tool, store.hex(), "A=0"], text=True).strip())
bad_body = good_body[:-10] + bad_store + good_body[-2:]
(negative / "raw.bin").write_bytes(bad_body)
good_archive = (output / "product-affine.metalar").read_bytes()
assert good_archive.count(good_body) == 1
(negative / "raw.metalar").write_bytes(good_archive.replace(good_body, bad_body))
with tempfile.TemporaryDirectory(prefix="basalt-agx-negative-inputs-") as scratch:
    x_path, y_path = pathlib.Path(scratch) / "x.bin", pathlib.Path(scratch) / "y.bin"
    x_path.write_bytes(x_bytes[:12])
    y_path.write_bytes(y_bytes[:12])
    result = subprocess.run([probe, "--guarded", source, negative / "raw.metalar", bad_body.hex(), bad_body.hex(),
        x_path, y_path, "1.5", negative / "guards"], capture_output=True, text=True)
assert result.returncode != 0
checks = (negative / "guards/checks.tsv").read_text()
assert "x_unchanged\tfalse" in checks and "y_head_unchanged\ttrue" in checks and "y_tail_unchanged\ttrue" in checks
(negative / "dynamic-result.txt").write_text(f"exit={result.returncode}\n{result.stdout}{result.stderr}")

platform = subprocess.check_output(["sw_vers"], text=True)
platform += subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True)
(output / "platform.txt").write_text(platform)
provenance = f"abi=xy_a_v1\nentry_offset=0x40\nbody_bytes=46\narchive_offset={file_offset:#x}\nguard_bytes=256\n"
provenance += "Complete body typed; compiler metadata envelope retained; fresh process and archive-miss refusal per case.\n"
for label, path in [("source", source), ("assembler", assembler), ("dumper", dumper), ("agxword", word_tool), ("probe", probe)]:
    provenance += f"{label}_sha256={hashlib.sha256(path.read_bytes()).hexdigest()}\n"
(output / "provenance.txt").write_text(provenance)
with (output / "SHA256SUMS").open("x") as sums:
    for path in sorted(output.rglob("*")):
        if path.is_file() and path.name != "SHA256SUMS":
            sums.write(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(output)}\n")
print("captured complete typed kernels with guards at 19 boundary counts and four scalar values; not a benchmark")

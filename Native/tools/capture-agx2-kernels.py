#!/usr/bin/env python3
"""Assemble complete arithmetic blocks and evaluate them using an owned Metal I/O/metadata shell.

usage: capture-agx2-kernels.py AGXASM AGXDUMP PROBE NEW_OUTPUT_DIRECTORY
Not a complete from-scratch GPU kernel generator. No timing, entitlement or signature changes.
"""
import hashlib
import pathlib
import shutil
import struct
import subprocess
import sys

assembler, dumper, probe = [pathlib.Path(arg).resolve() for arg in sys.argv[1:4]]
output = pathlib.Path(sys.argv[4]).resolve()
output.mkdir()
native = pathlib.Path(__file__).resolve().parents[1]
source = native.parent / "Scripts/probes/agx-axpy.metal"
archive = output / "shell.metalar"
subprocess.run([probe, "--capture", source, archive], check=True)
text_path = output / "shell.text"
subprocess.run([dumper, "text", archive, text_path], check=True)
original = bytes.fromhex("ba818c012cc402002a81c0820300")
code, container = text_path.read_bytes(), archive.read_bytes()
assert code.count(original) == 1 and container.count(original) == 1, "compiler does not match the scoped shell ABI"
offset, file_offset = code.index(original), container.index(original)
(output / "expected.bin").write_bytes(original)
xs = [((i * 37 % 257) - 128) / 8 for i in range(4096)]
ys = [((i * 13 % 97) - 48) / 8 for i in range(4096)]
(output / "x.bin").write_bytes(struct.pack("<4096f", *xs))
(output / "y.bin").write_bytes(struct.pack("<4096f", *ys))


def evaluate(archive_path, name, word):
    return subprocess.check_output([
        probe, "--kernel", source, archive_path, word.hex(), word.hex(),
        output / "x.bin", output / "y.bin", "1.5", output / f"{name}.output.bin",
    ], text=True).strip()

results = ["baseline\t" + evaluate(archive, "baseline", original)]
for program in sorted((native / "kernels/agx2").glob("*.agx")):
    name = program.stem
    shutil.copyfile(program, output / program.name)
    raw_path = output / f"{name}.bin"
    subprocess.run([assembler, program, raw_path], check=True)
    replacement = raw_path.read_bytes()
    subprocess.run([assembler, "splice", text_path, hex(offset), output / "expected.bin", program,
                    output / f"{name}.text"], check=True)
    assert len(replacement) == len(original), "no implicit padding or relocation"
    patched = container[:file_offset] + replacement + container[file_offset + len(original):]
    patched_path = output / f"{name}.metalar"
    patched_path.write_bytes(patched)
    results.append(name + "\t" + evaluate(patched_path, name, replacement))
(output / "results.txt").write_text("\n".join(results) + "\n")
platform = subprocess.check_output(["sw_vers"], text=True)
platform += subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True)
(output / "platform.txt").write_text(platform)
provenance = f"text_offset={offset:#x}\narchive_offset={file_offset:#x}\nscale=1.5\n"
provenance += "Only the arithmetic block is hand-written. Loads/stores/wait/bindings/metadata remain compiler-generated.\n"
for label, path in [("source", source), ("assembler", assembler), ("dumper", dumper), ("probe", probe)]:
    provenance += f"{label}_sha256={hashlib.sha256(path.read_bytes()).hexdigest()}\n"
(output / "provenance.txt").write_text(provenance)
with (output / "SHA256SUMS").open("x") as sums:
    for path in sorted(output.iterdir()):
        if path.name != "SHA256SUMS":
            sums.write(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n")
print("captured two hand-written arithmetic blocks and a control, 4096 outputs each (not a benchmark)")

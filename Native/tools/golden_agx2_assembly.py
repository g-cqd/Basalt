#!/usr/bin/env python3
"""Pinned-reference assembly goldens for six canonical AGX2 floating arithmetic forms.

usage: golden_agx2_assembly.py APPLEGPU_CHECKOUT > assembly.tsv
"""
import pathlib
import random
import subprocess
import sys

reference = pathlib.Path(sys.argv[1])
commit = subprocess.check_output(["git", "-C", str(reference), "rev-parse", "HEAD"], text=True).strip()
assert commit == "28dd80468d4a6c94fa4dac34ed488196f5fedc5f", commit
sys.path.insert(0, str(reference))
import applegpu  # noqa: E402
import assemble  # noqa: E402

rng = random.Random(0x4147583241534D)
print(f"# reference {commit}; source\texpected_hex")

def emit(source):
    encoded = assemble.assemble_line(source.replace(".long", ""))
    if ".long" in source.split()[0]:
        descriptor = next(d for d in applegpu.instruction_descriptors if d.name == source.split()[0].split('.')[0])
        word = int.from_bytes(encoded, "little") | (1 << descriptor.length_bit_pos)
        encoded = descriptor.to_bytes(word)
    print(f"{source}\t{encoded.hex()}")

for opcode in ("fadd16", "fadd32", "fmul16", "fmul32", "fmadd16", "fmadd32"):
    half = opcode.endswith("16")
    arity = 3 if opcode.startswith("fmadd") else 2
    destinations = ["r0l", "r0h", "r31h", "r32l", "r127h"]
    general = list(destinations)
    uniforms = ["u0l", "u0h", "u127h", "u128l", "u255h"]
    if not half:
        destinations += ["r0", "r31", "r32", "r127"]
        general += ["r0", "r31", "r32", "r127"]
        uniforms += ["u0", "u6", "u127", "u128", "u255"]
    for bits in range(256):
        literal = str(applegpu.decode_float_immediate(bits))
        operands = ["r0l" if half else "r0", literal, "r1l" if half else "r1"]
        if arity == 3:
            operands.append("u0l" if half else "u6")
        emit(f"{opcode} " + ", ".join(operands))
    for _ in range(400):
        mnemonic = opcode + (".sat" if rng.randrange(2) else "") + (".long" if rng.randrange(2) else "")
        destination = rng.choice(destinations) + (".cache" if rng.randrange(2) else "")
        operands = [destination]
        for _ in range(arity):
            if rng.randrange(4) == 0:
                operands.append(str(applegpu.decode_float_immediate(rng.randrange(256))))
            else:
                uniform = rng.randrange(3) == 0
                operand = rng.choice(uniforms if uniform else general)
                if not uniform:
                    operand += rng.choice(["", ".cache", ".discard"])
                operand += rng.choice(["", ".abs", ".neg", ".abs.neg"])
                operands.append(operand)
        emit(f"{mnemonic} " + ", ".join(operands))

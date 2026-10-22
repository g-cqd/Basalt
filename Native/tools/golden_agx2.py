#!/usr/bin/env python3
"""Writes the reference's view of a corpus of AGX2 code buffers as two golden files.

`words.tsv`   one row per distinct instruction word: hex word (little-endian bytes), length, form, and the
              reference's text rendered position-independently (`pc+N` for relative targets). This is what the
              Rust operand layer must reproduce, character for character.
`streams.tsv` one row per buffer: name, instruction count, padding runs (`offset+length`, comma-separated), and
              the FNV-1a-64 hash of the `offset:length:form;` sequence of every item. This pins how a buffer is
              split into instructions without storing every instruction.

usage: golden_agx2.py PATH_TO_APPLEGPU_CHECKOUT OUT_DIR CODE.text...
"""
import os
import sys

sys.path.insert(0, sys.argv[1])
import applegpu  # noqa: E402

out_dir = sys.argv[2]
paths = sorted(sys.argv[3:])

def fnv1a(data: bytes) -> int:
    value = 0xcbf29ce484222325
    for byte in data:
        value ^= byte
        value = (value * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
    return value

words = {}
streams = []
for path in paths:
    code = open(path, "rb").read()
    p = 0
    sequence = []
    padding = []
    count = 0
    while p < len(code):
        n = applegpu.opcode_to_number(code[p:])
        if n & 0xFFFFFFFF == 0:
            start = p
            while p < len(code) and applegpu.opcode_to_number(code[p:]) & 0xFFFF == 0:
                p += 2
            padding.append(f"{start}+{p - start}")
            sequence.append(f"{start}:{p - start}:padding;")
            continue
        for o in applegpu.instruction_descriptors:
            if o.matches(n):
                length = o.decode_size(n)
                raw = code[p:p + length]
                key = raw.hex()
                if key not in words:
                    words[key] = (length, o.name, str(o.disassemble(n)))
                sequence.append(f"{p}:{length}:{o.name};")
                count += 1
                p += length
                break
        else:
            sequence.append(f"{p}:2:unknown;")
            p += 2
    name = os.path.splitext(os.path.basename(path))[0]
    streams.append((name, count, ",".join(padding), fnv1a("".join(sequence).encode())))

with open(os.path.join(out_dir, "words.tsv"), "w") as handle:
    handle.write("# word\tlength\tform\ttext\n")
    for key in sorted(words):
        length, form, text = words[key]
        handle.write(f"{key}\t{length}\t{form}\t{text.rstrip()}\n")
with open(os.path.join(out_dir, "streams.tsv"), "w") as handle:
    handle.write("# buffer\tinstructions\tpadding\tfnv1a64\n")
    for name, count, padding, digest in streams:
        handle.write(f"{name}\t{count}\t{padding}\t{digest:016x}\n")
print(f"{len(words)} words, {len(streams)} streams")

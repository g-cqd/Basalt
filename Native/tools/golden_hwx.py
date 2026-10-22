#!/usr/bin/env python3
"""Independent struct-based oracle for captured HWX container/section boundaries.

This is not an instruction decoder. Offsets and sizes are emitted independently of the Rust reader.
"""
import pathlib
import struct
import sys


def fnv1a(data):
    result = 0xCBF29CE484222325
    for byte in data:
        result = ((result ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return result


def inspect(path):
    data = path.read_bytes()
    magic, cpu, subtype, filetype, count, size, flags, reserved = struct.unpack_from("<8I", data)
    assert magic == 0xBEEFFACE and filetype == 2 and cpu == 0x80 and reserved == 0
    offset = 32
    text = None
    sections = []
    notes = []
    symbols = 0
    commands = []
    for _ in range(count):
        kind, length = struct.unpack_from("<II", data, offset)
        assert length >= 8 and offset + length <= 32 + size
        commands.append(f"{kind:x}:{length:x}")
        if kind == 0x19:
            nsects = struct.unpack_from("<I", data, offset + 64)[0]
            for i in range(nsects):
                record = offset + 72 + 80 * i
                name, segment, addr, length_, fileoff, align = struct.unpack_from("<16s16sQQII", data, record)
                name = name.split(bytes([0]))[0].decode()
                segment = segment.split(bytes([0]))[0].decode()
                sections.append(f"{segment},{name}:{addr:x}:{length_:x}:{fileoff:x}:{align}")
                if (segment, name) == ("__TEXT", "__text"):
                    text = data[fileoff:fileoff + length_]
                    assert len(text) == length_
        elif kind == 0x31:
            owner, relative, length_ = struct.unpack_from("<16sQQ", data, offset + 8)
            assert relative + length_ <= length
            notes.append(f"{owner.split(bytes([0]))[0].decode()}:{length_}")
        elif kind == 2:
            symbols = struct.unpack_from("<I", data, offset + 12)[0]
        offset += length
    assert offset == 32 + size and text is not None
    return [cpu, subtype, flags, ",".join(commands), ";".join(sections),
            ";".join(notes), symbols, len(text), f"{fnv1a(text):016x}"]


def main():
    root = pathlib.Path(sys.argv[1])
    print("# path\tcpu\tsubtype\tflags\tcommands(hex)\tsections(hex)\tnotes\tsymbols\ttext_bytes\ttext_fnv1a")
    for path in sorted(root.glob("*/*.hwx")):
        print("\t".join(map(str, [path.relative_to(root), *inspect(path)])))


if __name__ == "__main__":
    main()

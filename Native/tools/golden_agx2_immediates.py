#!/usr/bin/env python3
"""Independent reference expansions of all 256 AGX2 floating literal encodings.

usage: golden_agx2_immediates.py PATH_TO_APPLEGPU_CHECKOUT > immediates.tsv
"""
import pathlib
import struct
import subprocess
import sys

reference = pathlib.Path(sys.argv[1])
commit = subprocess.check_output(["git", "-C", str(reference), "rev-parse", "HEAD"], text=True).strip()
assert commit == "28dd80468d4a6c94fa4dac34ed488196f5fedc5f", commit
sys.path.insert(0, str(reference))
import applegpu  # noqa: E402

print(f"# reference {commit}; literal_hex\tbinary32_hex")
for bits in range(256):
    value = applegpu.decode_float_immediate(bits)
    expanded = struct.unpack("<I", struct.pack("<f", value))[0]
    print(f"{bits:02x}\t{expanded:08x}")

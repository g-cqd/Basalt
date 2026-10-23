#!/usr/bin/env python3
"""Pinned-reference byte goldens for the restricted typed AGX2 I/O constructors.

usage: golden_agx2_io.py APPLEGPU_CHECKOUT > io.tsv
"""
import itertools
import pathlib
import subprocess
import sys

reference = pathlib.Path(sys.argv[1])
commit = subprocess.check_output(["git", "-C", str(reference), "rev-parse", "HEAD"], text=True).strip()
assert commit == "28dd80468d4a6c94fa4dac34ed488196f5fedc5f", commit
sys.path.insert(0, str(reference))
import assemble  # noqa: E402

print(f"# reference {commit}; kind\tregister\tbase\tindex\tencoded_hex")
for register in range(128):
    encoded = assemble.assemble_line(f"get_sr r{register}, sr80").hex()
    print(f"grid\t{register}\t0\t0\t{encoded}")
for kind in ("load", "store"):
    for register, base, index in itertools.product((0, 1, 2, 31, 32, 63, 64, 126, 127), repeat=3):
        source = f"device_{kind} 0, i32, x, r{register}, u{base}_u{base + 1}, r{index}, unsigned"
        if kind == "store":
            source += ", , 0"  # Empty optional shift precedes the final store-order field.
        print(f"{kind}\t{register}\t{base}\t{index}\t{assemble.assemble_line(source).hex()}")
for kind, source in (("wait", "wait 0"), ("stop", "stop")):
    print(f"{kind}\t0\t0\t0\t{assemble.assemble_line(source).hex()}")

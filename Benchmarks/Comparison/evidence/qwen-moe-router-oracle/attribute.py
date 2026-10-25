#!/usr/bin/env python3
"""Attributes the remaining difference between a float32 router written in index order and torch's CPU softmax.

    uv run --no-project --with torch python attribute.py rows.txt

For every row of rows.txt it compares, in binary32:
  exp   torch's vectorised exp(x - max) against Float32-rounded Python math.exp (binary64 libm);
  sum   torch.sum of torch's own exponentials against their sum added in index order, one float32 addition at a time.
It reads no weights and no selection: only which stage of torch's softmax a straightforward float32 implementation can differ in.
The libm reference is not a certification of correctly rounded real exponentials.
"""
import math
import struct
import sys

import torch


def f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


def ulps(a: float, b: float) -> int:
    ia, ib = struct.unpack("<i", struct.pack("<f", a))[0], struct.unpack("<i", struct.pack("<f", b))[0]
    return abs(ia - ib)


def word(hex_text: str) -> float:
    return struct.unpack("<f", struct.pack("<I", int(hex_text, 16)))[0]


elements = differing = worst_exp = 0
rows = sum_differs = worst_sum = 0
for line in open(sys.argv[1]):
    if not line.strip():
        continue
    logits = [word(h) for h in line.split("|")[1].split()]
    x = torch.tensor(logits, dtype=torch.float32)
    z = x - x.max()
    exponentials = torch.exp(z)
    for value, shifted in zip(exponentials.tolist(), z.tolist()):
        elements += 1
        reference = 0.0 if shifted == float("-inf") else f32(math.exp(shifted))
        if value != reference:
            differing += 1
            worst_exp = max(worst_exp, ulps(value, reference))
    sequential = 0.0
    for value in exponentials.tolist():
        sequential = f32(sequential + value)
    rows += 1
    torch_sum = float(exponentials.sum())
    if torch_sum != sequential:
        sum_differs += 1
        worst_sum = max(worst_sum, ulps(torch_sum, sequential))
print(f"exp: {differing} of {elements} torch exponentials differ from Float32-rounded math.exp (worst {worst_exp} ulp)")
print(f"sum: {sum_differs} of {rows} rows: torch.sum differs from an index-order float32 sum (worst {worst_sum} ulp)")

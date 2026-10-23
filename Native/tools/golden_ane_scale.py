#!/usr/bin/env python3
"""Independent binary16 rounding oracle using Python's struct conversion and exact binary64 products.

Normal binary16 operands have 11 significant bits, so their 22-bit product is exact in binary64.
This oracle is not used to acquire the hardware outputs.
"""
import math
import random
import struct
import sys


def value(bits):
    return struct.unpack("<e", struct.pack("<H", bits))[0]


def bits(number):
    return struct.unpack("<H", struct.pack("<e", number))[0]


def rounded(a, b):
    exact = value(a) * value(b)
    even = bits(exact)
    magnitude = even & 0x7FFF
    # If ties-to-even chose the lower magnitude, its next neighbour exposes the exact midpoint.
    away = even
    if abs(exact) > value(magnitude) and 2 * abs(exact) == value(magnitude) + value(magnitude + 1):
        away = (even & 0x8000) | (magnitude + 1)
    return even, away


def main():
    rng = random.Random(0x414E45)
    rows = [(0x3003, 0x4200), (0xB003, 0x4200), (0x3003, 0xC200), (0x3C00, 0x3C00),
            (0x3300, 0x3C66), (0xB300, 0x3C66)]
    while len(rows) < 4096:
        a, b = (rng.randrange(0x400, 0x7C00) | (rng.randrange(2) << 15) for _ in range(2))
        exact = abs(value(a) * value(b))
        if math.ldexp(1, -14) <= exact <= 65504:
            rows.append((a, b))
    print("# a_binary16\tb_binary16\tnearest_even\tnearest_away")
    for a, b in rows:
        even, away = rounded(a, b)
        print(f"{a:04x}\t{b:04x}\t{even:04x}\t{away:04x}")


if __name__ == "__main__":
    main()

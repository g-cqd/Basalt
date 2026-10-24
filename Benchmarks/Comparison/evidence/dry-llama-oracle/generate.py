#!/usr/bin/env python3
"""Writes the oracle cases the driver reads (`cases.txt`) and nothing else; seed fixed so the fixture is reproducible.

    generate.py > cases.txt
    clang++ -std=c++17 -O1 -o harness harness.cpp     # with dry_verbatim.h from extract.py beside it
    ./harness < cases.txt > expected.txt              # one row of logits per case, after llama.cpp's DRY has run

The Swift fixture in Tests/BasaltCoreTests/DRYLlamaOracleTests.swift is `<case line> | <expected row>` for each pair.
A window of 1048576 stands for "the whole history": the driver cannot pass nil, and no case is that long.
"""
import random

random.seed(20261024)
cases = []
for _ in range(600):
    vocab = 3 + random.randrange(4)
    history = [random.randrange(vocab - 1) for _ in range(random.randrange(0, 41))]
    allowed = random.choice([0, 0, 1, 2, 2, 3])
    multiplier = random.choice([0.5, 1.0, 2.5, -0.75])
    base = random.choice([1.0, 1.25, 1.75, 2.0, 3.0])
    window = random.choice([None, None, None, 5, 12, 30, 0])
    breakers = [
        [random.randrange(vocab) for _ in range(random.choice([1, 1, 2, 3]))]
        for _ in range(random.choice([0, 0, 1, 2]))
    ]
    cases.append((multiplier, base, allowed, 1 << 20 if window is None else window, vocab, history, breakers))
print(len(cases))
for multiplier, base, allowed, window, vocab, history, breakers in cases:
    parts = [repr(multiplier), repr(base), str(allowed), str(window), str(vocab), str(len(history))]
    parts += [str(t) for t in history] + [str(len(breakers))]
    for b in breakers:
        parts += [str(len(b))] + [str(t) for t in b]
    print(" ".join(parts))

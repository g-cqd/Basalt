---
status: pending
blocked-by:
date: 2026-10-23
---

# 0016 — The AGX2 operand layer

`Native/crates/agx` recognises every G14 instruction Basalt ships and splits code exactly as the reference does
(domain/agx 0005). The first six floating arithmetic forms now have typed construction; the general
operand renderer remains open. Port the remaining reference operand classes, coverage first: the 42
forms the corpus uses before the other 119.

## First bounded increment

The checked logical-field constructor/editor and exact float-literal codec are implemented (domain/agx
0008). All 17,692 corpus words round-trip losslessly through edits; 10,760 reference patches check six
float forms. Literal/modifier/saturation edits passed 576 fresh-process evaluations on M1/M2 Pro.
The next increment (domain/agx 0009) adds typed operands/textual assembly for six float forms, 3936
reference cases, exact decimal parsing and checked arithmetic-block splicing. Two complete arithmetic
blocks execute bit-exactly on M1/M2. This is not the full operand layer: general rendering, memory/control
operands and whole-program semantic validation remain open, so this item stays pending. Direct focused
kernel authoring beyond the compiler-generated I/O/metadata shell is roadmap 0022.

## What lands

A renderer whose text equals `words.tsv` for all 17,692 corpus words, character for character, and an encoder
for which `encode(decode(word)) == word` on the same set. Claim 8 of domain/agx 0005 moves to REFERENCE-CHECKED.

---
status: pending
blocked-by:
date: 2026-10-23
---

# 0016 — The AGX2 operand layer

`Native/crates/agx` recognises every G14 instruction Basalt ships and splits code exactly as the reference does
(domain/agx 0005). It does not yet say what an operand means. Port the reference's operand classes, coverage
first: the 42 forms the corpus uses before the other 119.

## What lands

A renderer whose text equals `words.tsv` for all 17,692 corpus words, character for character, and an encoder
for which `encode(decode(word)) == word` on the same set. Claim 8 of domain/agx 0005 moves to REFERENCE-CHECKED.

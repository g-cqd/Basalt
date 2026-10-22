---
status: pending
blocked-by:
date: 2026-10-22
---

# 0015 — A true byte alphabet from the tokenizer

A constraint needs the bytes each token writes. Today a `TokenAlphabet` is built from the checkpoint header's
token strings used as their UTF-8, which is exact for ASCII and leaves byte-level tokens that spell a marker
(`Ġ` for a leading space) unreachable. The real bytes are in `BasaltText`'s `TokenPieces`, internal to it.

## What lands

`ModelTokenizer.tokenAlphabet()`, so a constraint sees every token the model can emit, with a test that a
constrained generation can write a string containing a space and a non-ASCII character.

---
status: pending
blocked-by:
date: 2026-10-22
---

# 0015 — A true byte alphabet from the tokenizer

A constraint needs the bytes each token writes, not the UTF-8 of checkpoint token labels (`Ġ` is a
leading-space marker, not the emitted bytes). `ModelTokenizer.tokenAlphabet(logitWidth:)` already
landed in commit 1103139, backed by TokenPieces. TokenAlphabetTests cover spaces, multi-byte text,
control-token exclusion, padded logits and SentencePiece markers. The earlier entry incorrectly
still described the public alphabet as unimplemented.

## What lands

The public API is present. Confirm the remaining end-to-end acceptance criterion: a constrained
generation uses this alphabet and writes a schema-valid string containing a space and a non-ASCII
character. An alphabet round-trip test alone is not that integration test. This item stays pending
until that criterion is checked; do not reimplement the API (release checklist 0026, R3).

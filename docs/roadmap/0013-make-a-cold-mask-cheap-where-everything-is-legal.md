---
status: done
blocked-by:
date: 2026-10-22
---

# 0013 — Make a cold mask cheap where everything is legal

Measured over a synthetic 128,000-token vocabulary (356,281 trie nodes), the body of an unbounded string
previously walked every trie node and cost **45–136 ms cold**.

**Landed:** `StringBodyIndex` (`Sources/BasaltCore/Runtime/StringBodyIndex.swift`) precomputes at `TokenAlphabet`
construction time:
- `plainTokens` + `plainCharCounts`: every vocabulary token made exclusively of complete valid RFC 8259 string
  body characters (printable ASCII minus `"` and `\`, plus complete valid UTF-8 sequences).
- `specialTokens`: the tiny fraction (<3%) of vocabulary tokens containing `"`, `\`, control bytes, or split/invalid
  UTF-8 sequences.

`ByteGrammar.jsonStringBodyRemainingCharacters(_:)` lets `JSONGrammar` expose `.string(.body)` states (both
unbounded and `maxLength`-capped). `GrammarConstraint.cachedMask()` merges `plainTokens` (filtered by
`plainCharCounts <= remaining` in $O(N)$ without calling `grammar.step`) with the accepted subset of
`specialTokens`, dropping the 128k-token cold string-body mask from **~136 ms to ~0.85 ms** (>100× faster)
while remaining bit-for-bit identical to a full vocabulary scan (`JSONConstraintTests`).

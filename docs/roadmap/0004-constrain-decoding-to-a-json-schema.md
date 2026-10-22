---
status: done
blocked-by:
date: 2026-10-22
---

# 0004 — Constrain decoding to a JSON schema

**Landed** as `BasaltStructured` and the generic `ByteGrammar`, `GrammarConstraint` and `TokenTrie` in
`BasaltCore`; the design and its evidence are ADR-0004 and the diary.

`JSONGrammar(schema:)` reads a JSON Schema document (object, array, string with length bounds, enumeration or
`const`, bounded integer, number, boolean, null) and is a `DecodingConstraint` through `GrammarConstraint`,
which `LanguageModel.stream` already takes. Judged by AemiJSON's parser and validator over generated and
mutated documents, by AemiKernel's UTF-8 validator exhaustively for two bytes, and end to end by SmolLM2-135M
writing a tool call that AemiJSON validates (`JSONGenerationTests`, cancelled without the checkpoint).

What remains is in 0012, 0013 and 0014.

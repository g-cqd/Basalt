---
status: pending
blocked-by: 
date: 2026-10-22
---

# 0004 — Constrain decoding to a JSON schema

`JSONObjectSchema` admits one shape: an object of required integer properties in a fixed order. Tool
calls and structured output need strings, enums, booleans, nested objects and arrays.

## Probes

- A byte-level pushdown automaton for a JSON-schema subset, checked against ADJSON's parser on generated
  documents: everything it accepts parses, and every valid instance it was built for is accepted.
- Mask cost per token over a 128k vocabulary, walking a trie of token spellings rather than every token,
  with the per-state cache measured rather than assumed to help.

## What lands

The automaton in `BasaltCore` (no dependency), schema reading in `BasaltText` through ADJSONCore, and
`JSONObjectSchema` kept or retired by measurement.

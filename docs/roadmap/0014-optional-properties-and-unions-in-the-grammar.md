---
status: pending
blocked-by:
date: 2026-10-22
---

# 0014 — Optional properties and unions in the grammar

`JSONGrammar` refuses a schema with an optional property, `anyOf`, `oneOf`, a union of types and `$ref`, each
by name. Tool schemas use them routinely. Each makes the automaton nondeterministic: after an optional key the
next key is one of several, and a union's branch is unknown until its first byte.

## Probes

- Optional properties as a fixed order of keys each of which may be skipped: the state is the index and the set
  of keys that remain legal.
- A union as a choice made by the first byte, with branches whose first bytes overlap refused at compile time
  rather than guessed.
- `$ref` and `$defs` resolved at compile time into the same node table, with recursion refused.

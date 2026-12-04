---
status: done
blocked-by:
date: 2026-10-22
---

# 0014 — Optional properties and unions in the grammar

**Landed** in `Sources/BasaltStructured/JSONGrammar*.swift`:
- **Optional properties:** `JSONGrammar.Node.object(keys:required:children:)` tracks per-property requirement flags
  in canonical order (`properties` or Apple `x-order`), allowing optional properties to be skipped via prefix
  disambiguation (`.beforeKey(canClose:)` + `.keyMatch(start:end:offset:)`) while refusing missing required
  properties, trailing commas, and out-of-order keys.
- **Disjoint unions:** `anyOf`, `oneOf`, and JSON Schema `type` arrays (e.g. `["string", "null"]`) compile to
  `JSONGrammar.Node.union([Int])`, routed deterministically by first byte with overlapping first bytes refused
  at compile time.
- **Local `$defs` / `definitions` + `$ref`:** resolved at compile time into the shared node table with recursive
  cycles and unresolved pointers refused by name.

Verified across `JSONGrammarTests` (optional properties, shared key prefixes, all-optional `{}` objects, `anyOf`,
`oneOf`, type arrays, `$defs`/`$ref`, and cycle/ambiguity refusals) and live Apple `FoundationModels` `@Generable`
structs with `Optional` properties (`BasaltFoundationModelsTests`).

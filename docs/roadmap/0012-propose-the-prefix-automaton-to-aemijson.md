---
status: pending
blocked-by:
date: 2026-10-22
---

# 0012 — Propose the prefix automaton to AemiJSON

ADR-0004 keeps a thin per-byte JSON stepper in `BasaltStructured` because AemiJSON has none: its
`JSONEventStreamReader` costs 115 ns per copy-and-feed, has no `Hashable` state, and accepts the prefix
`ED A0`. A value-type, hashable, prefix-exact incremental validator is useful beyond Basalt (any constrained
generator, any streaming consumer that must stop a bad document at the first byte). It belongs where the
definition of valid JSON lives.

## What lands

A proposal to the AemiJSON owner, with the measurements, and if accepted a `JSONPrefixValidator` in
AemiJSONCore built on AemiKernel's UTF-8 rules, after which `BasaltStructured` keeps only the schema layer.
Not an issue: nothing in AemiJSON is wrong, and no defect was found while using it.

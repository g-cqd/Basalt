---
status: pending
blocked-by: a decision on ADR-0003
date: 2026-10-22
---

# 0009 — Extract BasaltText into its own package

ADR-0003 measured the split: `BasaltText` is the only target with third-party dependencies, and without it
the package resolves 0 external packages instead of 12, at no access-level cost.

## What lands

A package for `BasaltText` and its tests, depending on `BasaltCore` (and `BasaltFormats` in tests) by
product; the root manifest without the three dependencies; `Benchmarks/Package.swift` pointing at it; the
quality gate and workflow covering both. Verified by resolving a client of `BasaltCore` and `BasaltMetal`
only and counting pins, and by the same suite, by name, before and after.

---
status: pending
blocked-by: 
date: 2026-10-22
---

# 0009 — Split Basalt into subpackages

An investigation first, written as an ADR: which seams carry their own dependencies (BasaltText's
Hugging Face stack), their own private API (ANE, AMX, IOReport, MPSGraph's key), their own resources
(BasaltMetal's metallib), and whether Basalt should leave RP for its own repository, as TerminalKit left
Atelier.

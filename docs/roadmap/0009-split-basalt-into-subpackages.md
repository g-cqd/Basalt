---
status: done
blocked-by:
date: 2026-10-22
---

# 0009 — Split Basalt into subpackages

**Closed without a split.** ADR-0003 measured every seam. The text layer is clean (no access-level cost,
12 pins fewer for a client that never reads text), but with swift-transformers accepted by the dependency
rule that saving is resolution weight, not policy, and nothing measured it as a cost. Splitting Metal needs
one internal and the ring types made public; MPS and MPSGraph share 26 package declarations.

Reopen on a client's resolution or build complaint, a platform the Hugging Face stack does not build for, or a
second consumer of the backends that needs a different release cadence.

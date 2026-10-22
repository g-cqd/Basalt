---
status: pending
blocked-by: 
date: 2026-10-22
---

# 0006 — Shrink the duplication baseline

`.dolly-baseline.json` holds 651 fingerprints. Most are the same request forwarding and refusal
boilerplate in every `ComputeBackend` conformance. A protocol extension that supplies the region-only
refusals and the request plumbing once should remove most of them; the baseline is regenerated after,
and only shrinks.

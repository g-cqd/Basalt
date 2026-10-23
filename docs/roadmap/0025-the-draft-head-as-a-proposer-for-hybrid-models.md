---
status: pending
blocked-by:
date: 2026-10-23
---

# 0025 — The draft head as a speculative proposer for hybrid models

A Qwen3.5 checkpoint carries `nextn_predict_layers` trailing blocks, a multi-token-prediction head the loader excludes
from the trunk. Speculative decoding over a recurrent state is refused today because the state cannot be cut back; the
snapshot a chained batch now takes (ADR-0005) is the mechanism a proposer would need.

## What lands

The head loaded and run as a proposer, accepted tokens committed and rejected ones returned to the snapshot, measured
against unproposed chained decoding on the same file.

---
status: pending
blocked-by: 
date: 2026-10-22
---

# 0002 — Replace the deprecated BNNS matrix multiply

`CBasaltBNNS` exists only because `BNNSMatMul` is deprecated and Swift cannot suppress a deprecation
without making the caller deprecated. The SDK's current API is the BNNS graph runtime
(`BNNSGraphCompile…`, `BNNSGraphContextMake…`, `BNNSGraphContextExecute_v2`).

## Probes

- Whether a graph can express the engine's `A · Wᵀ` with the weights mapped, not copied.
- Its fp16 and fp32 rates against `BNNSMatMul` at the calibration shapes, raced in one window.
- Whether it accumulates fp16 operands in fp32, against the oracle's tolerance.

## What lands

The faster correct path behind the same backend, the deprecation gone if the graph wins, and a row in
ADR-0002.

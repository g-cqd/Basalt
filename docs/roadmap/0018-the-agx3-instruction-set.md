---
status: pending
blocked-by:
date: 2026-10-23
---

# 0018 — The AGX3 instruction set

G15 and later (M3 onwards) run an encoding that shares nothing with AGX2 (domain/agx 0002, claims 6 and 7), and
no public description of it is known. Basalt's corpus can be translated for g15g, g16g and g17g offline, which
gives aligned pairs: the same kernel in a known encoding and an unknown one.

## What lands

A first structural description (lengths, the prologue, how a `stop` and a `device_load` are spelled), reached by
differencing translations of kernels that differ in one operation, recorded as domain/agx specifications. No
claim is HARDWARE-VERIFIED without a G15+ machine.

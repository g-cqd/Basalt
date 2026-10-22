---
status: pending
blocked-by: Abysm roadmap 0001
date: 2026-10-22
---

# 0005 — Adopt Abysm for the Objective-C bridges, if it costs nothing

`CBasaltANE` sends messages through hand-cast `objc_msgSend`, with no check that a selector still has the
signature it was cast to. Abysm verifies the runtime signature before invoking and records every
resolution, which is the drift canary ADR-0002 wants. Its resolved call costs about 1.6 µs today
(`NSInvocation` and per-call allocations), against an 89 µs evaluate.

## Blocked by

Abysm's typed fast path (its roadmap 0001). Adoption follows only if a resolved call measures within
noise of a direct `objc_msgSend`.

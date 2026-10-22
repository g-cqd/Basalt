---
status: done
blocked-by:
date: 2026-10-22
---

# 0010 — Gate the documentation layout

`BasaltDocumentationTests` reads `docs/` from disk and checks the law in the white paper: the white paper
under 200 lines, diary files under 256 and named `YYYY-MM-DD-NN.md`, ADRs and roadmap entries numbered from
0001 without gaps or repeats, each opening with its own number, ADR status one of proposed, accepted or
superseded (a superseded one naming `superseded-by`), roadmap status one of pending, blocked or done (a
blocked one naming `blocked-by`).

Each of the eight checks was broken once and fired (diary 2026-10-22-01). The target depends on nothing in
the engine, so it keeps passing while the engine does not build.

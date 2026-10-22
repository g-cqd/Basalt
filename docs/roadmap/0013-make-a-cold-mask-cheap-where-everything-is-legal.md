---
status: pending
blocked-by:
date: 2026-10-22
---

# 0013 — Make a cold mask cheap where everything is legal

Measured over a synthetic 128,000-token vocabulary (356,281 trie nodes), release, on a machine at load 100 or
more, so upper bounds: a state that prunes costs 6 to 23 µs, and a cached mask costs 50 µs. The body of an
unbounded string, where 127,888 tokens are legal, costs **45 ms cold**, against 28 ms for a flat scan, because
the walk visits every node.

It is cached, so it is paid once per distinct state, but a string with a `maxLength` has one state per length
and pays it for each. A 100-character cap is up to 100 cold masks.

## Probes

- Split the mask into a length-independent base (tokens made only of body bytes) and a per-length filter by
  each token's character count, so a capped string costs one walk and a cheap filter per length.
- Per-node cost: 128 ns today against a 26 ns step; the walk's stack of states is the likely remainder.
- Re-measure on a quiet machine before trusting any of the above.

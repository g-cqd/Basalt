---
status: pending
blocked-by: 
date: 2026-10-22
---

# 0008 — A fixture download script

The checkpoint tests read `/tmp/basalt-models` and the Hugging Face cache, and are cancelled with the
missing path when absent. `/tmp` is cleared on reboot, and no script restores the set. One script, with
each file pinned by size and SHA-256, makes the full suite reproducible on any machine.

Some tests reach a checkpoint through a helper that returns nil and then `return`, so they **pass**
rather than cancel when it is absent (diary 2026-10-22-01). Those helpers go through
`ModelFixtures.require` as part of this entry, so a run says what it did not test.

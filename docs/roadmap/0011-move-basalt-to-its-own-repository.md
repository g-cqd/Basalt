---
status: pending
blocked-by:
date: 2026-10-22
---

# 0011 — Move Basalt to its own repository

Nothing outside `basalt/` refers to it except `RP/.project-hooks.yml` and `RP/.github/workflows/basalt.yml`;
`rp-kit` and `rp-studio` reference it nowhere. History is 434 commits on this branch's lineage, to be kept
with a path-filtered extraction. At the root of the new repository the workflow's `package-path: basalt`
becomes `.`, the hook task loses its `cd basalt`, and `Scripts/quality.sh` already runs from its own
directory. Also a chance to give it the git hooks, CONTRIBUTING and licence the sibling packages carry.

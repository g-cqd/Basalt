---
status: blocked
blocked-by: a runner with the macOS 27 SDK
date: 2026-10-22
---

# 0007 — A runner with the macOS 27 SDK

Basalt declares macOS 27; the newest hosted runner image is macos-26. `RP/.github/workflows/basalt.yml`
takes its runner from the `BASALT_MACOS_RUNNER` repository variable. Until a self-hosted runner is
labelled, or a hosted image carries the 27 SDK, the gate is `Scripts/quality.sh` and the pre-push hook.
RP also has no remote yet, so no workflow runs at all.

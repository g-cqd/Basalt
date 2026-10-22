---
status: accepted
date: 2026-10-22
---

# 0001 — Basalt runs on the ecosystem's gates

## Context

Basalt grew inside the RP repository with its own discipline (strict concurrency, strict memory safety,
warnings as errors, an oracle for every backend) but without the gates the g-cqd packages share:
canonical format and metrics, the strict upcoming features, static analyzers, a single quality script,
hooks and the reusable CI workflow. TerminalKit, AemiJSON, aemi and `ask` are the reference setups.

## Decision

1. **Canonical configuration, synced.** `.swift-format` and `.swiftlint.yml` are aemi main's files,
   byte-identical to TerminalKit's, AemiJSON's and Abysm's. `.swift-version` names Swift 6.4.0.
2. **The manifest carries the canonical strict set** that `aemi/scripts/check-manifest-settings.sh`
   requires: `ExistentialAny`, `InferIsolatedConformances`, `InternalImportsByDefault`,
   `MemberImportVisibility`, on top of language mode 6, strict memory safety and warnings as errors.
3. **Metrics are met, not relaxed.** No threshold is changed and no rule is disabled in a file. Every
   function over a line was restructured.
4. **Analyzers gate** with the versions and hashes `ask` and AemiJSON pin. dolly compares against
   `.dolly-baseline.json`, the duplication that predates the gate, as AemiJSON does.
5. **Measurement is a separate package.** `Benchmarks/Package.swift` holds the benchmark suites,
   `BasaltRun` and `GPURoof`, as TerminalKit holds its benchmarks, so the engine's graph no longer
   resolves ordo-one/benchmark and four transitive packages.
6. **aemi is a dev dependency**, resolved only under `BASALT_DEV`, for its `lint` and `format` plugins.
   *(Amended by ADR-0004: aemi is now a normal dependency, for AemiKernel, and the flag is gone.)*
7. **One script, two hooks, one workflow.** `Scripts/quality.sh`; project-hooks' pre-commit lint and a
   pre-push task in `RP/.project-hooks.yml`; `RP/.github/workflows/basalt.yml` calling aemi's reusable
   `swift-quality.yml` with `package-path: basalt`, pinned by SHA.

## Consequences

- A checkout without model checkpoints runs green: a missing fixture cancels its test, naming the file.
- CI cannot pass on a hosted runner. Basalt declares macOS 27 and the newest hosted image is macos-26,
  so the workflow takes its runner from the `BASALT_MACOS_RUNNER` variable (roadmap 0007). Until then the
  enforcement is local, as it is for `ask`.
- Everything lives under `basalt/`, so extracting Basalt into its own repository (roadmap 0009) moves
  the gates with it; only the workflow and hook file would move from RP's root.

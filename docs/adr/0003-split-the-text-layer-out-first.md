---
status: accepted
date: 2026-10-22
---

# 0003 — Keep one package: the splits do not pay

## Context

Basalt is one package of fourteen targets (about 22,000 lines). The question was whether to modularize it
into subpackages, and along which seams. Every claim below was measured on this tree.

## What the structure is

The dependency graph is already a star. Every target depends on `BasaltCore` and on nothing else, except
`BasaltMPSGraph`, which also depends on `BasaltMPS`. No backend knows another, and no target imports a
sibling's internals. `rp-kit` and `rp-studio` reference Basalt nowhere, so Basalt is already independent
of the repository it lives in.

| Target | Files | Lines | Depends on | Reaches |
|---|---|---|---|---|
| BasaltCore | 63 | 7,760 | none | |
| BasaltMetal | 56 | 8,123 | Core | Metal; a `default.metallib` resource bundle |
| BasaltANE (+ CBasaltANE) | 16 | 2,194 | Core | AppleNeuralEngine, private |
| BasaltText | 17 | 1,337 | Core | swift-transformers, swift-jinja, AemiJSONCore |
| BasaltFormats | 10 | 1,098 | Core | |
| BasaltMPS / BasaltMPSGraph | 7 | 740 | Core (Graph also MPS) | MetalPerformanceShaders(Graph); one private key |
| BasaltAMX (+ CBasaltAMX) | 7 | 748 | Core | reserved instructions |
| BasaltBackends | 4 | 363 | Core | |
| BasaltAccelerate (+ CBasaltBNNS) | 4 | 267 | Core | Accelerate (deprecated BNNS) |

## What a split costs, measured

Swift access levels do not cross package boundaries: `package` is package-scoped and `@testable` needs the
module built with testing enabled.

- **`package` declarations:** 26 in MPS, shared with MPSGraph, and 11 in `BasaltCore/Runtime/KeyValueRing.swift`,
  used by Metal's host cache. MPS and MPSGraph therefore stay together; the ring types would become public to
  split Metal.
- **`@testable import BasaltCore`** appears in nine Metal test files. With those imports made plain
  `import BasaltCore`, the Metal tests fail to build on exactly **one** symbol, `LanguageModel.gather`
  (two uses). Every other `BasaltCore` internal the Metal tests touch is already public.
- **`BasaltText` has no access-level cost at all.** It uses no `package` symbol and its tests are
  `@testable` only against `BasaltText` itself.

## What a split buys, measured

- **Dependency resolution.** Removing `BasaltText` and its three dependencies from a copy of the manifest
  makes `swift package resolve` report **0** external packages. The package pins **12** today, every one of
  them because of `BasaltText`. SwiftPM resolves a dependency's whole graph whether or not the client links
  the product, so a client that wants only `BasaltCore` and `BasaltMetal` pays for all twelve today.

  Under the white paper's dependency rule, all twelve are acceptable: seven are Apple's, swiftlang's or
  g-cqd's, and the other five (swift-transformers, swift-jinja, swift-huggingface, eventsource, yyjson) are
  swift-transformers and what it brings, which the rule now accepts by name. **So the 12-to-0 figure is a
  resolution-weight saving, not a policy one.** (An earlier draft of this ADR counted five of them as the cost
  that mattered, from a rule that had not yet accepted swift-transformers.)
- **Private API, by checkout.** Product boundaries already keep a private framework out of a client's
  link line. A package boundary would additionally keep its source out of the client's checkout. That is
  real for compliance review and not measurable here, so it is not counted as a benefit.
- **Release cadence.** The backends change weekly and `BasaltCore`'s contract is what clients bind to. A
  split lets them version apart. Nothing in the tree needs this yet.

## Decision

1. **Keep `BasaltText` in this package.** Its dependencies are all acceptable, and what a split saves is
   resolution weight for a client that never reads text: twelve pins and the time to fetch them. Nothing
   measured that as a cost anyone pays. Reopen if a client reports it, or if a client needs the core on a
   platform the Hugging Face stack does not build for.
2. **Keep the backends in one package.** The split has costs: eleven public ring declarations and one
   public function for Metal, MPS and MPSGraph inseparable, version lockstep to manage, and a CI matrix to
   maintain. Its only measured gain is checkout-level absence of private source. Revisit when a second
   consumer needs a different cadence.
3. **Do not split `BasaltCore`.** `BasaltFormats` needs only its tensor and format types, but no client
   wants less than all of it, and nothing measured a cost.
4. **Move Basalt to its own repository separately** (roadmap 0011), as TerminalKit left Atelier. Its
   scripts, hooks, documentation and manifest already live under `basalt/`; only the workflow and hook file
   at the repository root would move, and `package-path: basalt` becomes `.`.

## Consequences

- The measurements stay as the reopening evidence: the text layer is a clean seam, with no access-level cost.
- The products already isolate private API at link time, which is the property a client that must name none
  needs.

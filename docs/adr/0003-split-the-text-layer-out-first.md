---
status: proposed
date: 2026-10-22
---

# 0003 — Split the text layer out first, and leave the backends together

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
| BasaltText | 17 | 1,337 | Core | swift-transformers, swift-jinja, ADJSONCore |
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

  Under the white paper's dependency rule, seven of the twelve need no justification: swift-asn1,
  swift-collections, swift-crypto and swift-system (Apple), swift-syntax (swiftlang), adfoundation and adjson
  (g-cqd). **Five are outside it**: swift-transformers, swift-jinja and swift-huggingface (Hugging Face),
  eventsource (mattt) and yyjson (ibireme). The benefit that matters is those five, not the twelve.
- **Private API, by checkout.** Product boundaries already keep a private framework out of a client's
  link line. A package boundary would additionally keep its source out of the client's checkout. That is
  real for compliance review and not measurable here, so it is not counted as a benefit.
- **Release cadence.** The backends change weekly and `BasaltCore`'s contract is what clients bind to. A
  split lets them version apart. Nothing in the tree needs this yet.

## Decision (proposed)

1. **Extract `BasaltText` into its own package first.** It is the only split with a measured benefit (12
   packages out of every client's resolution) and no measured cost. It depends on `BasaltCore` as a product.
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

- Step 1 changes the dependency declaration of any client that links `BasaltText`. It is a public contract
  change, which is why this is proposed and not applied.
- `Benchmarks/Package.swift` (BasaltRun reads the tokenizer) would add the new package by path.
- The `BasaltTextTests` fixtures read checkpoints through `BasaltFormats`; the new package's tests would
  depend on it as a product, as they do now.

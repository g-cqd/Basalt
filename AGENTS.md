# Working in Basalt

Basalt is a local inference engine for Apple silicon: a core of protocols, a capability model and a
dispatcher, with every compute backend (Metal, MPS, MPSGraph, the neural engine, AMX, BNNS) and every
model format (GGUF, MLX safetensors) arriving from outside it.

**Read [`docs/WHITE-PAPER.md`](docs/WHITE-PAPER.md) first.** This file records what cannot be derived by
reading the source: the commands, the gates and the traps.

## Commands

```sh
Scripts/quality.sh              # format, metrics, tags, analyzers, benchmarks build, release tests
Scripts/quality.sh --check      # verify only; what the pre-push hook and CI run
Scripts/analyzers.sh            # deadwood, dolly (against .dolly-baseline.json), arcleak
swift package --disable-sandbox lint               # the reusable workflow's lint step
swift test -c release --enable-testable-imports     # tests, without the other gates
BASALT_MEASURE=1 swift test -c release --enable-testable-imports --filter MetalHybridAttributionTests   # a measurement-only suite
cd Benchmarks && swift package benchmark            # the ordo-one suites
Benchmarks/Comparison/build.sh && Benchmarks/Comparison/bench.py verify   # the llama.cpp comparison
```

Build and test in **release, always**. Checkpoint tests read `/tmp/basalt-models` and the Hugging Face
cache; when a file is absent the test is cancelled with its path, so a green run on a fresh machine says
nothing about checkpoints. Say which checkpoints were present when reporting a run.

## Gates

- `.swift-format` and `.swiftlint.yml` are aemi's canonical files. Never edit them here.
- No threshold is relaxed and no rule disabled in a file. A function over a metric is restructured.
- No TODO or FIXME in Swift. Open work is a roadmap entry.
- An analyzer finding is fixed, or accepted where it stands with `// @dl:accept -- why` (`@dw:`, `@al:`).
  The dolly baseline only shrinks; regenerate it after moving lines, and read the diff before committing.
- A suite that prints times, traffic or rates and asserts nothing carries `.measurementOnly`: skipped unless
  `BASALT_MEASURE=1`, and named by the gate's report. A suite with any assertion is never marked so.
- Every step that could change behaviour is checked by comparing the release suite's failed and
  cancelled tests **by name** against the step before.

## Capabilities and private API

ADR-0002 is the rule and its ledger: probe at run time, bind behaviour to the OS build that verified it,
add a row for every new capability. A capability found by reverse engineering is adopted only with a
probe that exercises it, never on the strength of a symbol existing.

## Traps

- **`ANECCompile() FAILED` with no detail: check free disk space first.** The compiler writes a bundle
  under the temporary directory and fails silently when it cannot.
- **Process-wide state in tests races.** Swift Testing runs suites in parallel. A knob a test flips must
  be task-local (`@TaskLocal`, `withValue`), never a shared `Mutex` restored by `defer`.
- **A measurement taken minutes from its control is not a comparison** on this machine: race both arms
  in one process, alternated; report paired medians and spread, not selected minima. Process-level
  comparisons use the explicit `compare-loaded` protocol in `docs/WHITE-PAPER.md`.
- **Disk.** Build trees are about 1.4 GB each. Keep scratch paths under `/tmp/swiftpm-build/` and remove
  ones no longer needed.

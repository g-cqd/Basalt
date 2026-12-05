# Working in Basalt

Basalt is a local LLM & Vision-Language inference engine for Apple Silicon: a core of protocols, a
capability model and a dispatcher, with every compute backend (Metal, ANE, AMX, BNNS, MPS, MPSGraph)
and every model format (GGUF, MLX safetensors) arriving as an independent product, plus companion
packages for the unified CLI/HTTP/MCP server (`Serve/`), benchmarks (`Benchmarks/`), and offline
Rust AGX/HWX research tools (`Native/`).

**Read [`docs/WHITE-PAPER.md`](docs/WHITE-PAPER.md) first.** See [`docs/README.md`](docs/README.md) for the
full user and architecture documentation. This file records what cannot be derived by reading the source:
the commands, the gates, and the traps.

## Commands

```sh
Scripts/quality.sh              # format, metrics, tags, analyzers, Python, Rust Native/, Benchmarks, Serve & root release tests
Scripts/quality.sh --check      # verify only; what the pre-push hook and CI run
Scripts/analyzers.sh            # deadwood, dolly (against .dolly-baseline.json), arcleak
Scripts/fixtures.sh             # download & SHA-256 verify core checkpoints into /tmp/basalt-models
swift package --disable-sandbox lint               # the reusable workflow's lint step
swift test -c release --enable-testable-imports     # root tests, without the other gates
swift test --package-path Serve -c release          # CLI/HTTP/MCP/accelerator tests
BASALT_MEASURE=1 swift test -c release --enable-testable-imports --filter MetalHybridAttributionTests   # a measurement-only suite
cd Benchmarks && swift package benchmark            # the ordo-one suites
Benchmarks/Comparison/build.sh && Benchmarks/Comparison/bench.py verify   # the llama.cpp comparison
```

Build and test in **release, always**. Checkpoint tests read `/tmp/basalt-models` (or `BASALT_MODELS`) and
the Hugging Face cache; when a file is absent the test is cancelled with its path, so a green run on a fresh
machine says nothing about checkpoints. Say which checkpoints were present when reporting a run.

## Gates

- `.swift-format` and `.swiftlint.yml` are aemi's canonical files. Never edit them here.
- No threshold is relaxed and no rule disabled in a file. A function over a metric is restructured.
- No TODO or FIXME in Swift. Open work is a roadmap entry in `docs/roadmap/`.
- An analyzer finding is fixed, or accepted where it stands with `// @dl:accept -- why` (`@dw:`, `@al:`).
  The dolly baseline only shrinks; regenerate it after moving lines, and read the diff before committing.
- A suite that prints times, traffic or rates and asserts nothing carries `.measurementOnly`: skipped unless
  `BASALT_MEASURE=1`, and named by the gate's report. A suite with any assertion is never marked so.
- Every step that could change behaviour is checked by comparing the release suite's failed and
  cancelled tests **by name** against the step before.
- `BasaltDocumentationTests` enforces the documentation law on `docs/WHITE-PAPER.md`, `docs/adr/`,
  `docs/roadmap/`, `docs/diary/`, and `docs/domain/`.

## Capabilities and private API

ADR-0002 is the rule and its ledger: probe at run time, bind behaviour to the OS build that verified it,
add a row for every new capability. A capability found by reverse engineering is adopted only with a
probe that exercises it, never on the strength of a symbol existing.

## Traps

- **`ANECCompile() FAILED` with no detail: check free disk space first.** The compiler writes a bundle
  under the temporary directory and fails silently when it cannot.
- **`aned` program slot exhaustion in sequential ANE tests (`status=0xf / 0x9 Request cancelled`):**
  Scope ANE sessions (`BasaltEngineSession` / `ANEFullTransformer`) so previous ANE programs deallocate
  before compiling another full model in the same test process.
- **Process-wide state in tests races.** Swift Testing runs suites in parallel. A knob a test flips must
  be task-local (`@TaskLocal`, `withValue`), never a shared `Mutex` restored by `defer`.
- **A measurement taken minutes from its control is not a comparison** on this machine: race both arms
  in one process, alternated; report paired medians and spread, not selected minima. Process-level
  comparisons use the explicit `compare-loaded` protocol in `docs/WHITE-PAPER.md`.
- **Disk.** Build trees are about 1.4 GB each; keep Release-only builds and clean
  `/private/var/folders/*/*/T/basalt-tests-*` when running repeated full gates.

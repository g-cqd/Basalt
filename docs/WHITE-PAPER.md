# Basalt — Project White Paper

The rules this package runs on. Read it at the start of every iteration. It is a statement of principles,
capped at 200 lines; probe history belongs in `docs/diary/`, decisions in `docs/adr/`, open work in
`docs/roadmap/`.

## The goal

State of the art in four things, each measured and none traded for another without saying so: throughput,
latency, memory, and energy. Energy is a first-class axis, not a footnote: on a laptop the engine that
finishes a token on the neural engine at a fraction of the joules beats the faster one that does not.

Everything that can be built with is on the table: public APIs, private ones under ADR-0002, the
ecosystem's libraries, and the hardware's undocumented instructions. A capability is considered because it
might move one of the four numbers, and adopted only when a measurement says it did.

## The evidence rule

Every claim is named, given a probe that could fail, run, and recorded in the diary before it is acted
on. A probe that cannot fail is not a probe: a new gate is broken on purpose once to prove it fires. An
unprobed claim is written as an open question, never as a fact.

This package's history is mostly corrections of confident beliefs: a "host gap" that was the probe
re-planning itself, a sampling share that was thermal drift between two windows, a 27% GEMV sag that was
the machine throttling. Each was undone by measuring again, not by arguing.

## Measurement

- **Race in the same window.** In-process kernels alternate arms; process-level comparisons use
  adjacent, balanced AB/BA pairs. Consecutive runs of this machine differ by more than most effects
  worth measuring, so a number taken minutes apart from its control is not a comparison.
- **Shared load is a separate protocol.** `compare-loaded` records contention, paired ratios and
  intervals after a workload soak, with exact-output and artifact checks. It needs no quiet-window
  wait or idle-floor calibration, and claims observations under that recorded load, not quiet-machine
  absolute performance. The existing strict `measure` protocol and correctness thresholds stay intact.
- **Report median and spread, never the best run.** Percentiles, not averages.
- **Release builds only.** Tests run with `-c release --enable-testable-imports`; a debug build measures
  a program nobody ships.
- **Name the machine and the OS build** beside every number. A number without them cannot be checked.

## Correctness

- **One oracle.** `ReferenceBackend` is the independent acceptance gate in `BasaltBackends`.
  Optimized backend targets depend on it only in tests; clients may explicitly register it as a
  conservative fallback. Keep its arithmetic fixed; performance changes belong in other providers.
- **One opinion about JSON, and it is AemiJSON's.** What is valid JSON, what conforms to a schema and what a
  well-formed string is are decided by AemiJSON and AemiKernel. This package writes the stepper a mask needs and
  judges it against them; it does not restate their rules (ADR-0004).
- **Refuse rather than approximate.** A checkpoint term the engine cannot express is refused with its
  name, never substituted. Plausible fluent output from the wrong model is the failure this engine is
  built to prevent.
- **Never trade correctness for speed.** `-Ounchecked` is banned. Speed comes from doing less work.

## Capabilities are bound to the OS that verified them

Basalt reaches private frameworks (AppleNeuralEngine, IOReport, an MPSGraph key) and hardware that
differs per part (AMX, SME, the neural engine). The rule, recorded in ADR-0002:

1. **Probe at run time, never infer.** Presence is checked by the runtime itself: a symbol by `dlsym`, a
   class by the Objective-C runtime, a selector by its signature, a device by the IO registry, an
   instruction by a guarded trap. An OS version alone never establishes that something exists.
2. **Behaviour is bound to the build that verified it.** What a capability *does* (what compiles, what
   precision it keeps) is recorded with the OS build it was measured on, and code that relies on it
   names that build. On another build it is reported in the backend's provenance, and a test that pins
   the behaviour is scoped to the releases it was measured on.
3. **The ledger is ADR-0002's table.** A capability enters it with its probe, its gate and its build, and
   a changed behaviour is a new row, not an edit.

## Private API is confined

Each private surface lives in a target of its own behind `ComputeBackend`: `CBasaltANE`/`BasaltANE`,
`CBasaltAMX`/`BasaltAMX`, `CBasaltMeter`, and `BasaltMPSGraph` for one key. A client that must name no
private API links products that contain none, and `BasaltCore` never does.

## Package strictness

Swift 6 language mode plus `StrictMemorySafety`, `ExistentialAny`, `InferIsolatedConformances`,
`InternalImportsByDefault`, `MemberImportVisibility`, and warnings as errors, on every Swift target.
`.swift-format` and `.swiftlint.yml` are aemi's canonical files, never edited here: a change is made in
aemi and synced. Shipped sources hold no force unwrap and no `try!`.

Do not add a setting that is not here, and do not remove one without a probe showing the package is
better without it.

## Dependencies

The engine's graph is what a client resolves, so it carries only what a library needs. Measurement
tools live in `Benchmarks/Package.swift`; lint tooling resolves only under `BASALT_DEV`.

**Dependencies from g-cqd, Aemi-Studio, Apple and swiftlang need no justification** beyond a use: they are
the ecosystem's own and the toolchain's. **So is swift-transformers**, a very specific one, together with the
packages it brings (swift-jinja, swift-huggingface, eventsource, yyjson). Anything else is named for one job in
the manifest, with what was considered and rejected, because a client resolves it too. Every dependency is
pinned.

## Gates

`Scripts/quality.sh` is the only entry point: format, metrics, no TODO or FIXME, the three static
analyzers, the benchmarks package build, release tests. `--check` verifies without rewriting, which is
what the pre-push hook and CI run. A finding is fixed, or accepted where it stands with a written reason.
Baselines exist only for duplication that predates the gate, and they shrink.

## Documentation law

| Path | Rule |
|---|---|
| `docs/WHITE-PAPER.md` | Principles, never a log. Capped at 200 lines. |
| `docs/adr/NNNN-title.md` | One decision per file. A decision changed by evidence is superseded by a new ADR. |
| `docs/roadmap/NNNN-title.md` | One claimable unit of work per file, declaring `status:`. |
| `docs/diary/YYYY-MM-DD-NN.md` | The working log, where probe history lives. Capped at 256 lines. |
| `docs/domain/AREA/NNNN-title.md` | A specification reconstructed by reverse engineering, one subject per file. Declares `status:` and `verified-on:`; every claim is a row of a `Claim / Evidence / Verdict` table whose verdict is HARDWARE-VERIFIED, OBSERVED, REFERENCE-CHECKED, INFERRED or UNKNOWN. |

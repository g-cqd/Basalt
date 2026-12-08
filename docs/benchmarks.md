# Benchmarks & Verification

Basalt's engineering rule is stated in [`docs/WHITE-PAPER.md`](WHITE-PAPER.md): **every performance claim is paired, exact-output verified, built in Release mode, and names the machine and OS build.**

## Verified Apple M3 Comparison vs `llama.cpp`

- **Machine:** Apple M3 (10-core `applegpu_g15g`, 16-core `h15g` ANE, 16 GB unified memory, 100 GB/s nominal / 92.8 GB/s measured GPU DRAM read roof)
- **OS & Toolchain:** macOS 27.2.1 (`26B131`), Swift 6.4.2 Release
- **Workload:** ~800 prompt tokens (`Benchmarks/Comparison/prompt-long.txt`), 64 greedy decode tokens (`tg64`), **EXACT** bit-for-bit greedy token parity verified against `llama.cpp` (`llama-bench`) and `ReferenceBackend`.

### Compiled Metal vs `llama.cpp` (Idle GPU)

| Model | Basalt Prefill (`t/s`) | `llama.cpp` Prefill (`t/s`) | Prefill Ratio | Basalt Decode (`t/s`) | `llama.cpp` Decode (`t/s`) | Decode Ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `SmolLM2-135M f16` | **8,541** | 8,484 | `1.01×` | **249.4** | 193.0 | **`1.29×`** |
| `SmolLM2-135M Q8_0` | 7,861 | 8,154 | `0.96×` | **401.7** | 226.8 | **`1.77×`** |
| `Qwen3-0.6B Q8_0` | 2,183 | 2,267 | `0.96×` | **116.0** | 99.6 | **`1.16×`** |
| `Gemma-4-E2B Q4_0` | 1,533 | 1,802 | `0.85×` | 43.2 | 44.1 | `0.98×` |
| `Qwen3.5-4B Q4_K_M` | **250.2** | 233.0 | **`1.07×`** | **25.0** | 21.8 | **`1.15×`** |

### Full Fused ANE: The Killer Combo (`--ane-hybrid`) & Pure ANE (`--ane`)

Chunk width `--ane-chunk 256`, ~800 prompt tokens, 64 greedy decode tokens, **EXACT** greedy token parity:

| Model | Mode | Prefill (`t/s`) | Decode (`t/s`) | GPU Usage |
| --- | --- | ---: | ---: | --- |
| `SmolLM2-135M f16` | Killer Combo (`--ane-hybrid`) | **6,397** | **229.8** | Decode only |
| | Pure ANE (`--ane`) | **6,437** | **104.6** | **0% GPU** |
| `SmolLM2-135M Q8_0` | Killer Combo (`--ane-hybrid`) | **5,898** | **333.4** | Decode only |
| | Pure ANE (`--ane`) | **4,753** | **105.3** | **0% GPU** |
| `Qwen3-0.6B Q8_0` | Killer Combo (`--ane-hybrid`) | **1,347** | **77.1** | Decode only |
| | Pure ANE (`--ane`) | **2,031** *(379 ms TTFT)* | **40.4** | **0% GPU** |

### Hardware Roofline Utilization (Apple M3)

| Metric | M3 Hardware Ceiling | Basalt Measured | Utilization |
| --- | --- | --- | ---: |
| GPU DRAM Read Bandwidth (Decode GEMV) | 92.8 GB/s | **88.4 – 90.4 GB/s** (`Q4_0` / `Q8_0` / `Q4_K`) | **95–97%** |
| GPU FP16 Matrix Throughput (Prefill GEMM) | 3.04 TFLOP/s (Apple MPS) | **2.64 – 2.85 TFLOP/s** (packed 4/6/8-bit direct) | **87–94%** |
| Structured JSON 128k Vocab Mask (Unbounded String) | — | **1.00 ms** cold / **0.077 ms** cached | **179×** vs flat scan |

### Native NEON ANE HWX Compiler, AMX Extended ISA & AGX Raytracing (M1 / M2 Pro / M3)

| Workload | Machine / Build | Measured | Speedup / Notes |
| --- | --- | ---: | --- |
| ANE NEON HWX INT4 `2048×2048` (`S=128`) | M3 (`h15g`, `26B131`) | **`0.13 ms`** compile · **`178.0 µs`** eval (**6.03 TOPS**) | **12.5×–25.5×** faster compile+load & **1.54×–1.66×** faster eval vs MIL FP16 |
| ANE NEON HWX INT4+SiLU `2048×2048` (`S=128`) | M2 Pro (`h14s`, `26B123`) | **`0.16 ms`** compile · **`488.5 µs`** eval (**2.20 TOPS**) | Byte-identical 16-bank `__KERN_0` layout to M3 (`maxErr = 0.0075`) |
| ANE HWX Disk Cache (`SmolLM2-135M-f16` 30-layer) | M3 (`h15g`, `26B131`) | **`2.81 s`** warm vs `16.07 s` cold | **5.7×** faster `ANEFullTransformerTests` (**9.7×** on FFN stages) |
| ANE Path-Tracing Denoiser (`512×512`, 3× 3×3 conv) | M2 Pro (`h14s`, `26B123`) | **`1.71 ms`** (**584 FPS**, **4.58 TFLOP/s**) | Runs at **0% GPU** via `MetalANEEventBridge` |
| ANE Neural Radiance Cache (`65K` hits, 4-layer MLP) | M2 Pro (`h14s`, `26B123`) | **`1.31 ms`** (**49.9 M hits/s**, **1.25 TFLOP/s**) | Replaces multi-bounce SW BVH at **0% GPU** |
| AMX `genlut` mode 13 + `matint` Q4×INT8 (`16×4096×4096` cold DRAM) | M3 (`26B131`) | **`0.892 ms`** (**601.8 GOP/s**) | **2.90×** faster than FP16 AMX (`2.583 ms`, 32 MB vs 8 MB weights) |
| AMX Dual-Cluster FP16→FP32 (`2×` P-core threads) | M2 Pro (`26B123`) | **2.91 TFLOP/s** | `1.86×` scaling across M2 Pro's 2 independent P-cluster AMX units |
| Metal Raytracing (32K tris, 1.05M rays) | M3 (`g15g`) vs M2 Pro (`g14s`) | **`1.10 ms`** (`955.2 Mrays/s`) vs `2.74 ms` (`382.4 Mrays/s`) | `2.5×` HW RT (`0x5f`) advantage on M3 over M2 Pro SW BVH |

## Running Benchmarks Yourself

```bash
# 1. Build basalt-run and the comparison harness
Benchmarks/Comparison/build.sh

# 2. Verify exact token parity against llama.cpp before measuring
Benchmarks/Comparison/bench.py verify

# 3. Run paired AB/BA comparison (quiet machine) or shared-load protocol
Benchmarks/Comparison/bench.py measure
Benchmarks/Comparison/bench.py compare-loaded

# 4. Run microbenchmarks (ordo-one package-benchmark)
cd Benchmarks && swift package benchmark

# 5. Run opt-in Metal attribution & DRAM traffic suites
BASALT_MEASURE=1 swift test -c release --enable-testable-imports --filter MetalDecodeAttributionTests
```

## SwiftSE: Writing Swift Against a Package's Own Tests (`Benchmarks/SwiftSE`)

A model-quality benchmark, not a speed one: can the model under test write Swift that compiles under Swift 6 strict
concurrency and passes a real package's tests? Built from the `aemi` package at a pinned commit.

- **A task** is one function of a package module with its body removed. The model sees the whole file (cut to ±220
  lines around the function only past 900 lines) with the body replaced by a marker, and replies with the function; the harness splices in only the body it
  wrote (the signature and modifiers stay the original's), rebuilds, and runs that module's test target. A task passes
  when the tests exit 0; a crash, a failure, a compile error or a timeout fails it.
- **Only functions the tests catch** become tasks: extraction replaces each candidate's body with `fatalError` and keeps
  it only if the module's tests then fail. A pass therefore means the tests ran a working body.
- **Splits** are fixed by a hash of the task id: `dev` (about 60%) for iterating, `confirm` held out and scored once.
- **Requests** go to a Basalt server's `/v1/chat/completions` with the model card's coding settings (temperature 0.6,
  top-p 0.95, top-k 20), no thinking budget and 6,144 completion tokens, one seed per sample: reasoning models loop at
  low temperature, and an unbounded budget is what shows whether they do. Every answer records its finish reason,
  token counts and how repetitive its reasoning was (share of repeated 80-character windows, most-repeated line).
- **Two phases** (`generate`, then `check`), so the model and the builds never hold memory at the same time:
  `phases.sh` starts the server at utility QoS with one slot, generates every answer into `<out>.answers.jsonl`,
  stops the server (freeing ~7 GB), then builds and tests each answer at background QoS with two compile jobs. Both
  phases resume, and both wait while the kernel reports less than 30% of memory available. A 9B model decoding next to
  an eight-way Swift build once paged a 16 GB machine hard enough to stall an app's main thread for six minutes.
- **A build that times out** is the machine's fault, not the answer's: it is recorded as `build_timeout`, left out of
  the score, and checked again on resume.
- **Context** (`--context declarations`, the default): besides the file, the prompt carries the outlines of the types
  the file names from elsewhere in its module (bodies elided, comments dropped, most-mentioned first, at most 12,000
  characters; median about 250 tokens). Without them six of seventeen no-thinking compile errors on aemi were guessed
  APIs of such types. `--context none` reproduces the file-only prompts.
- **Thinking** (`--thinking off|on|auto`): Ornith averages tens of thousands of thinking tokens on coding problems, so
  on a 16 GB Mac thinking runs are hours per task; `off` answers in about a minute.
- **The task list** for `aemi` at `f02b6c6` is `Benchmarks/SwiftSE/data/aemi-f02b6c6-functions.jsonl`: 76 tasks over
  eight modules (44 dev, 32 confirm), every one checked to fail its module's tests with the body removed.
- **Builds lift type-check time budgets.** Several family packages fail a build when one function takes more than
  100 ms to type-check; on a loaded M3 a test function took 122 ms and a commit that builds when idle failed. The
  harness passes `-warn-long-function-bodies=60000` and `-warn-long-expression-type-checking=60000`, which override the
  package's, so a pass never depends on how busy the machine is.

```bash
# A scratch copy of the package: the harness rewrites files while a task runs.
git -C path/to/aemi archive <commit> | tar -x -C /tmp/aemi-bench
python3 Benchmarks/SwiftSE/swiftse.py extract --package /tmp/aemi-bench \
    --modules AemiColor,AemiDiff,AemiLexers,AemiText,AemiUnicode,AemiInterner,AemiMetrics,AemiKernel \
    --per-module 10 --out tasks.jsonl
Benchmarks/SwiftSE/phases.sh model.gguf swiftse.py --package /tmp/aemi-bench \
    --tasks Benchmarks/SwiftSE/data/aemi-f02b6c6-functions.jsonl --split dev --out dev.jsonl
python3 Benchmarks/SwiftSE/swiftse.py score dev.jsonl
python3 -m unittest discover -s Benchmarks/SwiftSE   # the harness's own tests
```

### SwiftSE-Commits: Real Changes From the Family's History (`swiftse_commits.py`)

A task is a commit that changed one to three Swift source files (at most 150 lines, nothing but Swift under
`Sources/` and `Tests/`) together with tests. The model sees the request, the complete source files the commit
touched as they were before it, and the commit's test changes, and replies with SEARCH/REPLACE edits; the harness
applies them at the parent with the commit's tests checked out, builds, and runs the touched test targets. Only commits
whose tests fail at the parent (a test failure or a compile error) and pass at the commit become tasks.

- **The request** is the commit message, or (`--statement session`) the prompt that led to the commit in an ask
  session, found by the commit's subject line in the session's tool calls.
- **Identifying data is stripped** (`scrub.py`) from every message and prompt before it is stored: the user name and
  home paths, both development identities' names, accounts and email addresses, the terms the personal identity
  forbids, host names, email and IP addresses, UUIDs and anything shaped like a credential. The terms are read at run
  time from the `dev-identity` configuration, so the code names none of them. Work sessions are not read.
- **Scratch clones** live one per directory under `--work`, so a package that prefers a sibling checkout (Loom) never
  finds another task's clone; the source repositories are only read.

```bash
python3 Benchmarks/SwiftSE/swiftse_commits.py candidates --root ~/Developer/family --per-repo 4 --out cands.jsonl
python3 Benchmarks/SwiftSE/swiftse_commits.py validate --cands cands.jsonl --work /tmp/swiftse-commits --out tasks.jsonl
python3 Benchmarks/SwiftSE/swiftse_commits.py link --tasks tasks.jsonl
Benchmarks/SwiftSE/phases.sh model.gguf swiftse_commits.py --tasks tasks.jsonl --work /tmp/swiftse-commits \
    --split dev --out dev.jsonl
python3 Benchmarks/SwiftSE/swiftse_commits.py score dev.jsonl
```

### Likelihood: Teacher-Forced Scores of the Original Code (`swiftse.py likelihood`, `corpus.py`, `compare.py`)

Sampled pass rates are too noisy to see a small change to a model: one sample a task left about ±10 points between two
prompt variants on 44 tasks. `swiftse.py likelihood` instead asks the server's `POST /v1/score` how likely the model
finds each task's original function body as the reply, in one deterministic pass; `compare.py` pairs two runs task by
task with a bootstrap interval. Rewriting a tensor as F16 without changing it moves no task by more than 3e-4, so
changes of 1e-3 and up are the model's, not the measurement's.

- **Styles** (`--style`): `file` is the generation prompt (whole file, module declarations); `window` the same request
  with `--window` lines either side of the function and no declarations; `completion` the code before the body as a raw
  prompt, no chat template, the body as its continuation.
- **The family corpus** (`data/family-corpus.jsonl`): 204 functions, six per package over 34 family packages (Aemi,
  Basalt itself and packages with uncommitted sources left out), 129 dev and 75 confirm. `corpus.py snapshot` archives
  each package's `HEAD` into a directory named by its commit; `--package` then names that root. Never built or tested.

```bash
python3 Benchmarks/SwiftSE/corpus.py snapshot --root ~/Developer/family --repos AemiCSV,AemiJSON --into CORPUS
python3 Benchmarks/SwiftSE/corpus.py extract --into CORPUS --per-repo 6 --out corpus.jsonl
Benchmarks/SwiftSE/withserver.sh model.gguf python3 Benchmarks/SwiftSE/swiftse.py likelihood --package CORPUS \
    --tasks corpus.jsonl --split dev --style completion --thinking off --out base.jsonl
python3 Benchmarks/SwiftSE/compare.py base.jsonl edited.jsonl
```

## Quality Gate & Verification (`Scripts/quality.sh`)

`Scripts/quality.sh --check` is the single canonical gate enforced locally and in CI:

1. **`swift-format --strict`** across all Swift sources, tests, `Serve/`, and `Benchmarks/` (using Aemi's canonical `.swift-format`).
2. **`swiftlint --strict`** size and complexity metrics on `Sources` and `Serve/Sources` (never conflicts with `swift-format`).
3. **Zero `TODO` / `FIXME`** markers in Swift sources (open work is tracked in `docs/roadmap/`).
4. **Static analyzers (`Scripts/analyzers.sh`):** `deadwood` (unused code), `dolly` (duplication against `.dolly-baseline.json`), and `arcleak` (memory/retain-cycle leaks).
5. **Python harnesses:** `test_test_report.py`, `test_run_tests.py`, and `Benchmarks/Comparison` protocol unit tests.
6. **Rust `Native/` workspace:** `cargo fmt --check`, `cargo clippy --release --all-targets -- -D warnings`, and `cargo test --release`.
7. **Companion builds & tests:** `Benchmarks` Release build and `Serve` Release test suite (including live CLI/HTTP/MCP, Killer Combo, Pure ANE, and SmolVLM-256M vision tests).
8. **All 12 root Release test targets** via `Scripts/run-tests.py`, reporting started/passed/failed/cancelled/skipped counts by name (including `BasaltDocumentationTests` enforcing the documentation law).

### Fixture Management

```bash
Scripts/fixtures.sh --list   # show present vs missing pinned checkpoints
Scripts/fixtures.sh          # download & SHA-256 verify core tier into /tmp/basalt-models
Scripts/fixtures.sh extra    # also fetch extra tier
```

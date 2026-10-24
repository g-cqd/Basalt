---
status: pending
blocked-by:
date: 2026-10-23
---

# 0026 — Complete and harden the production inference path

The user has reset the priority from ISA research to completing Basalt. AGX/ANE research remains
available, but is not a release dependency. This is the checklist of delivery work; it does not claim
a comprehensive security audit or promise performance that has not been measured.

## First-release boundary

The declared platform remains Apple silicon, macOS 27 and Swift 6.4 (`README.md`). Publish an explicit
model/quantisation/backend support matrix rather than interpreting every parsed checkpoint or exposed
backend as a supported inference combination. Public-API Metal is the performance baseline; optional
private backends must report unavailable or unsupported cases accurately. Experimental AGX execution
and raw authored-HWX loading are excluded. Speculation stays optional until it wins end to end.

A supported combination must load, tokenize, prefill, generate and stop correctly, with bounded
allocation requests, understandable failures and reusable/resettable state. A green run with absent
fixtures is not acceptance for that combination.

## Ordered delivery slices

| ID | Priority | Outcome | Current evidence / next check |
|---|---|---|---|
| R1 | First | Malformed file offsets and derived byte counts throw instead of terminating the client. | Fixed unchecked arithmetic in GGUFFormat.load, SafetensorsFile.init and QuantisationScheme.byteCount. All three tiny-file reproducers trapped before the fix; seven focused tests (13 cases) now pass in release. Invalid block geometry is also refused. Remaining review: other shape/stride calculations, duplicate/sharded names and allocation budgets; this is not a claim that every loader field is hardened. |
| R2 | First | Record the supported model/backend matrix and close production generation/state blockers. | Hybrid changes merged at 6d893dc. Fixed new-sequence cache reuse in LanguageModel.generate and stream, including a stream whose cache changes before first iteration; reset is explicit. GenerationCacheLifecycleTests covers 11 cases. Chained cancellation now drops undelivered output/state, including a buffered stop, with 54 synthetic delivery scenarios. Per-operation capacity refusals now preflight every used attention slot before any block mutates. Late host hybrid failures now quarantine recurrent state until reset; explicit failure-injection tests cover post-recurrence and head errors. Per-layer/whole-cache truncation now enforce the same recurrent absolute-position policy, preserving no-ops and checkpoint/replay. Dense partial-forward recovery and remaining coverage below are still open. M5 acceptance remains partial. |
| R3 | Next | Supported tokenizer/constraint combinations emit the bytes the schema actually validates. | ModelTokenizer+Alphabet.swift and TokenAlphabetTests already exist (roadmap 0015 is partly stale). Confirm the end-to-end space/non-ASCII acceptance case. JSONGrammar+Compile explicitly refuses optional properties/unions/references; document the supported subset, or implement each needed extension separately (0014), never silently approximate. |
| R4 | Next | Reproduce correctness from a clean checkout with named fixture coverage. | Scripts/fixtures.sh pins the core tier; 0008 tracks missing extra fixtures. Scripts/test-report.py identifies cancellations. Pin missing provenance before accepting new fixture bytes; never adjust frozen expected tokens to a different export. Six assertion-free measurement suites are now opt-in with BASALT_MEASURE=1; actual correctness assertions remain in the default gate. The report names their skips and independent capability skips without treating them as missing fixtures. The initial stopped full-run attempt remains incomplete, not retroactively green. |
| R5 | Release gate | Execute the canonical gate on a runner with the declared SDK and report failures/cancellations by name. | Scripts/quality.sh is the entry point. Hosted/owned macOS 27 runner remains externally blocked (0007). Confirm runner configuration rather than assuming the workflow executes. |
| R6 | After correctness | Improve production TTFT, prefill/decode throughput and peak memory against a stable baseline. | Use representative 0.8B/2B/9B checkpoints in Comparison and existing Metal attribution tools. Record prefill chunk size, decode batch size, model hash and memory budget. Packed GEMM (0023), recurrent prefill (0024), submission overhead and buffer reuse are candidates, not preselected bottlenecks. The q8_0 block GEMV is integrated: 2.7% lower decode time in the final 16-pair 0.8B Q8_0 shared-load study, with exact outputs and unchanged frozen assertions (b56e3f0). This is not a quiet absolute, prefill or full-process win. |
| R7 | Release gate | Give library users a minimal working loading/generation example and honest limitations. | README lists products and requirements; check the public usage path and publish the supported matrix, setup, failure behavior and optional-backend caveats. Energy must be reported as unavailable when counters/calibration are insufficient, not as zero. |

## R2: remaining state boundaries and coverage

The read-only hybrid audit identified these state boundaries; distinguish the reproduced fix from open probes:

- Per-operation capacity failure is now preflighted before early recurrent or attention blocks change.
  ForwardCapacityRecoveryTests checks fresh/existing contexts, refuse/sliding windows, both logits APIs,
  a full later attention slot, retry of an unchanged fresh cache and reset equality.
- Late host hybrid backend failures now invalidate recurrent state independently of its consumed count;
  generation/continuation and Metal handoff refuse it until reset. ForwardFailureRecoveryTests injects
  failures after recurrent mutation and at the head, and verifies exact regeneration after reset.
  This is not transactional rollback. Dense partial-forward recovery and actual GPU failure injection remain open.
- Chained cancellation is fixed for observed delivery boundaries: dense/hybrid, refuse/sliding caches,
  all batch offsets, buffered stops, exact state/continuation and constraint progress. Mid-prefill
  interruption and injected rollback/device failure remain unverified. Dropping an iterator without
  another next() is not an automatic cancellation/cleanup operation; reset before a new sequence.
- Per-layer and whole-cache truncation share checked resident/absolute-coordinate validation for both
  concrete caches. No-ops preserve device snapshots; real trims require recurrence already restored to
  the target absolute end. Host/device regression tests cover eviction, later-layer rejection, checkpoint
  restoration and the existing cancellation/replay paths. Shared-cache concurrency remains forbidden.
- Shared-cache concurrency is still forbidden, not atomically leased by the new freshness checks.
  Optional speculative entry points need a separate ownership/freshness audit.

Existing acceptance is scoped, not a blanket support claim. Diary 2026-10-23-11 G8/G13 records the
0.8B Q8_0/Q4_0 and 2B Q4_K_M checks (including the 810-token llama.cpp comparison). G9/G10/G21 records
the 9B matching at 143 tokens but an unresolved long-prompt cross-runtime divergence; disagreement
between llama.cpp's own CPU/Metal paths does not settle the exact answer. Hybrid MLX, sampled or
grammar-constrained hybrid runs and injected GPU submission failure remain coverage gaps.
Real-checkpoint reset/regenerate is covered for the 0.8B Q8_0 model after normal and cancelled runs
(MetalHybridResetTests), not for the entire model/backend matrix. Do not present missing coverage as either correctness or a confirmed bug.

## Work parked off the critical path

- Broader AGX2/AGX3 instruction coverage and compiler/optimizer construction (0016–0022).
- Direct authored-HWX loading and additional entitlement investigation (0001/0019).
- Speculation tuning unless profiling shows a plausible end-to-end advantage (0025).
- API-bridge replacement, repository moves and structural cleanup that do not block the supported path.

Existing tools can be used to diagnose a demonstrated production bottleneck. No experimental route
becomes the default merely because it computes the right result or is smaller than compiler output.

## Verification and coordination

Keep increments small: reproduce a defect, add the focused regression, fix it, then run the touched
suites from one release build. At an integration boundary, run the broader quality gate once and compare
failed/cancelled tests by name; do not repeat multi-machine matrices after every intermediate edit.
The frozen host oracles/tolerances and canonical quality thresholds remain unchanged.

The primary agent owns loader/core/text work and main. The GPU agent audits the merged hybrid/Metal
path in its existing worktree, reporting evidence and missing coverage separately from confirmed
bugs. Harness chat/wait are available for quick coordination; the file mailbox remains the record.
Quiet-machine absolute measurements retain the lease, thermal, quiet-host and calibration requirements.
The user-approved compare-loaded protocol instead records balanced paired observations under shared
load, with artifact/output checks and a workload soak; it does not wait for idle hardware or claim
quiet absolute performance. Correctness thresholds are unchanged.

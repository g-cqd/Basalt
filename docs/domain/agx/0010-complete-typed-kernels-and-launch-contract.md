---
status: draft
verified-on: applegpu 28dd80468d4a6c94fa4dac34ed488196f5fedc5f; M1 macOS 27.2 (26B5101f), M2 Pro macOS 27.2 (26B5112a)
---

# 0010 Complete typed kernels and launch contract

`Native/kernels/agx2/complete` authors the entire executable entry. `Kernel` constructs instructions
through typed I/O and arithmetic, not copied prologue bytes. A compiler-produced pipeline metadata
container is still retained; only the explicitly declared xy_a_v1 envelope is supported.

| # | Claim | Evidence | Verdict |
|---|---|---|---|
| 1 | Typed grid-x, scalar raw-32-bit load/store, group-0 load wait and stop constructors reproduce the reference's bytes. | 1588 independent pinned-reference cases, register-range boundaries and refusal tests in `agx2_complete.rs`. Memory format i32 transfers bits, not an integer-to-float conversion. | REFERENCE-CHECKED |
| 2 | The assembled control reproduces every compiler instruction, including device I/O and completion, on both tested parts. | `complete/control/axpy.agx` byte-equal to the complete entry of both retained compiler captures. | OBSERVED |
| 3 | In this envelope, x/y pointers occupy u0/u1 and u2/u3, scalar a is u6, index is r1, and raw data occupies r0/r2. | Compiler control, owned Metal signature, independent typed construction and complete execution captures. Different compiler layouts are refused instead of guessed. | HARDWARE-VERIFIED |
| 4 | The profile mechanically refuses arithmetic before the explicit wait, duplicate loads, protected-register clobbering/reads, invalid uniform access, dead aliases, unsafe stores and instructions after stop. | `Kernel` state machine and mutation/refusal tests. Reads precede writes; half-register discard conservatively kills both halves of its containing word because narrower granularity is unestablished. | OBSERVED |
| 5 | The launch checker refuses zero or more than 65536 elements, multiplication overflow, nonexact logical buffer lengths and grid/count mismatch. | Unit and CLI tests; the capture invokes it before each launch. The Swift launcher independently derives N from equal float32 payloads and always dispatches N x 1 x 1. | OBSERVED |
| 6 | Complete-entry replacement preserves the compiler metadata and refuses another layout, preimage or code size. | Exactly 46 body bytes, zero 64-byte section prefix; complete original/patched archive comparisons prove all other bytes unchanged. No automatic padding or relocation. | OBSERVED |
| 7 | Both complete source kernels execute correctly with their own typed device I/O. | M1/M2 Pro: 19 boundary counts from 1 to 65536, four scalar values, signed-zero/threshold/varied dyadic inputs. The clip source reverses the compiler's load order. 579608 non-control output words agree bit for bit with independent exact-domain calculations. | HARDWARE-VERIFIED |
| 8 | Input allocations remain unchanged and output head/tail guards remain intact for every accepted captured launch. | Full post-execution allocations retained; 256-byte guards before and after each logical buffer, bindings offset into them. 96 positive evaluations including controls, 587998 outputs total. | HARDWARE-VERIFIED |
| 9 | The gate detects an actual invalid write rather than merely printing successful completion. | Both GPUs: supported assembler rejects store-to-x; research-only raw variant deliberately writes three allocated x elements. GPU execution completes, x becomes -1.5, y stays unchanged, snapshots are saved and the live checker exits 1. No out-of-bounds write attempted. | HARDWARE-VERIFIED |
| 10 | The offline guard regression catches corruption and missing evidence. | Changed prefix/suffix bytes and allocation size fail the check; case sets and counts are exact, and captured bytes are checked independently of the probe's status flags. | OBSERVED |
| 11 | Host buffer handling is clean on the exercised guarded path. | A 65-element live run under host ASan matches the normal complete x/y snapshots without sanitizer findings. This is not a GPU sanitizer result. | OBSERVED |
| 12 | These checks prove arbitrary ISA semantics, all scoreboard configurations, all cache/discard behavior, exceptional arithmetic or metadata compatibility. | No. The profile is deliberately narrow; other addressing modes, groups, order bits, NaN/infinity/subnormal behavior and unverified envelopes are not adopted. Canonical saturated-zero results are checked only at whole-kernel level, not attributed to an isolated opcode. | UNKNOWN |
| 13 | The tools now emit independent metadata, variable-size kernels, AGX3 or edited ANE executables, or accelerate production inference. | Not implemented or measured. Rust replay tests on M3 are not AGX3 execution evidence. | UNKNOWN |

Reproduction, exact ABI, accepted grammar and controlled-negative warning:
`Native/kernels/agx2/complete/README.md`. Sources, full snapshots, code, archives and checksums:
`Native/crates/agx/tests/hardware/complete`. `cargo test` replays retained evidence; it submits no GPU work.
No performance, memory-footprint or energy claim follows from these correctness captures.

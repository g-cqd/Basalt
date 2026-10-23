---
status: draft
verified-on: M1 macOS 27.2 (26B5101f), M2 Pro macOS 27.2 (26B5112a); captured g13g/g14s envelopes
---

# 0011 Resized pinned envelopes

The `xy_a_v2` profile removes the fixed 46-byte requirement while retaining the same narrow resource
and launch contract. `Native/crates/agx/src/envelope.rs` emits resized archives from two immutable
captures. It is not a general metadata schema or a parser for arbitrary input archives.

| # | Claim | Evidence | Verdict |
|---|---|---|---|
| 1 | Sized bodies retain the existing ABI, liveness, wait, store and exact-launch checks, with a 512-byte/64-instruction cap. | Shared `Kernel` validation; sized refusal/cap tests. The legacy v1 path remains fixed-size and cannot silently grow through its old splice method. | OBSERVED |
| 2 | Re-emitting the original control preserves every template byte. | Both captured targets, zero-delta byte-for-byte tests, including the portable library slice. | OBSERVED |
| 3 | The writer updates standard section/segment/container ranges, moved section/symbol/string-table offsets and text size consistently with the aligned allocation delta. | Independent reader/field-relationship tests over 40/106/496-byte bodies; unchanged section payloads and symbol identities checked, plus successful hardware loads. | OBSERVED |
| 4 | Two embedded AIR object-span fields follow the moved object's used length in these exact captures. | The listed fields are patched together; tests relate both to parsed object/reflection ranges. One lies inside otherwise opaque hash-record data. Individual necessity and a general record schema are not established. | OBSERVED |
| 5 | Unknown metadata can safely be interpreted or rewritten by this tool. | No. Only two shipped captures are selectable, all changed scalars require their captured preimage, and arbitrary/mutated input images fail identification. Opaque resource/hash bytes are otherwise retained. | UNKNOWN |
| 6 | Real executable bodies can be shorter and substantially larger without changing this resource ABI. | Both GPUs: body sizes 40, 46, 52, 64, 70, 106, 226 and 496; text crosses the 512-byte boundary in the longest case. Guarded data and exact outputs match. | HARDWARE-VERIFIED |
| 7 | Accepted captured launches preserve inputs and output guards and agree with the independent numerical oracle. | 136 fresh-process evaluations, 869864 output words, 19 boundary counts for the main variants plus selected scalar/alignment cases. Complete post-execution allocations retained. The largest recurrence is captured at a=1, where its steps are exact on the dyadic input grid. | HARDWARE-VERIFIED |
| 8 | A retained precompiled library can supply function identity while the emitted archive supplies the new executable body. | `Envelope::library`, `makeLibrary(URL:)`, archive-miss refusal and changed numerical results on both parts. The library still contains original compiler IR; it is not an authored interface metadata schema. | HARDWARE-VERIFIED |
| 9 | The new caller route invokes no MSL source-compile or add-pipeline/serialize archive-generation API. | Capture script and probe call sites: library/archive files are emitted by Rust, then loaded. Archive loading still calls makeBinaryArchive with a file URL. Framework internals were not traced. | OBSERVED |
| 10 | The relocation writer's preimage/range/width checks detect inconsistent data rather than blindly writing. | Each changed scalar is corrupted in a test copy and rejected without mutation; truncated ranges, huge offsets and 32-bit overflow also refuse. Every single-byte mutation/truncation of both shipped input captures fails identification. | OBSERVED |
| 11 | Opaque compiler statistics and hashes describe the new instruction mix or prove integrity. | Hash bytes and statistics are retained, not recomputed. No semantic adoption or integrity guarantee follows from them; statistics can be stale. Current-route acceptance does not establish all loader policies. | UNKNOWN |
| 12 | This supports another part/build, arbitrary metadata/resources, AGX3, ANE executable loading or production inference acceleration. | Not established or implemented. Explicit target selection and fresh correctness probes are required; no performance or energy result is claimed. | UNKNOWN |

Sources, usage and exact scope: `Native/kernels/agx2/sized/README.md`. Complete captures:
`Native/crates/agx/tests/hardware/sized`. The earlier fixed-size profile and evidence remain intact.

---
status: draft
verified-on: Apple M2 Pro (Mac14,9), macOS 27.2 (26B5112a); local probes only
---

# 0008 Execution routes and entitlement boundaries

Two investigated interfaces are `_ANEClient` / `_ANEInMemoryModel` in AppleNeuralEngine.framework
and the IOKit-facing ANEServices.framework. **Only the compiler-backed MIL route has evaluated
successfully. Raw authored or edited HWX execution remains unestablished.**

| # | Claim | Evidence | Verdict |
|---|---|---|---|
| 1 | The tested ad-hoc executable claiming `com.apple.aned.private.allow` does not launch. | The signing experiment exited with SIGKILL, status 137. AMFI attribution is inferred; this alone proves neither the exact enforcing check nor that a boot-setting change would enable execution. SIP was already disabled; no boot setting was changed. | OBSERVED |
| 2 | The tested precompiled load through `_ANEModel` / `_ANEClient` is refused. | `loadModel:options:qos:error:` with `kANEFModelPreCompiledValue` returned code 57, underlying 23, stage 4, with “operation not permitted (check entitlements)”. This message does not identify the complete entitlement policy. | OBSERVED |
| 3 | Device-open mode 1 succeeds for the tested unprivileged process; modes 0, 2 and 3 fail. | `ANEServicesDeviceOpen` returned 0 with a device pointer for mode 1; the other three returned 0x18. No conclusion about every possible mode or signing identity. | OBSERVED |
| 4 | `ANEServicesProgramCreate` can return a userspace object for raw HWX bytes. | Local probes with compiler-produced and edited containers returned 0 and a non-null object. Successful object creation is not preparation, kernel registration, or execution. | OBSERVED |
| 5 | The mode-1 object's prepare operation is refused with 0x14. | With the recovered three-argument signature, `ANEServicesProgramPrepare(prog, opts, 1)` returned 0x14. Disassembly checks the nested device usage type against 1 and has the diagnostic “Cannot call this API with deviceUsageType=%d”. | OBSERVED |
| 6 | The manually assembled direct-evaluation object did not produce output. | `_ANEProgramForEvaluation processRequest:...` reported status 4 / statusType 9 (“Request cancelled”); the output sentinel was unchanged. Wrong handle semantics, incomplete preparation and surface mapping remain possible causes, not resolved diagnoses. | OBSERVED |
| 7 | Ordinary compiler-backed `_ANEInMemoryModel` compilation and loading work without added entitlements in the test process. | Valid ReLU MIL compiled and loaded; the model reported program handle 0x2bf63d and queue depth 127. Existing CBasaltANE and KernelRace probes evaluate compiler-produced programs against the host oracle. | HARDWARE-VERIFIED |
| 8 | The in-memory route executes our bank-packed HWX weights or generated task text without compilation. | No successful test injects either payload into that route. KernelRace supplies logical MIL weights, which Apple's compiler packs. Offline bit-exact bank encoding and descriptor reproduction (0006/0007) are separate evidence. | UNKNOWN |
| 9 | Compiler metadata can expose the physical tensor strides. | `ANECCreateModelDictionary(bytes, length)` on the C256/S16 convolution reports Float16, RowStride/PlaneStride 64, BatchStride/DepthStride 16384 for both I/O tensors. This is a dictionary observation, not proof that manual surface mapping works. | OBSERVED |

## Reproduction material and limitations

The precompiled-load refusal has a repository probe in `Scripts/probes/ane-run-hwx.m`. The ordinary
compiler route is in `Sources/CBasaltANE/CBasaltANE.m` and `Benchmarks/KernelRace/ANE.mm`.
Exploratory scripts remain under `/tmp/anec/`: `test-prog-mode0.c`, `test-prog-prepare2.c`,
`test-nil-proc.m`, `test-anec-dict.m`, and `test-inmem-inspect2.m`. These contain reverse-engineered
ABI assumptions and are not production loaders. Runtime addresses are session-specific; do not reuse
them as API entry points. Disassembly snapshots are `aned.dis` and `client.dis` in that directory.

`_ANEStrings` reports build-specific caches beneath `/Library/Caches/com.apple.aned/26B5112a` and
`/Library/Caches/com.apple.aneuserd/26B5112a`. Directory listings showed owner-only access. `sudo`
required an interactive password, so no privileged cache inspection or modification was performed.

The working model is: the daemon performs privileged preparation and hands a usable evaluation
handle to the ordinary client. Its full protocol and authorization checks are not yet reproduced.
Do not infer that arbitrary HWX is executable from MIL compilation succeeding, or that a particular
entitlement or security-setting change is sufficient. No reboot, NVRAM edit, security-setting change,
or privileged daemon modification was performed in this investigation.

## Correction to the initial entry

The initial version overstated three conclusions: it identified AMFI as the proven cause of the
launch kill, assigned a definitive cause to direct-evaluation cancellation, and said custom bank
payloads/task text executed through the MIL route. Those conclusions were not demonstrated by the
probes. The table above supersedes them. Timing is deliberately omitted: these were functionality
probes, not calibrated latency or energy measurements.

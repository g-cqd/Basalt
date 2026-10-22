---
status: draft
verified-on: macOS 27.2 (26B5112a), Apple M2 Pro; macOS 27.2 (26B5101f), Apple M1; macOS 26.7.1 (25G241), Apple M3
---

# 0002 Capturing a compiled program

Standalone probes: `Scripts/probes/ane-compile.m` and `ane-run-hwx.m`. Container specification: [0003](0003-the-hwx-container.md).
Neither probe changes Basalt's execution path or system configuration.

## Compiler entry point

| # | Claim | Evidence | Verdict |
|---|---|---|---|
| 1 | `ANECompiler.framework` can compile our MIL text to an HWX file in the calling process, without the caller invoking aned or an XPC compile API. | `ane-compile.m`: `dlopen`, `dlsym("ANECCompile")`, a direct call. Status 0 and a 49,152-byte add program on all three machines. This is not a trace proving that no internal framework code uses IPC. | OBSERVED |
| 2 | The tested call has two dictionary arguments, returns an integer status, and accepts NULL as its third argument. | Probe function pointer `int (*)(CFDictionaryRef, CFDictionaryRef, void *)`; successful compilation. The third argument's actual type and purpose are not established. | OBSERVED |
| 3 | The first dictionary accepts `InputNetworks` (array of dictionaries with `NetworkSourceFileName` and `NetworkSourcePath`), `OutputFilePath` and `OutputFileName`. The second accepts `TargetArchitecture`. | Successful minimal probe; keys corroborated in the shipped compiler/service strings and the service's `ANECCompile` call site. | OBSERVED |
| 4 | Source and output directory values need a trailing slash: the compiler concatenates directory and filename. | `/tmp/anec` + `model.mil` returned 1 / InvalidMILProgram; changing only the source directory to `/tmp/anec/` returned 0. An output prefix without a slash wrote `out-h14gmodel.hwx`. The durable probe normalises both prefixes. | OBSERVED |
| 5 | For the supplied MIL, `h13g`, `h14g` and `h15g` produce subtype fields 4, 5 and 6. | All 27 local corpus captures; independently decoded headers in `structure.tsv`. | OBSERVED |
| 6 | A successful compile does not establish that the requested spelling appears in the compiled target flags. | Requests `h14s` and `H14S` succeeded but the identification text contains `-t h14g`. A request `definitely-not-a-target` returned 22 and no HWX. Whether the former spellings are aliases or family selections is not established. | OBSERVED |
| 7 | The ordinary runtime reports this M2 Pro as `h14s`, the M1 as `h13g`, and the M3 as `h15g`. | `_ANEDeviceInfo.aneSubTypeAndVariant`, printed by `ane-run-hwx` on each machine. This improves the earlier cache-name inference, not a mapping of all ANE variants. | OBSERVED |
| 8 | Captured compiler versions are 10.205.4 locally, 10.203.3 on M1 and 9.510.0 on M3. | Identification text inside their HWX files; two remote files retained in `Native/crates/ane/tests/remote`. | OBSERVED |
| 9 | Whole-file identity depends on compilation paths, not just the MIL and target. | Identification text embeds `-i` and `-o` paths. Two fresh 27-file compilations have byte-identical `__TEXT,__text` payloads, while metadata sizes/offsets can change. | OBSERVED |

## Explicit precompiled loading

| # | Claim | Evidence | Verdict |
|---|---|---|---|
| 10 | A bare `_ANEModel.modelAtURL:key:` is not enough to select precompiled loading for an HWX URL. | Initial ordinary load tried to open `add.hwx/model.espresso.net` and failed in the Espresso translator. | OBSERVED |
| 11 | The tested explicit route is `_ANEClient.loadModel:options:qos:error:` with exported `kANEFModelTypeKey: kANEFModelPreCompiledValue`. | The daemon reads these options at 0x10001d568–0x10001d5cc in `aned` SHA-256 `9b9c25b2f6a97066b62f02564488f23a4a81b52d7ca0764ab594b7e437679190`; `ane-run-hwx.m` resolves both strings with dlsym and reaches program loading. | OBSERVED |
| 12 | That route fails even on an untouched, locally compiled add program on all three tested machines. | M2 Pro and M1: domain `com.apple.appleneuralengine`, code 57, underlying 23 (0x17), load stage 4, message “operation not permitted (check entitlements)”. M3: code 6, “Program load failure (0x170004)”. No evaluation was submitted after a failed load. | OBSERVED |
| 13 | An entitlement or signature policy is responsible for that refusal. | Error wording suggests an access-policy refusal, but the precise check and any entitlement name have not been established. | INFERRED |
| 14 | Edited ANE code is rejected by every loading route. | Not established: these failures concern an original program on one explicit route. Basalt's existing compile/load/evaluate JIT route works; edited-code acceptance there has not been tested. | UNKNOWN |

No security setting, entitlement, boot argument or daemon was altered. This records the API result, not a
reason to abandon container and instruction research.

## Reproduction

From the package root, with a new output path:

```sh
clang -O2 -Wall -Wextra -Werror -fobjc-arc -framework Foundation \
  Scripts/probes/ane-compile.m -o /tmp/ane-compile
/tmp/ane-compile Native/crates/ane/tests/programs/add.mil /tmp/ane-add.hwx h14g
cd Native
cargo run --release --bin anedump -- /tmp/ane-add.hwx
tools/regenerate-ane-corpus.sh /tmp/ane-corpus-new
```

Use the appropriate requested target when reproducing on another part. Compiler success and an inspected
container are not hardware execution. See the fixture README for capture provenance and integrity checks.

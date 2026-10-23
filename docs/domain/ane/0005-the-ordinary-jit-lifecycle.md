---
status: draft
verified-on: macOS 27.2 (26B5112a), Apple M2 Pro; static REA evidence from that build
---

# 0005 The ordinary JIT lifecycle

Probe: `Scripts/probes/ane-jit-lifecycle.m`. It compiles and loads an add program with a unique output
name, prints its object-returning properties/options, unloads, and removes only its own source directory.
The existing scalar hardware probe (0004) separately verifies actual evaluation.

| # | Claim | Evidence | Verdict |
|---|---|---|---|
| 1 | Before compilation, the in-memory model reports a content-addressed `localModelPath` under the process temporary directory, but a nil `modelURL` and underlying `model`. | Lifecycle probe, before the compile call. | OBSERVED |
| 2 | Its compiler options include model type MIL, an in-memory identifier, file names/hashes and a false in-memory-cache flag. | `compilerOptionsWithOptions:isCompiledModelCached:` called with an empty options dictionary and NO; the probe records the result. | OBSERVED |
| 3 | Compilation materialises more source-bundle files, but no HWX is present in this probe's source directory. | Recursive listing of that unique directory: `model.mil`, `weights/weight.bin`, `data`, `net.plist` and the weights directory. Compile succeeds. This is not a search of the daemon's private cache. | OBSERVED |
| 4 | Loading the compiled in-memory model succeeds, unlike the explicit precompiled-file route in 0002. The returned underlying model has a program handle and state 3 (state 2 after compile). | Lifecycle probe: compile, load and unload all return YES; model descriptions expose the states/handle. The state numbers' complete transition semantics are not established. | OBSERVED |
| 5 | The underlying model URL after load is not necessarily the earlier absolute source-bundle URL. | In this probe it becomes a file URL formed from the hash identifier relative to the process working directory. That does not establish a real file at that URL or the executable's storage location. | OBSERVED |
| 6 | Runtime path helpers name `/Library/Caches/com.apple.aneuserd/tmp`, its `clones` directory and its build-specific directory; the userd/aned cache roots are not readable by this process. | `_ANEStrings` getters; normal user directory reads return EACCES. Root modes are 0700, owned by _neuralengine and root, respectively. No permission changes or privileged reads attempted. | OBSERVED |
| 7 | The model's compiled bytes can be obtained from an ordinary object property, source-bundle file, or supported capture option. | No such route established. A program handle is not a byte buffer. No edited-code load through JIT has been attempted. | UNKNOWN |
| 8 | The service contains an option translator for capture-folder/bytecode controls and extra debug compiler options. | REA `ev_4d16b638e8766ded1f7d3ad9b5c895d19aad327f2348d459e69ceec762672522`, `+[_ANECompiler applyDebugOptions:toCompilerOptions:]`. Static code, not observed invocation. | OBSERVED |
| 9 | Direct ANECCompile capture-folder flags expose another compiler representation on this build. | Supplying CaptureFolder alone, then also CaptureBytecode, left the selected capture directory empty while HWX compilation succeeded. Whether the options were ignored, applied at another layer or unsupported for this route remains unestablished. | UNKNOWN |

REA also decompiled `_ANEInMemoryModel.loadWithQoS:options:error:`:
`ev_32ded920f8a6a9008e63f2f1b8e1c447098c1b41fb447fb5e786b5d65041950f`.
External selector stubs remain unresolved in that extracted-image decompilation, so it is not used to name
unresolved callees or infer a new loading route. Complete CLI Evidence records, hashes and limitations are
retained under `Native/evidence/ane`. Fresh CLI sessions worked despite the earlier MCP cleanup failure.

The working JIT route remains useful for numerical and capability probes without a writable executable
buffer. Its success does not prove that arbitrary precompiled or edited code is accepted.

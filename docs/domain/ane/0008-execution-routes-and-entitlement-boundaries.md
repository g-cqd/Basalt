---
status: draft
verified-on: Apple M2 Pro (Mac14,9), macOS 27.2 (26B5112a)
---

# 0008 Execution routes and entitlement boundaries

The Apple Neural Engine can be reached from user space through two interfaces: the private daemon
service (`/usr/libexec/aned` via `_ANEClient` and `_ANEInMemoryModel`) and the direct user-client
library (`ANEServices.framework` over IOKit's `H1xANELoadBalancer`). This document records the
discovered entitlement checks, failure modes, and verified execution boundaries across both routes.

| # | Claim | Evidence | Verdict |
|---|---|---|---|
| 1 | Ad-hoc or self-signed binaries claiming `com.apple.aned.private.allow` are killed by AMFI with SIGKILL on launch. | Codesigning an executable with this entitlement causes AMFI kernel kill (exit status 137). Disabling SIP alone does not bypass AMFI signature validation without explicit boot-args. | HARDWARE-VERIFIED |
| 2 | Direct precompiled HWX loading (`kANEFModelPreCompiledValue`) through `_ANEModel` / `_ANEClient` is refused without `com.apple.aned.private.allow`. | Calling `loadModel:options:qos:error:` with precompiled option returns error code 57, underlying 23 (`operation not permitted (check entitlements)`), stage 4. | OBSERVED |
| 3 | Unprivileged user processes can open `ANEServicesDeviceOpen` only in client mode (`mode = 1`). | Probed `cfg.mode` 0, 1, 2, 3: mode 1 returns 0x0 (`dev` created); modes 0, 2, 3 return 0x18 (`not permitted`). User-client type 0 requires `com.apple.ane.iokit-user-access`. | HARDWARE-VERIFIED |
| 4 | In client mode (`mode = 1`), `ANEServicesProgramPrepare` is explicitly refused with code 0x14. | Disassembly of `ANEServicesProgramPrepare` verifies check `ldr w8, [device + 0x20]; cmp w8, #1; b.ne ...; mov w22, #0x14`. Console logs `Cannot call this API with deviceUsageType=1`. | OBSERVED |
| 5 | Unmapped or un-prepared program execution via `ANEServicesProgramProcessRequestDirect` fails with hardware cancellation `status = 0x4` (`statusType = 0x9`). | Invoking `processRequest:...` on userspace program handle returns status 0x4 (request cancelled by driver because handle is not in the kernel's active table). | OBSERVED |
| 6 | In-memory compilation and execution via `_ANEInMemoryModel` requires no private entitlements. | `_ANEInMemoryModel` compiles MIL + weight dictionaries via `_ANECompilerService` and loads directly via `_ANEModel`, obtaining kernel program handle (e.g. 0x2bf63d) and evaluating in ~100 µs. | HARDWARE-VERIFIED |
| 7 | Custom authored 16-bank weights (`h14g-dense256`) and MIL operations execute bit-exactly through `_ANEInMemoryModel`. | Benchmarked dense 256-channel convolutions and matrix multiplications in `KernelRace` and `CBasaltANE`, producing exact parity with CPU BLAS and Metal oracles. | HARDWARE-VERIFIED |

## Architectural Structure

```
+-------------------------------------------------------------------+
|                        User Space App                             |
+-------------------------------------------------------------------+
     |                                                      |
     | (Path A: _ANEInMemoryModel)                          | (Path B: ANEServices)
     v                                                      v
+-----------------------------+               +-----------------------------+
|    AppleNeuralEngine        |               |      ANEServices.framework  |
|  _ANEInMemoryModel          |               |  ANEServicesDeviceOpen(1)   |
|  (compiles MIL & weights)   |               |  ANEServicesProgramCreate   |
+-----------------------------+               +-----------------------------+
     |                                                      |
     v XPC (unrestricted)                                   | (mode 1: client only)
+-----------------------------+                             |
|       /usr/libexec/aned     |                             |
|  Has com.apple.ane.iokit-   |                             |
|  user-access entitlement    |                             |
|  Opens mode 0 (privileged)  |                             |
|  Allocates programHandle    |                             |
+-----------------------------+                             |
     |                                                      |
     +--------------------------+---------------------------+
                                |
                                v
               +----------------------------------+
               |        H1xANELoadBalancer        |
               |       (Apple Silicon ANE)        |
               +----------------------------------+
```

## Implications for Authored Kernels

1. **Precompiled HWX direct execution**: Requires Apple system signing with `com.apple.aned.private.allow` or kernel AMFI bypass (`amfi_get_out_of_my_way=1`). In user mode without modifying boot NVRAM, `aned` refuses precompiled HWX bundles.
2. **Authoring path**: Arbitrary hand-crafted kernels and weight bank encodings (such as the 16-bank transposed format recovered in `0006-dense-operand-bank-encoding.md` and the sequence tiling rules recovered in `0007-dense-task-text.md`) are directly accepted and executed through `_ANEInMemoryModel` and `CBasaltANE` without privilege escalation.

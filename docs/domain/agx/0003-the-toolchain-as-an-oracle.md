---
status: draft
verified-on: macOS 27.2 (26B5112a), Metal toolchain 32023 (v27.1.266.1); macOS 27.2 (26B5101f), Apple M1 (applegpu_g13g)
---

# 0003 The toolchain as an oracle

What Apple's own tools will and will not tell a reader of GPU machine code. The Metal toolchain is a cryptex
mounted at `/var/run/com.apple.security.cryptexd/mnt/com.apple.MobileAsset.MetalToolchain-*/Metal.xctoolchain`.

| # | Claim | Evidence | Verdict |
|---|---|---|---|
| 1 | `metal-tt -arch applegpu_<x> -platform_version macos 27.0 27.0 -o OUT SCRIPT.mtlp-json LIB.metallib` translates offline for any listed architecture, with no GPU of that kind present. | 118 pipelines for g13g, g14s, g15g, g17g, under a second each. | OBSERVED |
| 2 | Function constants are specialised under `libraries.specialized_functions`; each defines a library label referenced as `alias:<label>#<function>`. The developer article that shows `specialized_functions` at the top level is wrong for this toolchain. | `unknown field: specialized_functions` at the top level and under `functions`; accepted under `libraries`. `man 5 metal-pipelines-script` agrees. | OBSERVED |
| 3 | `applegpu-nt -S` (emit assembly) is not implemented in the shipped plugin. | `Plugin interface not implemented: AIRNTEmitAssembly`. | OBSERVED |
| 4 | `metal-objdump` registers LLVM targets `agx1`, `agx2`, `agx3` with no instruction printer (agx2, agx3) or no disassembler (agx1). | `no instruction printer for target agx2---macho`. | OBSERVED |
| 5 | The plugin's LLVM keeps no opcode name table: Apple's internal mnemonics cannot be recovered from this build. | No `INLINEASM_BR` / `G_ADD` run among the 401,278 strings of `libapplegpu-nt.dylib`. | OBSERVED |
| 6 | The translator plugin is chosen by platform version: without `-platform_version macos 27.0 27.0` a plugin limited to AIR 2.5 refuses AIR 2.9 input. | `module AIR version (2.9) is bigger than the one of the target (2.5)`. | OBSERVED |
| 7 | `-mllvm` reaches only the front end's LLVM (56 AIR pass dumps, no machine passes); `-mtranslator` validates against a list and rejects `-print-after-all`. | `-mllvm -print-after-all` output; `Unsupported translator option`. | OBSERVED |
| 8 | The backend reads `AGC_*` environment variables; `AGC_ENABLE_STATUS_FILE=1` with `AGC_STATUS_LOG_DIRECTORY` crashes the offline translator, and `AGC_DEBUG_LLVM_IR`, `AGC_DUMP_MACHO`, `AGC_ENABLE_STATUS_FILE_STDERR` have no visible effect. | Segmentation fault (exit 139); empty output for the others. | OBSERVED |
| 9 | The offline translation equals what the driver compiles at run time. | All 118 Basalt kernels compiled by the driver into one archive each, on the M2 Pro (26B5112a) and on an M1 (26B5101f): every `__text` identical to `metal-tt`'s. | OBSERVED |

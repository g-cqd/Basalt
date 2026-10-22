---
status: draft
verified-on: macOS 27.2 (26B5112a), Metal toolchain 32023 (v27.1.266.1), applegpu_g14s
---

# 0004 Kernel layout

What a compute pipeline's nested object contains. Probe: Basalt's 118 kernels for g14s, read by `agxdump`.

| # | Claim | Evidence | Verdict |
|---|---|---|---|
| 1 | The object holds `__TEXT,__text` (machine code) and metadata sections `__GPU_METADATA`, `__GPU_REMARKS_MD`, `__GPU_LD_MD`, `__GPU_ARCH_LD_MD`, `__GPU_STATS_MD`, each named `__compute` within its segment. | Every corpus object. | OBSERVED |
| 2 | A kernel with a constant program has symbols `_agc.main.constant_program` at `0x0`, `ltmp0` at `0x40` and `_agc.main` at `0x80`. | `gemv_q4_0.text.symbols` and 116 others. | OBSERVED |
| 3 | A kernel without one has `ltmp0` at `0x0` and `_agc.main` at `0x40`, the first 64 bytes zero. | `axpy`, `argmax_f32` (padding `0+64`). | OBSERVED |
| 4 | The constant program ends in `stop` and is filled to `0x40` with the two-byte `trap` (`0x0008`); `0x40`–`0x80` is zero. | `gemv_q4_0`: `stop` at `0x1e`, `trap` ×16, then 64 zero bytes. | OBSERVED |
| 5 | The constant program reads dispatch-wide values from device memory and writes them to uniform registers. | `gemv_q4_0`: `device_load … u6_u7`, `icmpsel`, `uniform_store`. | OBSERVED |
| 6 | It runs once per dispatch and not once per thread, so work moved into it is paid once. | Purpose inferred from what it computes; never timed. | INFERRED |
| 7 | `__GPU_STATS_MD` carries compiler statistics. | Present (96 bytes for `axpy`, empty for `gemv_q4_0`); not decoded. | UNKNOWN |

/// Measurements captured on this package's reference machine (see provenance strings below); replace this file to change what the dispatcher believes.
extension CalibrationProfile {
    public static let appleM1 = CalibrationProfile(
        machine: "MacBookPro17,1 / Apple M1 (4P+4E, 8-core GPU, 16-core ANE h13g), 16 GiB",
        osBuild: "26A5388g",
        capturedAt: "2026-08-23",
        backends: [
            "cpu.neon.reference": PerformanceProfile(
                throughputGFLOPS: [.float32: 1.7, .float16: 1.7],
                achievedBandwidthGBs: 3.4,
                submissionOverheadSeconds: 0,
                provenance: "Benchmarks/KernelBenchmarks, p50 of 437 samples, "
                    + "GEMV f32 3072x3072 = 11.0 ms; release build, this machine",
            ),

            // fp16-accumulate reaches ~3046 GFLOP/s but is numerically unusable (2049 + 1.0 returns 2048.0); this records the fp32-accumulate figure.
            "cpu.amx": PerformanceProfile(
                throughputGFLOPS: [.float16: 1163.0, .float32: 1163.0],
                achievedBandwidthGBs: 61.6,
                submissionOverheadSeconds: 0,
                provenance: "inline asm, P-cluster, QOS_CLASS_USER_INTERACTIVE, fp32-accumulate "
                    + "matfp mode 3, 42/42 self-checks against a double-precision reference",
            ),

            // The best fp16 GEMM reachable without private API on the CPU.
            "cpu.bnns": PerformanceProfile(
                throughputGFLOPS: [.float16: 1283.0, .float32: 1000.0],
                achievedBandwidthGBs: 61.6,
                submissionOverheadSeconds: 0,
                provenance: "bnns.c BNNSMatMul, single-threaded, median of 5",
            ),

            "gpu.metal.registerTiled": PerformanceProfile(
                throughputGFLOPS: [.float32: 259.0],
                achievedBandwidthGBs: 56.6,
                submissionOverheadSeconds: 0.000_08,
                provenance: "gpu.m gemm_f32_reg, command-buffer GPU timer, median of 7",
            ),

            // achievedBandwidthGBs is dense fp16's ceiling (51.4 GB/s); quantised kernels reach only 21-36 GB/s because they're decode-work bound, not bandwidth bound — not a lower ceiling.
            "gpu.metal.simdgroup": PerformanceProfile(
                throughputGFLOPS: [.float16: 1244.0, .float32: 900.0],
                achievedBandwidthGBs: 51.4,
                submissionOverheadSeconds: 0.000_15,
                provenance: "BasaltMetal through Benchmarks/MetalBenchmarks, wall clock around "
                    + "verified output, median of 7 windows of 20; this machine, load average "
                    + "3.5-5.5 (never idle: a second toolchain built throughout, so every time "
                    + "here is an upper bound). GEMM from gpu.m gemm_f16_simd, unchanged. "
                    + "Dense f16 decode GEMV, GB/s of weight bytes: 34 at 4096x4096, 37 at "
                    + "8192x4096, 39 at 11008x4096, 39 at 16384x8192; the kernel alone, with "
                    + "the per-call plumbing excluded, is a 51.4 GB/s stream plus a fixed "
                    + "floor, which corroborates the probe's 55-59 GPU-timer figure. "
                    + "Quantised decode GEMV at 8192x4096: q8_0 35.5, q5_1 29.8, q5_0 27.9, "
                    + "q4_1 27.7, q5_K 24.3, q6_K 24.2, q4_0 23.2, q4_K 21.3 GB/s of packed "
                    + "bytes, i.e. 22-34 ps per weight whatever the packing — a decode-work "
                    + "limit, not a memory one. **The oracle's inversion is gone**: at "
                    + "3072x3072 decode, q4_K takes 614 µs against 1063 for fp32 on the same "
                    + "backend, where the oracle takes 15 ms against 11. Zero-copy itself "
                    + "costs nothing measurable once cached: weights wrapped from mapped pages "
                    + "measured 36.3/40.1/42.1/48.8 GB/s against 36.9/40.0/43.1/48.3 for "
                    + "buffers Metal allocated itself",
            ),

            "gpu.mps": PerformanceProfile(
                throughputGFLOPS: [.float16: 1918.0, .float32: 1200.0],
                achievedBandwidthGBs: 56.6,
                submissionOverheadSeconds: 0.000_15,
                provenance: "mps.m MPSMatrixMultiplication, GPU timer, median of 7",
            ),

            "gpu.mpsgraph": PerformanceProfile(
                throughputGFLOPS: [.float16: 2287.0, .float32: 1400.0],
                achievedBandwidthGBs: 56.6,
                submissionOverheadSeconds: 0.000_15,
                provenance: "MPSGraph forced GPU-only, output-verified against a "
                    + "double-precision reference; ~215 GFLOP/J",
            ),

            "ane.mpsgraph": PerformanceProfile(
                throughputGFLOPS: [.float16: 5115.0],
                achievedBandwidthGBs: 27.5,
                submissionOverheadSeconds: 0.000_115,
                provenance: "MPSGraph fp16 default routing, output-verified; dispatch floor "
                    + "measured at 0.112 ms (C=1024) and 0.116 ms (C=4096)",
            ),

            // Submission cost (89-116 µs/dispatch, shape-independent) is why this backend must be dispatched whole blocks at a time, not op-by-op.
            "ane.compiled": PerformanceProfile(
                throughputGFLOPS: [.float16: 9534.0],
                achievedBandwidthGBs: 48.3,
                submissionOverheadSeconds: 0.000_089,
                provenance: "hand-built compiled region, weights resident as constants, "
                    + "output-verified against a double-precision reference; "
                    + "energy from IOReport PMP per-block millijoule counters, unentitled. "
                    + "Whole fused feed-forward blocks through BasaltANE: 2048x5504 S=256 at "
                    + "5185 GFLOP/s and 791 GFLOP/J, S=1 at 1.400 ms and 48.3 GB/s of weight "
                    + "reads, 512x1376 S=64 at 1093 GFLOP/s and 309 GFLOP/J. The block rate is "
                    + "below the 9534 peak because a block's normalisation, gate and residual "
                    + "cost time and contribute no counted FLOPs; 9534 remains the arithmetic "
                    + "rate the roofline should price with",
            ),
        ])
}

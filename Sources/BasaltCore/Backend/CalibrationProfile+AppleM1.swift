/// The measurements taken on the machine this engine was written for.
///
/// Every number here was measured on **MacBookPro17,1, Apple M1 (4P+4E, 8-core
/// GPU, 16-core ANE), 16 GiB, macOS 27.0 build 26A5388g**, by the probe harness
/// in `/tmp/mlceiling` and the Core ML PoC in `/tmp/anepoc`. They are data, not
/// policy: replace the file and the dispatcher changes its mind.
///
/// Entries exist for backends this package does not yet contain — the matrix
/// coprocessor, the GPU's `simdgroup_matrix` path, MPSGraph's ANE routing.
/// That is intentional. The measurements are the durable part of this work and
/// the code is the perishable part, so the numbers are recorded where the next
/// backend author will find them rather than in a commit message.
extension CalibrationProfile {
    public static let appleM1 = CalibrationProfile(
        machine: "MacBookPro17,1 / Apple M1 (4P+4E, 8-core GPU, 16-core ANE h13g), 16 GiB",
        osBuild: "26A5388g",
        capturedAt: "2026-08-23",
        backends: [
            // The correctness oracle. Scalar Swift over dequantised weights: no
            // vector intrinsics, no blocking, chosen for legibility. Measured,
            // not guessed, and the numbers say plainly that it is not a
            // performance path: an fp32 decode GEMV at 3072x3072 takes 11.0 ms
            // against the 0.6 ms the memory roof allows, so it runs at 3.4 GB/s
            // where the machine sustains 54-59.
            //
            // The interesting part is what quantisation does to it. The same
            // GEMV in Q4_K moves 3.6x fewer weight bytes and takes *longer* —
            // 15 ms against 11 — because unpacking costs more than the bytes it
            // saves. This backend is on the compute roof, not the memory one,
            // which is exactly the inversion a real backend must not have and
            // exactly why an oracle is kept separate from a fast path.
            "cpu.neon.reference": PerformanceProfile(
                throughputGFLOPS: [.float32: 1.7, .float16: 1.7],
                achievedBandwidthGBs: 3.4,
                submissionOverheadSeconds: 0,
                provenance: "Benchmarks/KernelBenchmarks, p50 of 437 samples, "
                    + "GEMV f32 3072x3072 = 11.0 ms; release build, this machine",
            ),

            // The matrix coprocessor through inline assembly, P-cluster,
            // single-threaded, accumulating in fp32.
            //
            // 1163 GFLOP/s measured against a double-precision reference, and a
            // verified kernel reaches 1337 of a ~1410 ceiling — 95% of it. The
            // 3046 figure quoted earlier in this package's history is the
            // *fp16-accumulate* op and is numerically unusable: 2049 + 1.0
            // returns 2048.0. The array issues 1024 multiply-accumulates per
            // slot whatever the input precision, so asking for fp32
            // accumulation costs exactly 2x and there is no way to buy it back.
            //
            // No submission cost at all: the instructions issue from the
            // calling thread.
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

            // Hand-written register-tiled Metal: the floor of the GPU range,
            // and the reason a naive Metal port of a CPU kernel is a
            // pessimisation rather than an optimisation. No backend in this
            // package claims this entry; it is kept because it is the measured
            // evidence for why ``BasaltMetal`` uses the matrix instructions.
            "gpu.metal.registerTiled": PerformanceProfile(
                throughputGFLOPS: [.float32: 259.0],
                achievedBandwidthGBs: 56.6,
                submissionOverheadSeconds: 0.000_08,
                provenance: "gpu.m gemm_f32_reg, command-buffer GPU timer, median of 7",
            ),

            // ``BasaltMetal``. The GEMM rates are the probe's, from the same
            // 64x64 `simdgroup_matrix` geometry this backend ships; the
            // bandwidth and the submission cost are re-measured through the
            // backend itself, on wall clock around verified output.
            //
            // **Why 51.4 and not the 21-36 GB/s the quantised kernels reach.**
            // This field is a *bandwidth*, and a bandwidth may only be measured
            // where bandwidth is the limit. Dense fp16 decode is: a size sweep
            // from 32 to 256 MiB is a straight line at 51.4 GB/s of weight bytes
            // once the dispatch floor is subtracted, which independently
            // corroborates the probe's 55-59 GB/s GPU-timer figure. The
            // quantised kernels reach 21-36 GB/s at 8192x4096, and that is *not*
            // a bandwidth measurement — they sit at 22-34 picoseconds per weight
            // whatever the packing, which is a decode-work limit, and recording
            // it here would label a compute ceiling as a memory one.
            //
            // The honest consequence is a gap this three-number model cannot
            // express: one `throughputGFLOPS` per precision cannot say that
            // unpacking Q4_K costs more arithmetic per weight than reading fp16,
            // so a quantised decode step is priced optimistically. The roofline
            // still gets the *ordering* right, which is what the dispatcher
            // needs, and the size sweep is recorded below so the next author can
            // see the shortfall rather than rediscover it.
            //
            // What did *not* happen is the oracle's inversion. Fewer bytes still
            // means less time here: at 8192x4096 Q4_K takes 885 µs against 1676
            // for the same shape in dense fp16. The CPU oracle has that backwards
            // — 15 ms in Q4_K against 11 in fp32 — because it materialises a
            // weight row before multiplying it, and nothing here ever does.
            //
            // The submission figure is the soft one: 0.15 ms is the intercept of
            // a whole synchronous dispatch-and-wait round trip once the weight
            // wrap is cached, against the probe's 80 µs for the dispatch alone on
            // a quiet machine. The larger number is recorded because it is what a
            // caller actually pays, and because at 32 layers it is the term that
            // decides whether a per-operation GPU backend can carry decode at all
            // — the same argument the accelerator's 89-116 µs makes below.
            //
            // Wrapping the weights is cached rather than repeated, and that is
            // not a micro-optimisation. `bytesNoCopy` copies nothing but wires
            // the pages, which measured about 21 µs per MiB: on a 256 MiB tensor
            // that was 5.5 ms of wiring against 5.5 ms of arithmetic, so half the
            // time went to being handed weights that had not moved since the last
            // token. Wrapping once per model instead took the same GEMV from 11.0
            // to 6.7 ms.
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

            // MPSGraph pinned to the GPU with the private allowedComputeDevices
            // key. Faster than MPS proper, and still not the fast path.
            "gpu.mpsgraph": PerformanceProfile(
                throughputGFLOPS: [.float16: 2287.0, .float32: 1400.0],
                achievedBandwidthGBs: 56.6,
                submissionOverheadSeconds: 0.000_15,
                provenance: "MPSGraph forced GPU-only, output-verified against a "
                    + "double-precision reference; ~215 GFLOP/J",
            ),

            // MPSGraph left to its own devices in fp16 silently routes to the
            // accelerator: 5115 GFLOP/s at ~327 GFLOP/J, 2.2x the same graph
            // forced onto the GPU.
            "ane.mpsgraph": PerformanceProfile(
                throughputGFLOPS: [.float16: 5115.0],
                achievedBandwidthGBs: 27.5,
                submissionOverheadSeconds: 0.000_115,
                provenance: "MPSGraph fp16 default routing, output-verified; dispatch floor "
                    + "measured at 0.112 ms (C=1024) and 0.116 ms (C=4096)",
            ),

            // The same silicon reached through a hand-built compiled region
            // with its weights resident as constants: 9534 GFLOP/s and ~1003
            // GFLOP/J, 1.9x the general graph API and five times the GPU's
            // energy efficiency. The difference is residency — weights compiled
            // in rather than streamed as inputs.
            //
            // The submission cost is why this backend must be given whole
            // blocks. 89-116 µs per dispatch, *independent of shape*: a decode
            // step is latency-bound, and one dispatch per layer over 32 layers
            // is 3.7 ms of floor per token, capping the machine near 270 tokens
            // per second however fast the arithmetic is.
            // The bandwidth figure is the one that moved. It was 27.5 GB/s,
            // carried over from a probe that never streamed a realistic weight
            // set. A 2048x5504 feed-forward block one token wide reads its 67.6
            // MiB of resident constants every evaluation and takes 1.400 ms:
            // 48.3 GB/s of weight bytes, with the exact DRAM counters showing
            // 54.1 GB/s in total. That is the machine's memory roof, not a
            // fraction of it.
            //
            // The correction matters because it changes what the dispatcher
            // believes about decode. At 27.5 GB/s the roofline priced a decode
            // step at nearly twice its real cost, and would have preferred a
            // compute-bound backend for work that is not compute-bound. Nothing
            // about this unit is slow at decode — a decode step is simply a
            // stream of weights, and residency buys nothing once the weights
            // exceed what stays on-chip.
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

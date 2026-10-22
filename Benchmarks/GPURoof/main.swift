// GPU bandwidth-roof and dispatch-bubble probe.
//
// Measures the things a decode budget rests on:
//   * achievable read bandwidth for a *quantised-weight streaming* access
//     pattern, not a memcpy — the same lane geometry the GEMV uses;
//   * the marginal cost of a dispatch and of a barrier, by holding the bytes
//     fixed and varying how many launches move them;
//   * what a whole decode step's worth of GEMVs reaches over weight bytes that
//     are never in cache, against a bare read of the same bytes at the same
//     grid — which separates the decoder's arithmetic from the memory system.
//
// Modes: `roof`, `decode`, `wide`, `rule`, `norm`, `variants`, `shared`, `mlx`,
// `why`, `bubble`, `check`. No argument runs all of them.
//
// ### What `mlx` found, and why it does not generalise
//
// **The MLX four-bit GEMV was at 38.0 GB/s and is now at 62.6, which is the
// roof.** One simdgroup now takes four output rows instead of one, and the
// weight address is `unit * 4` instead of a group and a part — an integer
// division and a modulo per unit. 1.41x and 1.15x, and both change no bit.
//
// **And it is at the roof at every shape the region has, which took a third
// mode to establish.** The per-shape section of `mlx` used to encode one
// dispatch per submission with every arm at offset zero, and reported 22.6
// GB/s at 896x896 and 38.0 at the head — numbers that sent one whole pass
// looking for a factor of two in a kernel that did not have one. Both were
// artefacts of the measurement: a command buffer's floor is 13 us against a
// 7.8 us dispatch, and an interleaved race at one offset warms each arm for
// the next inside an 8 MB system level cache. `why` takes the dispatch apart
// against a bare read of its own bytes at its own grid and finds no gap; the
// whole projection phase, all 169 of them at the region's own grouping,
// reaches 63.0 GB/s with the barriers off and 56.0 with them on. See `why`.
//
// **The same change is a wash on every GGUF packing and a loss at MLX eight
// bits**, and the `shared` mode is where that was established rather than
// assumed. The quantity that decides it is what fraction of a kernel's loads
// the activation is: two of five for `decodeMLX4`, one of six for `decodeMLX8`,
// two of thirteen for `decodeQ4_K` — and `Q8_0` and MLX8 are at the DRAM roof
// already, where a cheaper instruction stream buys nothing at all.
//
// **`shared` also killed the hypothesis it was built for.** The GGUF sweep's
// `R > 1` arms call the decoder once per row and each call re-reads the
// activation, which looked like the reason they were a wash where MLX's `qmv`
// — which loads the activation once for its four rows — is not. It is not the
// reason: an arm with the loops nested the losing way measures 1.655x against
// the sharing form's 1.656x, because nothing in the loop stores through `y` and
// the compiler common-subexpressions the loads either way.
//
// ### What it found, on an M1 on AC, load ~3.3
//
// **The roof is 62.4 GB/s, not 56.6.** A grid-strided `uint` read of 512 MB
// reaches 60.8; the GEMV's own row-per-simdgroup geometry over a wide grid
// reaches 62.4 — 91% of the 68.25 GB/s the DRAM is rated for. Every "% of
// roof" computed against 56.6 is overstated by a tenth.
//
// **The GPU is not starved at small shapes, and this was the load-bearing
// assumption.** A bare read of a SmolLM2 decode step's 90 MB — 211 separate
// dispatches, most of them under half a megabyte, at the region's own grids —
// reaches **62.4 GB/s**, which is the whole roof. Two hundred and eleven
// launches moving 218 KB each cost nothing measurable: an empty dispatch on a
// concurrent encoder prices at **36 ns**. The launch is not the problem.
//
// **The barrier is, and it is the only part of the framing that survives.**
// The same 211 dispatches with a `memoryBarrier(scope:.buffers)` between every
// pair fall from 62.4 to 40.1 GB/s. That is **1.6–2.0 µs per barrier** with
// real traffic in flight — not the barrier instruction, which prices at 0.75 µs
// against an empty kernel, but the drain: every dispatch's ramp-down is exposed
// instead of overlapped with the next one's ramp-up. At a decode step's 302
// groups that is **0.5–0.6 ms of a 4.79 ms step**.
//
// **The quantised decoders are the other half, and they were not suspected.**
// Against a bare read of the same bytes at the same grid, cold:
//
//     Q8_0  1.02x    F16  1.18x    Q4_0  0.77x    Q5_0  0.79x
//     Q4_K  0.66x    Q6_K  0.61x
//
// Q8_0 and fp16 are memory-bound and have nothing left in them. Q4_0 and Q5_0
// pay a quarter of their time to unpack. **Q4_K and Q6_K pay two thirds.**
//
// **The explanation this comment used to give for that was wrong, and `wide`
// is the experiment that refuted it.** The claim was load issue: a K-quant lane
// re-derives the super-block's scale pair — six byte loads and two unaligned
// fp16 loads — for every four bytes of weight, eleven load instructions per
// four useful bytes against llama.cpp's twelve per sixteen. `decodeQ4_K_wide`
// tests exactly that by making the unit sixteen bytes, which amortises the
// whole scale derivation over four times the weights. It is **slower at every
// large shape measured**: 0.836x at 49152x1536, 0.823x at 24576x4864, 0.808x
// at 1536x8960, 0.990x at 8960x1536, 0.993x at 151936x1536. Amortising the
// metadata away buys nothing, so the metadata was not the cost — those loads
// hit the same cache line for all 32 lanes and are nearly free.
//
// What the same sweep does show, bit-exactly, is a much smaller and entirely
// different win: **rows per simdgroup**, and only for Q6_K. `gemv_q6_K_r4` is
// 1.089x at 49152x1536, 1.136x at 8960x1536, 1.147x at 24576x4864 and 1.233x
// at 151936x1536 — but 0.721x at 256x1536, so it needs a row-count threshold
// like MLX's. Q4_K's `_r2` is 1.01-1.04x, inside the noise.
//
// So the K-quant deficit is neither metadata loads nor row parallelism. At
// 8960x1536 the shipping Q4_K kernel moves 7.7 MB in 0.384 ms — 20.2 GB/s,
// **3.1x off the 62.4 GB/s roof for the same bytes** — while Q8_0 at the same
// grid reads 14.6 MB at 46.8. Per weight the two are within 20% of each other;
// what Q4_K fails to do is convert half the bytes into twice the speed. That
// is arithmetic in the unpack path, and closing it needs a different
// decomposition rather than a wider unit or a wider row.
//
// **Per-dispatch GPU timestamps are not available on this part.**
// `supportsCounterSampling(.atStageBoundary)` returns `true` and the device
// hands out a `timestamp` sample buffer, and then
// `sampleCounters(sampleBuffer:sampleIndex:barrier:)` trips a driver assertion:
// `AGXG13GFamilyComputeContext ... not supported on this device`. The `bubble`
// mode measures the same quantity by ablation instead, which perturbs nothing.

import Foundation
import Metal

/// One quantisation's block geometry, as `ggml` lays it out.
struct Packing: Sendable {
    let name: String
    let blockElements: Int
    let blockBytes: Int

    func rowStride(k: Int) -> Int { k / blockElements * blockBytes }
}

let q4_0 = Packing(name: "Q4_0", blockElements: 32, blockBytes: 18)
let q4_1 = Packing(name: "Q4_1", blockElements: 32, blockBytes: 20)
let q5_0 = Packing(name: "Q5_0", blockElements: 32, blockBytes: 22)
let q5_1 = Packing(name: "Q5_1", blockElements: 32, blockBytes: 24)
let q8_0 = Packing(name: "Q8_0", blockElements: 32, blockBytes: 34)
let q4_K = Packing(name: "Q4_K", blockElements: 256, blockBytes: 144)
let q5_K = Packing(name: "Q5_K", blockElements: 256, blockBytes: 176)
let q6_K = Packing(name: "Q6_K", blockElements: 256, blockBytes: 210)
let f16 = Packing(name: "F16", blockElements: 1, blockBytes: 2)

/// A GEMV pipeline: which shader, how it divides a block into units, and how
/// many output rows one simdgroup takes.
struct Kernel: Sendable {
    let function: String
    let packing: Packing
    let unitsPerBlock: Int
    /// Output rows one simdgroup produces. The shipping kernels are all 1.
    let rows: Int

    func units(k: Int) -> Int { k / packing.blockElements * unitsPerBlock }
    /// Eight simdgroups per threadgroup throughout.
    func threadgroups(rows count: Int) -> Int { (count + 8 * rows - 1) / (8 * rows) }
}

/// The kernels this engine ships, one per packing.
let shipping: [String: Kernel] = [
    "Q4_0": Kernel(function: "gemv_q4_0", packing: q4_0, unitsPerBlock: 4, rows: 1),
    "Q4_1": Kernel(function: "gemv_q4_1", packing: q4_1, unitsPerBlock: 4, rows: 1),
    "Q5_0": Kernel(function: "gemv_q5_0", packing: q5_0, unitsPerBlock: 4, rows: 1),
    "Q5_1": Kernel(function: "gemv_q5_1", packing: q5_1, unitsPerBlock: 4, rows: 1),
    "Q8_0": Kernel(function: "gemv_q8_0", packing: q8_0, unitsPerBlock: 8, rows: 1),
    "Q4_K": Kernel(function: "gemv_q4_K", packing: q4_K, unitsPerBlock: 32, rows: 1),
    "Q5_K": Kernel(function: "gemv_q5_K", packing: q5_K, unitsPerBlock: 32, rows: 1),
    "Q6_K": Kernel(function: "gemv_q6_K", packing: q6_K, unitsPerBlock: 64, rows: 1),
    "F16": Kernel(function: "gemv_f16", packing: f16, unitsPerBlock: 1, rows: 1)
]

struct RoofParams {
    var unitsPerRow: UInt32
    var rowCount: UInt32
    var rowStride: UInt32
    var pad: UInt32 = 0
}

/// Field for field what `Quantised.metal` declares, including the two the
/// normalising twins added. A struct that stopped one field short would still
/// compile and would hand every normalising kernel an epsilon of whatever
/// followed the buffer.
struct GEMVParams {
    var columns: UInt32
    var rowCount: UInt32
    var rowStride: UInt32
    var weightOffset: UInt32
    var unitsPerRow: UInt32
    var groupSize: UInt32
    var groupsPerRow: UInt32
    var hasResidual: UInt32
    var hasGain: UInt32 = 0
    var epsilon: Float = 1e-5
}

func report(_ s: String) {
    print(s)
    fflush(stdout)
}

func pad(_ s: String, _ n: Int) -> String {
    s.count >= n ? s : s + String(repeating: " ", count: n - s.count)
}

func fmt(_ v: Double, _ places: Int = 1) -> String { String(format: "%.\(places)f", v) }

func run() {
    let modes = Set(CommandLine.arguments.dropFirst())
    func wants(_ m: String) -> Bool { modes.isEmpty || modes.contains(m) }

    guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
        report("no Metal device")
        exit(1)
    }
    report("device: \(device.name)")
    report(
        "counter sampling: stage=\(device.supportsCounterSampling(.atStageBoundary)) "
            + "dispatch=\(device.supportsCounterSampling(.atDispatchBoundary))")

    // ------------------------------------------------------------- library
    // Derived from this file's own path rather than hardcoded, because this
    // executable exists to read `BasaltMetal`'s `.metal` sources off disk and a
    // literal absolute path is wrong the moment the tree is checked out
    // anywhere else — including in every agent worktree. `BASALT_ROOT` still
    // wins, so the probe can be pointed at another checkout on purpose.
    let repoRoot =
        ProcessInfo.processInfo.environment["BASALT_ROOT"]
        ?? URL(fileURLWithPath: #filePath)  // Benchmarks/GPURoof/main.swift
        .deletingLastPathComponent()  // Benchmarks/GPURoof
        .deletingLastPathComponent()  // Benchmarks
        .deletingLastPathComponent()  // the package root
        .path
    let metalDir = repoRoot + "/Sources/BasaltMetal"

    func slurp(_ path: String) -> String {
        guard let s = try? String(contentsOfFile: path, encoding: .utf8) else {
            report("missing \(path)")
            exit(1)
        }
        return s
    }

    // The include graph, flattened by hand, because `makeLibrary(source:)`
    // compiles a string with no include path and every quoted `#include` in it
    // is therefore a compile error. Order is the graph's own: the normalisation
    // is what the decoders' normalising sink calls, and the decoders are what
    // the GEMVs call.
    let normalisation = slurp(metalDir + "/Normalisation.h")
    let decoders = slurp(metalDir + "/QuantisedDecoders.h")
        .replacingOccurrences(of: "#include \"Normalisation.h\"", with: "")
    let quantised = slurp(metalDir + "/Quantised.metal")
        .replacingOccurrences(of: "#include \"QuantisedDecoders.h\"", with: "")
    // `Dense.metal` re-declares `GEMVParams` and `add_residual`; take only the
    // fp16 GEMV out of it.
    let dense = slurp(metalDir + "/Dense.metal")
    let f16Kernel: String
    if let start = dense.range(of: "kernel void gemv_f16("),
        let end = dense.range(of: "kernel void gemv_f32(")
    {
        f16Kernel = String(dense[start.lowerBound ..< end.lowerBound])
    } else {
        f16Kernel = ""
    }

    let roof = """
        #include <metal_stdlib>
        using namespace metal;

        struct RoofParams { uint unitsPerRow; uint rowCount; uint rowStride; uint pad; };

        // The GEMV's own geometry: 8 rows per threadgroup, one simdgroup per row,
        // lane l takes unit l and strides 32. Unit = 4 bytes.
        kernel void roof_rows_u4(device const uchar *w [[buffer(0)]],
                                 device float *y [[buffer(1)]],
                                 constant RoofParams &p [[buffer(2)]],
                                 uint group [[threadgroup_position_in_grid]],
                                 uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
            const uint row = group * 8 + sg;
            if (row >= p.rowCount) { return; }
            device const uchar *r = w + (ulong)row * p.rowStride;
            float4 acc = 0;
            for (uint u = lane; u < p.unitsPerRow; u += 32) {
                acc += float4(uchar4(*(device const packed_uchar4 *)(r + (ulong)u * 4)));
            }
            const float t = simd_sum(acc.x + acc.y + acc.z + acc.w);
            if (lane == 0) { y[row] = t; }
        }

        // Same geometry, 16-byte unit.
        kernel void roof_rows_u16(device const uchar *w [[buffer(0)]],
                                  device float *y [[buffer(1)]],
                                  constant RoofParams &p [[buffer(2)]],
                                  uint group [[threadgroup_position_in_grid]],
                                  uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
            const uint row = group * 8 + sg;
            if (row >= p.rowCount) { return; }
            device const uchar *r = w + (ulong)row * p.rowStride;
            uint4 acc = 0;
            for (uint u = lane; u < p.unitsPerRow; u += 32) {
                acc += *(device const packed_uint4 *)(r + (ulong)u * 16);
            }
            const float t = simd_sum(float(acc.x ^ acc.y ^ acc.z ^ acc.w));
            if (lane == 0) { y[row] = t; }
        }

        // Flat grid stride over the whole buffer — the least constrained read this
        // GPU can be asked for, and therefore the honest upper bound.
        kernel void roof_flat_u16(device const uint4 *w [[buffer(0)]],
                                  device float *y [[buffer(1)]],
                                  constant RoofParams &p [[buffer(2)]],
                                  uint gid [[thread_position_in_grid]],
                                  uint total [[threads_per_grid]],
                                  uint lane [[thread_index_in_simdgroup]]) {
            uint4 acc = 0;
            for (uint u = gid; u < p.unitsPerRow; u += total) { acc += w[u]; }
            const float t = simd_sum(float(acc.x ^ acc.y ^ acc.z ^ acc.w));
            if (lane == 0) { y[gid / 32] = t; }
        }

        kernel void roof_flat_u4(device const uint *w [[buffer(0)]],
                                 device float *y [[buffer(1)]],
                                 constant RoofParams &p [[buffer(2)]],
                                 uint gid [[thread_position_in_grid]],
                                 uint total [[threads_per_grid]],
                                 uint lane [[thread_index_in_simdgroup]]) {
            uint acc = 0;
            for (uint u = gid; u < p.unitsPerRow; u += total) { acc += w[u]; }
            const float t = simd_sum(float(acc));
            if (lane == 0) { y[gid / 32] = t; }
        }

        // A dispatch that touches nothing. Prices the launch alone.
        kernel void roof_empty(device float *y [[buffer(1)]],
                               uint gid [[thread_position_in_grid]]) {
            if (gid == 0xFFFFFFFFu) { y[0] = 1; }
        }
        """

    let options = MTLCompileOptions()
    options.mathMode = .fast
    let library: any MTLLibrary
    do {
        library = try device.makeLibrary(
            source: normalisation + "\n" + decoders + "\n" + quantised + "\n" + f16Kernel
                + "\n" + Variants.source + "\n" + MLXVariants.source + "\n"
                + Diagnosis.source + "\n" + roof,
            options: options)
    } catch {
        report("shader compile failed: \(error)")
        exit(1)
    }

    var pipelineCache: [String: any MTLComputePipelineState] = [:]
    func pipeline(_ name: String) -> any MTLComputePipelineState {
        if let p = pipelineCache[name] { return p }
        guard let f = library.makeFunction(name: name) else {
            report("no kernel \(name)")
            exit(1)
        }
        guard let p = try? device.makeComputePipelineState(function: f) else {
            report("pipeline failed for \(name)")
            exit(1)
        }
        pipelineCache[name] = p
        return p
    }

    // ------------------------------------------------------------- buffers
    let maxBytes = 640 * 1_048_576
    // The two MLX sibling planes. An affine tensor's scales and biases live in
    // tensors of their own, so they get buffers of their own here as well: a
    // decode step must find them cold, at their own ascending offsets, exactly
    // as it finds the weights.
    let planeBytes = 48 * 1_048_576
    guard let weights = device.makeBuffer(length: maxBytes, options: .storageModeShared),
        let outputs = device.makeBuffer(length: 8 * 1_048_576, options: .storageModeShared),
        let reference = device.makeBuffer(length: 8 * 1_048_576, options: .storageModeShared),
        let activation = device.makeBuffer(length: 64 * 1_048_576, options: .storageModeShared),
        let scalePlane = device.makeBuffer(length: planeBytes, options: .storageModeShared),
        let biasPlane = device.makeBuffer(length: planeBytes, options: .storageModeShared)
    else {
        report("allocation failed")
        exit(1)
    }

    let wp = weights.contents().bindMemory(to: UInt32.self, capacity: maxBytes / 4)
    var seed: UInt32 = 0x1234_5678
    for i in 0 ..< (maxBytes / 4) {
        seed ^= seed << 13
        seed ^= seed >> 17
        seed ^= seed << 5
        wp[i] = (seed & 0x0FFF_0FFF) | 0x3000_3000
    }
    let ap = activation.contents().bindMemory(to: Float.self, capacity: 16 * 1_048_576)
    for i in 0 ..< (16 * 1_048_576) { ap[i] = Float(i % 17) * 0.031_25 - 0.25 }
    // **The dyadic activation above cannot detect a reassociation, and a
    // correctness check that cannot fail is not one.** `i % 17 * 0.031_25 -
    // 0.25` is exactly representable, and so is its product with a 4-bit
    // integer and an fp16 scale, so a sum of nine hundred such terms is exact
    // whatever order it is added in — every candidate here matched the shipping
    // kernel bit for bit on it, including the ones that demonstrably reorder the
    // sum. This region carries full-mantissa values instead, where the order of
    // addition is visible in the last place.
    let roughAt = 8 * 1_048_576
    var roughSeed: UInt32 = 0x9E37_79B9
    for i in 0 ..< (4 * 1_048_576) {
        roughSeed ^= roughSeed << 13
        roughSeed ^= roughSeed >> 17
        roughSeed ^= roughSeed << 5
        ap[roughAt + i] = Float(bitPattern: (roughSeed & 0x007F_FFFF) | 0x3F80_0000) - 1.5
    }
    // Scales and biases at magnitudes an affine quantiser really produces: a
    // group's scale is (max - min) / 15 and its bias is the minimum, so a scale
    // is small and positive and a bias straddles zero. Denormals and infinities
    // would make a candidate's arithmetic look different for reasons that have
    // nothing to do with its geometry.
    let sp = scalePlane.contents().bindMemory(to: Float16.self, capacity: planeBytes / 2)
    let bp = biasPlane.contents().bindMemory(to: Float16.self, capacity: planeBytes / 2)
    for i in 0 ..< (planeBytes / 2) {
        sp[i] = Float16(0.002 + Double(i % 29) * 0.000_37)
        bp[i] = Float16(-0.11 + Double(i % 23) * 0.009)
    }

    // ------------------------------------------------------------- timing

    /// One submission of `body`, timed on the device's own clock.
    ///
    /// - Complexity: one commit and one wait.
    func submitOnce(_ body: (any MTLComputeCommandEncoder) -> Void) -> Double {
        guard let cb = queue.makeCommandBufferWithUnretainedReferences(),
            let e = cb.makeComputeCommandEncoder(dispatchType: .concurrent)
        else {
            report("no encoder")
            exit(1)
        }
        body(e)
        e.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        if let err = cb.error {
            report("submission failed: \(err)")
            exit(1)
        }
        return cb.gpuEndTime - cb.gpuStartTime
    }

    func timeGPU(
        runs: Int = 9, warm: Int = 3,
        _ body: (any MTLComputeCommandEncoder) -> Void
    ) -> Double {
        var samples: [Double] = []
        for i in 0 ..< (runs + warm) {
            let t = submitOnce(body)
            if i >= warm { samples.append(t) }
        }
        samples.sort()
        return samples[samples.count / 2]
    }

    /// Every arm timed against every other, pass by pass, reported as minima.
    ///
    /// **A median over consecutive passes of one arm cannot decide these.** The
    /// spread between two passes of the *same* arm on this machine reaches ten
    /// per cent — larger than most of the differences being looked for — and it
    /// drifts, so running arm A's nine passes and then arm B's nine compares two
    /// different windows of the machine as much as two kernels. Interleaving
    /// puts every arm in every window.
    ///
    /// Minima rather than medians because the contamination here is one-sided:
    /// nothing makes a submission finish faster than the hardware allows, and
    /// everything that interferes makes it slower. The fastest pass an arm ever
    /// managed is the closest available estimate of what it costs; a median is
    /// that plus however much interference the window happened to carry.
    ///
    /// - Complexity: `passes` submissions per arm.
    func raceArms(
        _ arms: [(name: String, body: (any MTLComputeCommandEncoder) -> Void)],
        passes: Int = 7, warm: Int = 2
    ) -> [Double] {
        var best = [Double](repeating: .infinity, count: arms.count)
        for pass in 0 ..< (passes + warm) {
            for (index, arm) in arms.enumerated() {
                let t = submitOnce(arm.body)
                if pass >= warm { best[index] = Swift.min(best[index], t) }
            }
        }
        return best
    }

    func gbps(_ bytes: Int, _ seconds: Double) -> Double { Double(bytes) / seconds / 1e9 }

    let pRowsU4 = pipeline("roof_rows_u4")
    let pRowsU16 = pipeline("roof_rows_u16")
    let pEmpty = pipeline("roof_empty")

    // =================================================== 1. roofs and launches
    if wants("roof") {
        func roofRows(
            _ pipe: any MTLComputePipelineState, rowCount: Int, unitsPerRow: Int,
            unitBytes: Int, label: String, repeats: Int = 1
        ) {
            let stride = unitsPerRow * unitBytes
            let bytes = rowCount * stride
            guard bytes <= maxBytes else {
                report("\(label): too big")
                return
            }
            var p = RoofParams(
                unitsPerRow: UInt32(unitsPerRow), rowCount: UInt32(rowCount),
                rowStride: UInt32(stride))
            let groups = MTLSize(width: (rowCount + 7) / 8, height: 1, depth: 1)
            let tg = MTLSize(width: 256, height: 1, depth: 1)
            let t = timeGPU { e in
                e.setComputePipelineState(pipe)
                e.setBuffer(weights, offset: 0, index: 0)
                e.setBuffer(outputs, offset: 0, index: 1)
                e.setBytes(&p, length: MemoryLayout<RoofParams>.stride, index: 2)
                for _ in 0 ..< repeats { e.dispatchThreadgroups(groups, threadsPerThreadgroup: tg) }
            }
            report(
                "  \(pad(label, 26)) \(pad(fmt(Double(bytes) / 1e6) + " MB", 11))"
                    + "tg=\(pad("\(groups.width)", 7))\(pad(fmt(t * 1e3 / Double(repeats), 4) + " ms", 12))"
                    + fmt(gbps(bytes * repeats, t)) + " GB/s")
        }

        func roofFlat(bytes: Int, unitBytes: Int, label: String, threads: Int) {
            var p = RoofParams(unitsPerRow: UInt32(bytes / unitBytes), rowCount: 0, rowStride: 0)
            let pipe = unitBytes == 16 ? pipeline("roof_flat_u16") : pipeline("roof_flat_u4")
            let t = timeGPU { e in
                e.setComputePipelineState(pipe)
                e.setBuffer(weights, offset: 0, index: 0)
                e.setBuffer(outputs, offset: 0, index: 1)
                e.setBytes(&p, length: MemoryLayout<RoofParams>.stride, index: 2)
                e.dispatchThreadgroups(
                    MTLSize(width: threads / 256, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            }
            report(
                "  \(pad("\(label) threads=\(threads)", 26)) "
                    + "\(pad(fmt(Double(bytes) / 1e6) + " MB", 11))"
                    + "tg=\(pad("\(threads / 256)", 7))\(pad(fmt(t * 1e3, 4) + " ms", 12))"
                    + fmt(gbps(bytes, t)) + " GB/s")
        }

        report("")
        report("== uncontested read roof (512 MB, cold) ==")
        for threads in [8192, 32768, 131_072, 262_144] {
            roofFlat(bytes: 512 * 1_048_576, unitBytes: 16, label: "flat uint4", threads: threads)
        }
        for threads in [32768, 131_072] {
            roofFlat(bytes: 512 * 1_048_576, unitBytes: 4, label: "flat uint ", threads: threads)
        }
        roofRows(pRowsU16, rowCount: 8192, unitsPerRow: 4096, unitBytes: 16, label: "rows uint4  8K x 64K")
        roofRows(pRowsU4, rowCount: 8192, unitsPerRow: 16384, unitBytes: 4, label: "rows uchar4 8K x 64K")
        roofRows(pRowsU4, rowCount: 65536, unitsPerRow: 2048, unitBytes: 4, label: "rows uchar4 64K x 8K")
        roofRows(pRowsU4, rowCount: 262_144, unitsPerRow: 512, unitBytes: 4, label: "rows uchar4 256K x 2K")

        // **How much of this machine one threadgroup can reach**, which is the
        // whole price of a fused block. Metal has no grid-wide barrier, so a
        // kernel that computes a transformer block from its normalisation to its
        // residual — where attention must not read a cache plane before the
        // append has finished writing it — can synchronise only inside a
        // threadgroup. One threadgroup is one core, and the sweep below says
        // what that costs against the whole part. 64 MB rather than 512 so the
        // narrow end finishes.
        report("")
        report("== read roof against threadgroup count (64 MB, cold) ==")
        for threads in [256, 512, 1024, 2048, 4096, 8192, 32768, 131_072] {
            roofFlat(bytes: 64 * 1_048_576, unitBytes: 16, label: "flat uint4", threads: threads)
        }

        report("")
        report("== launch and barrier pricing (empty kernel) ==")
        func priceLaunches(_ count: Int, barriers: Bool) -> Double {
            timeGPU { e in
                e.setComputePipelineState(pEmpty)
                e.setBuffer(outputs, offset: 0, index: 1)
                for i in 0 ..< count {
                    e.dispatchThreadgroups(
                        MTLSize(width: 1, height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                    if barriers, i + 1 < count { e.memoryBarrier(scope: .buffers) }
                }
            }
        }
        for n in [1, 64, 256, 422] {
            let plain = priceLaunches(n, barriers: false)
            let barred = priceLaunches(n, barriers: true)
            report(
                "  \(pad("\(n) dispatches", 26)) concurrent \(fmt(plain * 1e3, 4)) ms "
                    + "(\(fmt(plain * 1e6 / Double(n), 3)) us each)   barriered \(fmt(barred * 1e3, 4)) ms "
                    + "(\(fmt(barred * 1e6 / Double(n), 3)) us each)")
        }
    }

    // ============================================ 2. a decode step, byte for byte
    /// Encodes one model's projections at fresh offsets and reports GB/s.
    ///
    /// `barrierEvery` of 1 puts a barrier between every dispatch; 0 puts none.
    ///
    /// `kernelFor` is handed the whole ``Projection`` and not only its packing,
    /// because the question this file exists to answer about `R` is whether it
    /// should be *chosen from the row count* — and a rule that cannot see the
    /// row count cannot be measured.
    typealias DecodePlan = (kernel: Kernel, rows: Int, columns: Int, offset: Int, bytes: Int)

    /// Where each of a model's projections lands in the weight buffer, and which
    /// kernel reads it.
    ///
    /// Laid out afresh at ascending offsets so that no two projections of one
    /// step share bytes, which is what makes the step's read cold.
    ///
    /// - Complexity: O(*dispatches*).
    func decodePlans(_ model: ModelShape, kernelFor: (Projection) -> Kernel) -> [DecodePlan] {
        var plans: [DecodePlan] = []
        var offset = 0
        for projection in model.dispatches {
            let kernel = kernelFor(projection)
            let stride = projection.packing.rowStride(k: projection.columns)
            let bytes = projection.rows * stride
            if offset + bytes > maxBytes { offset = 0 }
            plans.append((kernel, projection.rows, projection.columns, offset, bytes))
            offset += bytes
        }
        return plans
    }

    /// Encodes one whole decode step's GEMVs onto `e`.
    ///
    /// Separated from the timing so that ``raceArms`` can interleave two
    /// geometries pass by pass rather than run one arm's passes and then the
    /// other's.
    ///
    /// - Complexity: O(*plans*) encoder calls.
    func encodeDecode(_ plans: [DecodePlan], barrierEvery: Int, roofOnly: Bool)
        -> (any MTLComputeCommandEncoder) -> Void
    {
        { e in
            for (index, plan) in plans.enumerated() {
                let stride = plan.kernel.packing.rowStride(k: plan.columns)
                if roofOnly {
                    var rp = RoofParams(
                        unitsPerRow: UInt32(stride / 4), rowCount: UInt32(plan.rows),
                        rowStride: UInt32(stride))
                    e.setComputePipelineState(pRowsU4)
                    e.setBuffer(weights, offset: plan.offset, index: 0)
                    e.setBuffer(outputs, offset: 0, index: 1)
                    e.setBytes(&rp, length: MemoryLayout<RoofParams>.stride, index: 2)
                    e.dispatchThreadgroups(
                        MTLSize(width: (plan.rows + 7) / 8, height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                } else {
                    var gp = GEMVParams(
                        columns: UInt32(plan.columns), rowCount: UInt32(plan.rows),
                        rowStride: UInt32(stride), weightOffset: 0,
                        unitsPerRow: UInt32(plan.kernel.units(k: plan.columns)),
                        groupSize: UInt32(plan.kernel.packing.blockElements),
                        groupsPerRow: UInt32(plan.columns / plan.kernel.packing.blockElements),
                        hasResidual: 0)
                    e.setComputePipelineState(pipeline(plan.kernel.function))
                    e.setBuffer(weights, offset: plan.offset, index: 0)
                    e.setBuffer(activation, offset: 0, index: 1)
                    e.setBuffer(outputs, offset: 0, index: 2)
                    e.setBytes(&gp, length: MemoryLayout<GEMVParams>.stride, index: 3)
                    e.setBuffer(activation, offset: 0, index: 6)
                    e.dispatchThreadgroups(
                        MTLSize(width: plan.kernel.threadgroups(rows: plan.rows), height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                }
                if barrierEvery > 0, (index + 1) % barrierEvery == 0, index + 1 < plans.count {
                    e.memoryBarrier(scope: .buffers)
                }
            }
        }
    }

    func decodeSweep(
        _ model: ModelShape, kernelFor: (Projection) -> Kernel,
        barrierEvery: Int, roofOnly: Bool
    ) -> (seconds: Double, bytes: Int, launches: Int) {
        let plans = decodePlans(model, kernelFor: kernelFor)
        let total = plans.reduce(0) { $0 + $1.bytes }
        let t = timeGPU(runs: 5, warm: 2, encodeDecode(plans, barrierEvery: barrierEvery, roofOnly: roofOnly))
        return (t, total, plans.count)
    }

    let models: [ModelShape] = [
        smolLM2(q4_0, head: q8_0),
        smolLM2(q5_0, head: q8_0),  // what "Q4_K_M" is mostly made of
        smolLM2(q4_K, head: q8_0),
        smolLM2(q6_K, head: q8_0),
        smolLM2(q8_0, head: q8_0),
        smolLM2(f16, head: f16),
        qwen25(q8_0)
    ]

    if wants("decode") {
        report("")
        report("== a decode step's GEMVs, cold weights, real kernels ==")
        report("  model                     launches  MB     roof-noBar  roof-Bar  gemv-noBar  gemv-Bar")
        for model in models {
            let bytes = model.streamedBytes
            guard bytes <= maxBytes else {
                report("  \(model.name): \(bytes / 1_048_576) MiB too big")
                continue
            }
            let roofFree = decodeSweep(
                model, kernelFor: { shipping[$0.packing.name]! }, barrierEvery: 0, roofOnly: true)
            let roofBar = decodeSweep(model, kernelFor: { shipping[$0.packing.name]! }, barrierEvery: 1, roofOnly: true)
            let gemvFree = decodeSweep(
                model, kernelFor: { shipping[$0.packing.name]! }, barrierEvery: 0, roofOnly: false)
            let gemvBar = decodeSweep(
                model, kernelFor: { shipping[$0.packing.name]! }, barrierEvery: 1, roofOnly: false)
            report(
                "  \(pad(model.name, 25)) \(pad("\(roofFree.launches)", 9))"
                    + "\(pad(fmt(Double(bytes) / 1e6, 0), 7))"
                    + "\(pad(fmt(gbps(bytes, roofFree.seconds)), 12))"
                    + "\(pad(fmt(gbps(bytes, roofBar.seconds)), 10))"
                    + "\(pad(fmt(gbps(bytes, gemvFree.seconds)), 12))"
                    + fmt(gbps(bytes, gemvBar.seconds)))
        }
    }

    /// The `R`-row variant of a packing's shipping kernel, or the shipping
    /// kernel itself when there is no such variant.
    ///
    /// fp16 has none — `Variants.swift` widens only the quantised families —
    /// and Q5_K stops at two, so both fall back rather than naming a function
    /// the library does not define.
    func widen(_ packing: Packing, _ r: Int) -> Kernel {
        let ship = shipping[packing.name]!
        let effective = packing.name == "Q5_K" ? Swift.min(r, 2) : r
        guard effective > 1, packing.name != "F16" else { return ship }
        return Kernel(
            function: "\(ship.function)_r\(effective)", packing: packing,
            unitsPerBlock: ship.unitsPerBlock, rows: effective)
    }

    // ================================ 4. the whole model under a wider geometry
    if wants("wide") {
        report("")
        report("== the same decode step with R rows per simdgroup ==")
        report("  barrierEvery=0 is every launch concurrent, =1 a barrier between every pair.")
        report("  The shipping region is between them: 361 launches in 241 groups, so about")
        report("  two thirds of a barrier per launch — which =2 brackets from below.")
        for barrierEvery in [0, 2, 1] {
            report("")
            report("  --- barrierEvery = \(barrierEvery) ---")
            report("  model                     R=1        R=2        R=4")
            for model in models {
                let bytes = model.streamedBytes
                guard bytes <= maxBytes else { continue }
                var cells: [String] = []
                for r in [1, 2, 4] {
                    let s = decodeSweep(
                        model, kernelFor: { widen($0.packing, r) },
                        barrierEvery: barrierEvery, roofOnly: false)
                    cells.append(pad(fmt(gbps(bytes, s.seconds)), 11))
                }
                report("  \(pad(model.name, 25)) \(cells.joined())")
            }
        }
    }

    // ====================================== 4b. R chosen from the row count
    //
    // The rule the whole exercise is for. `R > 1` gives a lane `R` independent
    // weight streams and so more memory-level parallelism, and it pays for that
    // by dividing the threadgroup count by `R` — so it can only win where there
    // were threadgroups to spare. A constant `R`, which is what llama.cpp's
    // `N_R0` is, has to be right at both ends of a model's shape range at once
    // and cannot be; a *threshold* on the row count can.
    if wants("rule") {
        report("")
        report("== R chosen from the row count, arms interleaved, minima ==")
        report("  A projection of `rows` rows gets R=2 (or R=4) when rows >= T, else R=1.")
        report("  Reported as a ratio to the R=1 arm of the same pass set: >1 is faster.")
        let rules: [(String, Int, Int)] =
            [("R=1", 1, Int.max)]
            + [1024, 2048, 4096, 8192, 16384].map { ("2@\($0)", 2, $0) }
            + [1024, 4096, 16384].map { ("4@\($0)", 4, $0) }
        for barrierEvery in [0, 2, 1] {
            report("")
            report("  --- barrierEvery = \(barrierEvery) ---")
            report(
                "  model                     "
                    + rules.map { pad($0.0, 10) }.joined())
            for model in models {
                let bytes = model.streamedBytes
                guard bytes <= maxBytes else { continue }
                let arms = rules.map { rule in
                    (
                        name: rule.0,
                        body: encodeDecode(
                            decodePlans(model) { widen($0.packing, $0.rows >= rule.2 ? rule.1 : 1) },
                            barrierEvery: barrierEvery, roofOnly: false)
                    )
                }
                let best = raceArms(arms)
                let cells = best.enumerated()
                    .map { index, seconds in
                        pad(
                            fmt(gbps(bytes, seconds)) + (index == 0 ? "" : " \(fmt(best[0] / seconds, 3))"),
                            10)
                    }
                report("  \(pad(model.name, 25)) \(cells.joined())")
            }
        }
    }

    // ================================ 4c. what the normalisation fold costs
    //
    // The fold replaced one launch that normalised a row and stored it with
    // twelve GEMVs that each normalise their own operand, and it was taken on a
    // barrier count rather than on this: **every one of a threadgroup's eight
    // simdgroups walks the whole operand**, so the row is loaded and normalised
    // eight times over. Whether that is worth removing is the difference
    // between the two normalising arms below; whether it was worth folding at
    // all is the difference between the plain arm and either of them.
    if wants("norm") {
        report("")
        report("== the normalising twin, and the row staged once per threadgroup ==")
        report("  plain = gemv_X, norm = the shipping twin, staged = the prototype.")
        report("  Ratios are against `norm`: >1 means the arm is faster than what ships.")
        report("  kernel   shape              tg      staged KB   plain      norm       staged")

        /// One GEMV arm, at whichever of the three forms `function` names.
        func gemvArm(_ function: String, _ kernel: Kernel, rows: Int, columns: Int)
            -> (any MTLComputeCommandEncoder) -> Void
        {
            let stride = kernel.packing.rowStride(k: columns)
            let staged = function.hasSuffix("_staged") ? columns * 4 : 0
            var gp = GEMVParams(
                columns: UInt32(columns), rowCount: UInt32(rows), rowStride: UInt32(stride),
                weightOffset: 0, unitsPerRow: UInt32(kernel.units(k: columns)),
                groupSize: UInt32(kernel.packing.blockElements),
                groupsPerRow: UInt32(columns / kernel.packing.blockElements),
                hasResidual: 0, hasGain: 1, epsilon: 1e-5)
            let pipe = pipeline(function)
            let groups = MTLSize(width: kernel.threadgroups(rows: rows), height: 1, depth: 1)
            return { e in
                e.setComputePipelineState(pipe)
                e.setBuffer(weights, offset: 0, index: 0)
                e.setBuffer(activation, offset: 0, index: 1)
                e.setBuffer(outputs, offset: 0, index: 2)
                e.setBytes(&gp, length: MemoryLayout<GEMVParams>.stride, index: 3)
                e.setBuffer(activation, offset: 0, index: 6)
                // The gain plane, taken from a different part of the activation
                // buffer so it is a distinct row rather than the operand again.
                e.setBuffer(activation, offset: 1 << 20, index: 7)
                if staged > 0 { e.setThreadgroupMemoryLength(staged, index: 0) }
                e.dispatchThreadgroups(
                    groups, threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            }
        }

        // The shapes a decode step's *normalising* projections actually have:
        // SmolLM2's gate/up and head, and Qwen2.5's. Large enough that the
        // weights are never in the system level cache.
        // The last three exist only to find the crossover: 32 KB of threadgroup
        // memory divided by `columns * 4` is how many threadgroups can be
        // resident on a core at once, and it falls 13, 8, 5, 4, 2, 1 across
        // this list.
        let shapes: [(rows: Int, columns: Int)] = [
            (49152, 576), (151936, 896), (49152, 1536), (24576, 2048),
            (24576, 3072), (24576, 4096), (24576, 4864)
        ]
        for family in ["Q4_0", "Q5_0", "Q8_0", "Q4_K", "Q5_K", "Q6_K"] {
            guard let ship = shipping[family] else { continue }
            for shape in shapes where shape.columns % ship.packing.blockElements == 0 {
                let stride = ship.packing.rowStride(k: shape.columns)
                let bytes = shape.rows * stride
                guard bytes <= maxBytes else { continue }
                // 32 KB is the M1's threadgroup allocation; past it the pipeline
                // is refused outright rather than merely crowded.
                guard shape.columns * 4 <= 32768 else { continue }
                let arms = ["", "_norm", "_norm_staged"]
                    .map { suffix in
                        (
                            name: ship.function + suffix,
                            body: gemvArm(
                                ship.function + suffix, ship, rows: shape.rows,
                                columns: shape.columns)
                        )
                    }
                let best = raceArms(arms)
                let groups = ship.threadgroups(rows: shape.rows)
                report(
                    "  \(pad(family, 8)) \(pad("\(shape.rows) x \(shape.columns)", 18)) "
                        + "\(pad("\(groups)", 8))\(pad(fmt(Double(shape.columns) * 4 / 1024), 12))"
                        + best.enumerated()
                        .map { index, seconds in
                            pad(
                                fmt(gbps(bytes, seconds))
                                    + (index == 1 ? "" : " \(fmt(best[1] / seconds, 3))"), 11)
                        }
                        .joined())
            }
        }
    }

    // ============================================== 3. the candidate geometries
    if wants("variants") {
        report("")
        report("== candidate GEMV geometries: seated cold copies, interleaved minima ==")
        report("  Every arm encodes `copies` dispatches of its kernel at non-overlapping")
        report("  offsets, seated so no arm reads bytes another arm just warmed; the arms")
        report("  race interleaved and the minimum is kept, because this file's own")
        report("  `raceArms` doctrine is that consecutive medians cannot decide differences")
        report("  smaller than the machine's drift. The rate is the *marginal* dispatch,")
        report("  (t(N) - t(1)) / (N - 1), so the command buffer's ~13 us floor prices the")
        report("  first copy and nothing else. This mode once bound offset 0 for every arm")
        report("  and run — at 8960 x 1536 that is 97% of the 8 MB system level cache, and")
        report("  the numbers it printed there were the cache's, not the kernel's.")
        report("  `roof_rows_r1` is a bare read of the same bytes at the same grid: the")
        report("  shape's ceiling, and the distance from it to an arm is decode work.")
        report("  kernel                 shape                MB      tg     copies  ms        GB/s   vs ship")

        // Shapes big enough that nothing survives in the system level cache.
        // The last two have K divisible by 256, which is what a K-quant needs.
        // The last five are Qwen2.5-1.5B's own projections, in n x k, added
        // because that is the model whose K-quant decode loses to llama.cpp by
        // half and none of the four above is shaped like it. 256 x 1536 is the
        // narrow one: 32 threadgroups on eight cores, which is where a wider
        // R has always lost before.
        let shapes: [(Int, Int, String)] = [
            (49152, 576, "49152 x 576"),
            (151936, 896, "151936 x 896"),
            (49152, 1536, "49152 x 1536"),
            (24576, 4864, "24576 x 4864"),
            (1536, 1536, "1536 x 1536 q/o"),
            (256, 1536, "256 x 1536 k/v"),
            (8960, 1536, "8960 x 1536 gate/up"),
            (1536, 8960, "1536 x 8960 down"),
            (151936, 1536, "151936 x 1536 head")
        ]
        let families: [(String, [String])] = [
            ("Q4_0", ["gemv_q4_0", "gemv_q4_0_r2", "gemv_q4_0_r4"]),
            (
                "Q5_0",
                [
                    "gemv_q5_0", "gemv_q5_0_r2", "gemv_q5_0_r4", "gemv_q5_0_wide",
                    "gemv_q5_0_wide_r2", "gemv_q5_0_wide_r4"
                ]
            ),
            ("Q5_1", ["gemv_q5_1", "gemv_q5_1_r2", "gemv_q5_1_r4"]),
            (
                "Q8_0",
                [
                    "gemv_q8_0", "gemv_q8_0_r2", "gemv_q8_0_r4", "gemv_q8_0_wide",
                    "gemv_q8_0_wide_r2", "gemv_q8_0_wide_r4"
                ]
            ),
            (
                "Q4_K",
                [
                    "gemv_q4_K", "gemv_q4_K_r2", "gemv_q4_K_r4", "gemv_q4_K_wide",
                    "gemv_q4_K_wide_r2", "gemv_q4_K_wide_r4",
                    "gemv_q4_K_blk", "gemv_q4_K_pair", "gemv_q4_K_pair_r2"
                ]
            ),
            ("Q5_K", ["gemv_q5_K", "gemv_q5_K_r2"]),
            (
                "Q6_K",
                [
                    "gemv_q6_K", "gemv_q6_K_r2", "gemv_q6_K_r4",
                    "gemv_q6_K_blk"
                ]
            )
        ]
        let unitsFor: [String: Int] = [
            "gemv_q4_K_wide": 8, "gemv_q4_K_wide_r2": 8, "gemv_q4_K_wide_r4": 8,
            "gemv_q8_0_wide": 2, "gemv_q8_0_wide_r2": 2, "gemv_q8_0_wide_r4": 2,
            "gemv_q5_0_wide": 1, "gemv_q5_0_wide_r2": 1, "gemv_q5_0_wide_r4": 1
        ]
        // Rows a simdgroup, where the name does not say so. The suffix rule
        // priced a two-row kernel on a one-row grid once — half its simdgroups
        // returned at the guard and the number read as a win.
        let rowsFor: [String: Int] = ["gemv_q4_K_blk": 2]
        struct VariantArm {
            let function: String
            let unitsPerRow: Int
            let grid: Int
        }
        let onlyFamily = ProcessInfo.processInfo.environment["GPUROOF_FAMILY"]
        for (rows, columns, label) in shapes {
            report("  --- \(label) ---")
            for (family, functions) in families {
                if let onlyFamily, family != onlyFamily { continue }
                guard let ship = shipping[family] else { continue }
                guard columns % ship.packing.blockElements == 0 else { continue }
                let stride = ship.packing.rowStride(k: columns)
                let span = rows * stride
                guard span <= maxBytes else { continue }
                // Enough copies that the working set is several times the 8 MB
                // system level cache when the buffer allows, at least eight so
                // the marginal averages over seven, at most sixty-four.
                // `GPUROOF_COLDMB` widens the target: a rate that holds at
                // 48 MB and sags at 512 is a working-set effect — TLB and DRAM
                // behaviour at model scale — not a kernel's, and the in-region
                // numbers stream the better part of a gigabyte.
                let coldMB =
                    ProcessInfo.processInfo.environment["GPUROOF_COLDMB"]
                    .flatMap(Int.init) ?? 48
                var copies = (coldMB * 1_048_576 + span - 1) / span
                copies = Swift.max(copies, 8)
                copies = Swift.min(copies, 64)
                copies = Swift.min(copies, maxBytes / span)
                copies = Swift.max(copies, 1)
                let slots = copies

                var arms: [VariantArm] = [
                    VariantArm(
                        function: "roof_rows_r1", unitsPerRow: stride / 4,
                        grid: (rows + 7) / 8)
                ]
                for function in functions {
                    let r =
                        rowsFor[function]
                        ?? ((function.hasSuffix("_r2") || function.hasSuffix("_s2"))
                            ? 2
                            : ((function.hasSuffix("_r4") || function.hasSuffix("_s4")) ? 4 : 1))
                    let kernel = Kernel(
                        function: function, packing: ship.packing,
                        unitsPerBlock: unitsFor[function] ?? ship.unitsPerBlock, rows: r)
                    arms.append(
                        VariantArm(
                            function: function, unitsPerRow: kernel.units(k: columns),
                            grid: kernel.threadgroups(rows: rows)))
                }

                func body(_ arm: VariantArm, seat: Int, encoding: Int)
                    -> (any MTLComputeCommandEncoder) -> Void
                {
                    { e in
                        e.setComputePipelineState(pipeline(arm.function))
                        e.setBuffer(weights, offset: 0, index: 0)
                        e.setBuffer(activation, offset: 0, index: 1)
                        e.setBuffer(outputs, offset: 0, index: 2)
                        e.setBuffer(activation, offset: 0, index: 6)
                        for copy in 0 ..< encoding {
                            let slot = (seat + copy) % slots
                            var gp = GEMVParams(
                                columns: UInt32(columns), rowCount: UInt32(rows),
                                rowStride: UInt32(stride),
                                weightOffset: UInt32(slot * span),
                                unitsPerRow: UInt32(arm.unitsPerRow),
                                groupSize: UInt32(ship.packing.blockElements),
                                groupsPerRow: UInt32(columns / ship.packing.blockElements),
                                hasResidual: 0)
                            e.setBytes(
                                &gp, length: MemoryLayout<GEMVParams>.stride, index: 3)
                            e.dispatchThreadgroups(
                                MTLSize(width: arm.grid, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(
                                    width: 256, height: 1, depth: 1))
                        }
                    }
                }

                let one = raceArms(
                    arms.enumerated()
                        .map { index, arm in
                            (arm.function, body(arm, seat: index, encoding: 1))
                        }, passes: 5, warm: 2)
                let many =
                    copies > 1
                    ? raceArms(
                        arms.enumerated()
                            .map { index, arm in
                                (arm.function, body(arm, seat: index, encoding: copies))
                            }, passes: 3, warm: 1)
                    : one
                let marginals = arms.indices.map { index in
                    copies > 1
                        ? (many[index] - one[index]) / Double(copies - 1)
                        : many[index]
                }
                let baseline = marginals[1]
                for (index, arm) in arms.enumerated() {
                    let marginal = marginals[index]
                    let ratio =
                        index == 0
                        ? "  ceiling"
                        : (index == 1 ? "" : " \(fmt(baseline / marginal, 3))x")
                    report(
                        "  \(pad(arm.function, 22)) \(pad(label, 20)) "
                            + "\(pad(fmt(Double(span) / 1e6), 7))\(pad("\(arm.grid)", 7))"
                            + "\(pad("\(copies)", 7))\(pad(fmt(marginal * 1e3, 4), 10))"
                            + "\(pad(fmt(gbps(span, marginal)), 7))\(ratio)")
                }
            }
        }
    }

    // ================================= 5b. the GGUF packings, rows sharing an x
    //
    // Whether what the MLX packing gained from `R` rows per simdgroup carries to
    // a packing whose scales live inside the block.
    //
    // **The arms are the point.** `_r2`/`_r4` are ``Variants``' original form —
    // `R` weight streams, `R` sets of activation loads — which measured a wash
    // everywhere but `Q4_0`. `_s2`/`_s4` are the same `R` with the two loops
    // swapped, so one activation load feeds all `R`. Racing both against R=1 in
    // one interleaved pass set re-prices the old conclusion and the new one
    // together, in the same window of the machine.
    if wants("shared") {
        report("")
        report("== R rows per simdgroup, unshared (_r) against shared (_s) ==")
        report("  Ratios are against R=1 in the same interleaved pass set: >1 is faster.")
        let forms = ["", "_r2", "_r4", "_s2", "_s4"]
        for barrierEvery in [0, 2, 1] {
            report("")
            report("  --- barrierEvery = \(barrierEvery) ---")
            report(
                "  model                     "
                    + forms.map { pad($0.isEmpty ? "R=1" : String($0.dropFirst()), 11) }.joined())
            for model in models {
                let bytes = model.streamedBytes
                guard bytes <= maxBytes else { continue }
                // fp16 has no widened family at all, and Q5_K has no `_r4`.
                guard model.block.allSatisfy({ $0.packing.name != "F16" }) else { continue }
                let arms = forms.map { suffix in
                    (
                        name: suffix,
                        body: encodeDecode(
                            decodePlans(model) { projection in
                                let ship = shipping[projection.packing.name]!
                                let r = suffix.isEmpty ? 1 : Int(String(suffix.dropFirst(2)))!
                                guard r > 1 else { return ship }
                                return Kernel(
                                    function: ship.function + suffix, packing: projection.packing,
                                    unitsPerBlock: ship.unitsPerBlock, rows: r)
                            },
                            barrierEvery: barrierEvery, roofOnly: false)
                    )
                }
                let best = raceArms(arms, passes: 5)
                let cells = best.enumerated()
                    .map { index, seconds in
                        pad(
                            fmt(gbps(bytes, seconds))
                                + (index == 0 ? "" : " \(fmt(best[0] / seconds, 3))"), 11)
                    }
                report("  \(pad(model.name, 25)) \(cells.joined())")
            }
        }
    }

    // ============================================ 6. the MLX 4-bit GEMV, raced
    //
    // The one cell where the opponent is the format's own reference
    // implementation. The 12.626 ms a decode step against mlx-lm's 6.871 that
    // motivated this section predates the threadgroup-band chunk rule and the
    // registered split reduction — the durable gated ratio has since been
    // 1.245-1.259 (8.645 ms), and the register-accumulator kernel then took
    // another 1.112x off the region. The *mechanism* below is unchanged and is
    // the part worth keeping.
    //
    // **What mlx-lm actually runs here is `qmv`, not `qmv_fast`.** `qmv_fast`
    // needs `K % 512 == 0` at four bits and this model reduces over 896 and
    // 4864, neither of which is — so every projection takes the bounds-checked
    // path with one four-byte pack per thread, which is the same four bytes our
    // unit is. The 1.84x is therefore not a wider weight load. It is that
    // `qmv` gives one simdgroup four output rows and loads the activation once
    // for all four, fetches a scale and a bias as one typed load each instead
    // of as two `uchar`s each, and folds the affine bias into `sum * bias`
    // rather than adding it to every weight.
    if wants("mlx") {
        let model = mlxQwen25()

        /// Where each projection's three planes land, cold and non-overlapping.
        typealias MLXPlan = (
            rows: Int, columns: Int, weightOffset: Int, planeOffset: Int, bytes: Int
        )
        /// Bytes one row of `columns` weights occupies at `bits` bits.
        func mlxRowStride(_ columns: Int, bits: Int) -> Int { columns * bits / 8 }

        func mlxPlans(bits: Int) -> [MLXPlan] {
            var plans: [MLXPlan] = []
            var weightAt = 0
            var planeAt = 0
            for projection in model.dispatches {
                let w = projection.rows * mlxRowStride(projection.columns, bits: bits)
                let g = projection.rows * projection.groups(model.groupSize) * 2
                if weightAt + w > maxBytes { weightAt = 0 }
                if planeAt + g > planeBytes { planeAt = 0 }
                plans.append((projection.rows, projection.columns, weightAt, planeAt, w + 2 * g))
                weightAt += w
                planeAt += g
            }
            return plans
        }

        /// One dispatch of `arm` over one projection.
        func encodeMLX(
            _ arm: MLXArm, _ plan: MLXPlan, into e: any MTLComputeCommandEncoder,
            output: any MTLBuffer, activationAt: Int = 0, bits: Int = 4
        ) {
            // Four packed bytes are a unit whatever the width; what changes is
            // how many weights they decode to and therefore how many units a row
            // is made of.
            var gp = GEMVParams(
                columns: UInt32(plan.columns), rowCount: UInt32(plan.rows),
                rowStride: UInt32(mlxRowStride(plan.columns, bits: bits)), weightOffset: 0,
                unitsPerRow: UInt32(mlxRowStride(plan.columns, bits: bits) / 4),
                groupSize: UInt32(model.groupSize),
                groupsPerRow: UInt32(plan.columns / model.groupSize), hasResidual: 0)
            e.setComputePipelineState(pipeline(arm.function))
            e.setBuffer(weights, offset: plan.weightOffset, index: 0)
            e.setBuffer(activation, offset: activationAt, index: 1)
            e.setBuffer(output, offset: 0, index: 2)
            e.setBytes(&gp, length: MemoryLayout<GEMVParams>.stride, index: 3)
            e.setBuffer(scalePlane, offset: plan.planeOffset, index: 4)
            e.setBuffer(biasPlane, offset: plan.planeOffset, index: 5)
            e.setBuffer(activation, offset: activationAt, index: 6)
            e.dispatchThreadgroups(
                MTLSize(width: arm.threadgroups(rows: plan.rows), height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(
                    width: arm.threadsPerThreadgroup, height: 1, depth: 1))
        }

        // ------------------------------------------------------- correctness
        report("")
        report("== MLX candidates against the shipping kernel ==")
        report("  Exact arms are held to zero differing bits; the rest to 1e-4 relative,")
        report("  because a wider unit and a factored bias are both reassociations.")
        let checkRows = 512
        let checkColumns = 896
        let checkPlan: MLXPlan = (checkRows, checkColumns, 0, 0, 0)
        let rough = roughAt * MemoryLayout<Float>.stride
        _ = timeGPU(runs: 1, warm: 0) { e in
            encodeMLX(
                MLXArms.baseline, checkPlan, into: e, output: reference, activationAt: rough)
        }
        let want = Array(
            UnsafeBufferPointer(
                start: reference.contents().bindMemory(to: Float.self, capacity: checkRows),
                count: checkRows))
        var rejected = Set<String>()
        for arm in MLXArms.all where arm.function != MLXArms.baseline.function {
            _ = timeGPU(runs: 1, warm: 0) { e in
                encodeMLX(arm, checkPlan, into: e, output: outputs, activationAt: rough)
            }
            let got = outputs.contents().bindMemory(to: Float.self, capacity: checkRows)
            var worst = 0.0
            var bits = 0
            for i in 0 ..< checkRows {
                worst = Swift.max(
                    worst,
                    abs(Double(got[i] - want[i])) / Swift.max(abs(Double(want[i])), 1e-3))
                if got[i].bitPattern != want[i].bitPattern { bits += 1 }
            }
            let ok = arm.exact ? bits == 0 : worst < 1e-4
            if !ok { rejected.insert(arm.function) }
            report(
                "  \(pad(arm.function, 24)) \(pad("\(bits)/\(checkRows) bits", 16))"
                    + "rel \(String(format: "%.3e", worst))  \(ok ? "ok" : "MISMATCH")")
        }

        // ------------------------------------------------- one shape at a time
        //
        // **This section used to encode one dispatch per submission at offset
        // zero for every arm, and both halves of that were wrong.** A 0.45 MB
        // dispatch alone in a command buffer is timed against the command
        // buffer's floor — measured at 13.15 us against a 7.81 us dispatch — and
        // an interleaved race in which every arm reads the same offset hands
        // each arm the previous one's bytes out of the 8 MB system level cache.
        // Together they produced "MLX 4-bit reaches 22.6 GB/s at 896x896", which
        // is 0.4516 MB divided by a number that is two thirds ramp, and they also
        // produced three readings *above* the 62.9 GB/s roof. See the `why` mode,
        // which exists because of this.
        //
        // Both are fixed here: arm `i` starts at copy `i`, and each arm encodes
        // as many copies as fit so the floor is amortised rather than measured.
        report("")
        report("== MLX 4-bit candidates, cold, replicated per shape ==")
        report("  Ratios are against gemv_mlx4 in the same interleaved pass set: >1 is faster.")
        report("  GB/s is per dispatch: the arm's copies divided into its total.")
        // **(896, 896) and (128, 896) are here because the region says they
        // decide it and this list did not have them.** Four rows to a simdgroup
        // divides a dispatch's threadgroup count by four, and at 4864 rows or
        // 151936 that leaves 152 or 4748 — plenty. At 896 rows it leaves 28 and
        // at 128 it leaves 4, on a part with eight cores. Every shape this sweep
        // used to carry was one of the large ones, which is how a kernel that
        // wins its own benchmark can lose the engine.
        let shapes: [(Int, Int)] = [
            (151_936, 896), (4864, 896), (896, 4864), (49152, 896), (896, 896), (128, 896)
        ]
        for (rows, columns) in shapes {
            let weightSpan = rows * (columns / 2)
            let planeSpan = rows * (columns / model.groupSize) * 2
            let bytes = weightSpan + 2 * planeSpan
            guard weightSpan <= maxBytes, planeSpan <= planeBytes else { continue }
            // Enough copies to bury the floor, and never more than the buffers
            // hold. At the head one is all that fits, and at 76.6 MB one is
            // already ten times the system level cache.
            let copies = Swift.max(
                Swift.min(32, maxBytes / weightSpan, planeBytes / planeSpan), 1)
            let live = MLXArms.all.filter { !rejected.contains($0.function) }
            let best = raceArms(
                live.enumerated()
                    .map { seat, arm in
                        (
                            name: arm.function,
                            body: { (e: any MTLComputeCommandEncoder) in
                                for copy in 0 ..< copies {
                                    let slot = (seat + copy) % copies
                                    encodeMLX(
                                        arm, (rows, columns, slot * weightSpan, slot * planeSpan, 0),
                                        into: e, output: outputs)
                                }
                            }
                        )
                    })
            report("  --- \(rows) x \(columns), \(fmt(Double(bytes) / 1e6)) MB x\(copies) ---")
            for (index, arm) in live.enumerated() {
                let each = best[index] / Double(copies)
                report(
                    "    \(pad(arm.function, 24))\(pad(fmt(each * 1e6, 2) + " us", 12))"
                        + "\(pad(fmt(gbps(bytes, each)) + " GB/s", 14))"
                        + (index == 0 ? "" : fmt(best[0] / best[index], 3) + "x"))
            }
        }

        // ------------------------------------------------ the whole decode step
        report("")
        report("== the MLX checkpoint's whole decode step ==")
        report(
            "  \(model.name): \(model.dispatches.count) projections, "
                + "\(fmt(Double(model.weightBytes) / 1e6)) MB packed + "
                + "\(fmt(Double(model.planeBytes) / 1e6)) MB of sibling planes.")
        report("  barrierEvery=0 is every launch concurrent, =1 a barrier between every pair.")
        /// The whole decode step at `bits`, every arm interleaved pass by pass.
        func raceStep(_ arms: [MLXArm], bits: Int) {
            let plans = mlxPlans(bits: bits)
            let stepBytes = plans.reduce(0) { $0 + $1.bytes }
            report("")
            report(
                "  \(model.name) at \(bits) bits: \(plans.count) projections, "
                    + "\(fmt(Double(stepBytes) / 1e6)) MB with both sibling planes.")
            for barrierEvery in [0, 2, 1] {
                report("")
                report("  --- barrierEvery = \(barrierEvery) ---")
                let live = arms.filter { !rejected.contains($0.function) }
                let best = raceArms(
                    live.map { arm in
                        (
                            name: arm.function,
                            body: { (e: any MTLComputeCommandEncoder) in
                                for (index, plan) in plans.enumerated() {
                                    encodeMLX(arm, plan, into: e, output: outputs, bits: bits)
                                    if barrierEvery > 0, (index + 1) % barrierEvery == 0,
                                        index + 1 < plans.count
                                    {
                                        e.memoryBarrier(scope: .buffers)
                                    }
                                }
                            }
                        )
                    }, passes: 5)
                for (index, arm) in live.enumerated() {
                    report(
                        "    \(pad(arm.function, 24))"
                            + "\(pad(fmt(best[index] * 1e3, 3) + " ms", 12))"
                            + "\(pad(fmt(gbps(stepBytes, best[index])) + " GB/s", 14))"
                            + (index == 0 ? "" : fmt(best[0] / best[index], 3) + "x"))
                }
            }
        }
        raceStep(MLXArms.all, bits: 4)

        // -------------------------------------------------------- eight bits
        report("")
        report("== the same checkpoint's shapes at eight bits ==")
        report("  No MLX 8-bit model is in the default set, so this is the only place the")
        report("  four-row geometry `GEMV_MLX_KERNEL` also gave `gemv_mlx8` is measured.")
        let eightCheck: MLXPlan = (checkRows, checkColumns, 0, 0, 0)
        _ = timeGPU(runs: 1, warm: 0) { e in
            encodeMLX(
                MLXArms.eightBit[0], eightCheck, into: e, output: reference,
                activationAt: rough, bits: 8)
        }
        let want8 = Array(
            UnsafeBufferPointer(
                start: reference.contents().bindMemory(to: Float.self, capacity: checkRows),
                count: checkRows))
        for arm in MLXArms.eightBit.dropFirst() {
            _ = timeGPU(runs: 1, warm: 0) { e in
                encodeMLX(arm, eightCheck, into: e, output: outputs, activationAt: rough, bits: 8)
            }
            let got = outputs.contents().bindMemory(to: Float.self, capacity: checkRows)
            let bits = (0 ..< checkRows).count { got[$0].bitPattern != want8[$0].bitPattern }
            if bits > 0 { rejected.insert(arm.function) }
            report(
                "  \(pad(arm.function, 24)) \(bits)/\(checkRows) bits differ"
                    + (bits == 0 ? "  ok" : "  MISMATCH"))
        }
        raceStep(MLXArms.eightBit, bits: 8)
    }

    // ============================== 6b. why the MLX 4-bit dispatch costs what it does
    //
    // The `mlx` mode races MLX arms against MLX arms, so it can name a winner and
    // cannot say whether the winner is at its shape's roof. This mode adds the
    // two things that decide that:
    //
    //   * **a bare read at the same grid over the same bytes**, built up one load
    //     stream at a time, so the gap between the shipping kernel and its own
    //     bound is visible and attributable;
    //   * **the same dispatch replicated**, at distinct cold offsets, with no
    //     barriers — which is what a region *group* is. One dispatch alone in a
    //     command buffer is measured against the command buffer's own floor, and
    //     at 0.45 MB that floor is most of the number.
    if wants("why") {
        let model = mlxQwen25()
        let groupSize = model.groupSize
        let windows = Int(ProcessInfo.processInfo.environment["GPUROOF_WINDOWS"] ?? "") ?? 5

        // The interleaved packing needs a buffer of its own. 192 MB holds the
        // head at one copy and every other shape at the replication cap.
        let fusedBytes = 192 * 1_048_576
        guard let fused = device.makeBuffer(length: fusedBytes, options: .storageModeShared)
        else {
            report("fused allocation failed")
            exit(1)
        }

        /// Rewrites `count` copies of one shape's three planes into the fused
        /// buffer, group header first.
        ///
        /// - Complexity: O(*copies* · *rows* · *columns*).
        func fill(rows: Int, columns: Int, copies: Int) -> Int {
            let stride = Diagnosis.fusedRowStride(columns: columns, groupSize: groupSize)
            let groups = columns / groupSize
            let packedPerGroup = groupSize / 2
            let source = weights.contents().assumingMemoryBound(to: UInt8.self)
            let scaleSource = scalePlane.contents().assumingMemoryBound(to: UInt8.self)
            let biasSource = biasPlane.contents().assumingMemoryBound(to: UInt8.self)
            let destination = fused.contents().assumingMemoryBound(to: UInt8.self)
            for copy in 0 ..< copies {
                let at = copy * rows * stride
                for row in 0 ..< rows {
                    let out = at + row * stride
                    let packedRow = row * (columns / 2)
                    let planeRow = row * groups * 2
                    for g in 0 ..< groups {
                        let header = out + g * (packedPerGroup + 4)
                        unsafe destination[header] = scaleSource[planeRow + g * 2]
                        unsafe destination[header + 1] = scaleSource[planeRow + g * 2 + 1]
                        unsafe destination[header + 2] = biasSource[planeRow + g * 2]
                        unsafe destination[header + 3] = biasSource[planeRow + g * 2 + 1]
                        for byte in 0 ..< packedPerGroup {
                            unsafe destination[header + 4 + byte] =
                                source[packedRow + g * packedPerGroup + byte]
                        }
                    }
                }
            }
            return stride
        }

        /// One arm's encoder: `copies` dispatches of `function` at ascending
        /// cold offsets, concurrent, no barriers.
        ///
        /// **`seat` is not decoration.** ``raceArms`` interleaves arms so that
        /// each meets the same window of the machine, and if every arm reads the
        /// same offset then each one finds the previous arm's bytes in the
        /// 8 MB system level cache. Every shape below `gate/up` fits in it whole.
        /// Seating arm `i` at copy `i` makes the read cold for all of them.
        func encode(
            _ function: String, rows: Int, columns: Int, copies: Int, seat: Int, slots: Int,
            rowsPerSimdgroup: Int, simdgroups: Int, bits: Int, fusedRows: Bool
        ) -> (any MTLComputeCommandEncoder) -> Void {
            let stride =
                fusedRows
                ? Diagnosis.fusedRowStride(columns: columns, groupSize: groupSize)
                : columns * bits / 8
            let weightSpan = rows * stride
            let planeSpan = rows * (columns / groupSize) * 2
            var gp = GEMVParams(
                columns: UInt32(columns), rowCount: UInt32(rows), rowStride: UInt32(stride),
                weightOffset: 0, unitsPerRow: UInt32(columns * bits / 8 / 4),
                groupSize: UInt32(groupSize), groupsPerRow: UInt32(columns / groupSize),
                hasResidual: 0)
            let pipe = pipeline(function)
            let buffer = fusedRows ? fused : weights
            let grid = MTLSize(
                width: (rows + rowsPerSimdgroup * simdgroups - 1)
                    / (rowsPerSimdgroup * simdgroups), height: 1, depth: 1)
            let width = MTLSize(width: simdgroups * 32, height: 1, depth: 1)
            return { e in
                e.setComputePipelineState(pipe)
                e.setBuffer(activation, offset: 0, index: 1)
                e.setBuffer(outputs, offset: 0, index: 2)
                e.setBytes(&gp, length: MemoryLayout<GEMVParams>.stride, index: 3)
                e.setBuffer(activation, offset: 0, index: 6)
                for copy in 0 ..< copies {
                    let slot = (seat + copy) % slots
                    e.setBuffer(buffer, offset: slot * weightSpan, index: 0)
                    e.setBuffer(scalePlane, offset: slot * planeSpan, index: 4)
                    e.setBuffer(biasPlane, offset: slot * planeSpan, index: 5)
                    e.dispatchThreadgroups(grid, threadsPerThreadgroup: width)
                }
            }
        }

        /// One arm of the ladder: which kernel, at which geometry, over which
        /// bytes, and whether it reads the fused buffer.
        struct Arm {
            let name: String
            let rows: Int
            let simdgroups: Int
            /// Bytes one dispatch actually reads of the weight and plane buffers.
            let planes: Bool
            let bits: Int
            let fusedRows: Bool
            let note: String
        }

        report("")
        report("== why: the MLX 4-bit dispatch taken apart, at the region's real shapes ==")
        report("  Every arm at the shipping geometry (4 rows a simdgroup, 8 simdgroups)")
        report("  unless its name says otherwise.")
        report("")
        report("  **`1x` is the number a per-dispatch measurement reports, and it is not a")
        report("  rate.** One dispatch alone in a command buffer is timed against that command")
        report("  buffer's own floor. `Nx` encodes N copies at distinct cold offsets on one")
        report("  concurrent encoder; `marginal` is (t(N) - t(1)) / (N - 1), which is what the")
        report("  N-th dispatch cost, and `floor` is t(1) - marginal, which is what the first")
        report("  one paid for being alone. GB/s is computed on `marginal`, over the bytes")
        report("  that arm reads — never across two packings, because two packings at one")
        report("  shape do not move the same bytes.")
        report("")
        report("  Minima over \(windows) interleaved windows: a single window's spread between")
        report("  two passes of the same arm reaches 1.5x on this machine.")

        let arms: [Arm] = [
            Arm(
                name: "roof_mlx_w", rows: 4, simdgroups: 8, planes: false, bits: 4,
                fusedRows: false, note: "packed plane only, no arithmetic"),
            Arm(
                name: "roof_mlx_wp", rows: 4, simdgroups: 8, planes: true, bits: 4,
                fusedRows: false, note: "+ both planes as uchar pairs"),
            Arm(
                name: "roof_mlx_wpa", rows: 4, simdgroups: 8, planes: true, bits: 4,
                fusedRows: false, note: "+ both planes as half"),
            Arm(
                name: "roof_mlx_wpax", rows: 4, simdgroups: 8, planes: true, bits: 4,
                fusedRows: false, note: "+ the activation"),
            Arm(
                name: "roof_mlx_wpax3", rows: 4, simdgroups: 8, planes: true, bits: 4,
                fusedRows: false, note: "+ the divide replaced by a shift"),
            Arm(
                name: "gemv_mlx4", rows: 4, simdgroups: 8, planes: true, bits: 4,
                fusedRows: false, note: "the shipping kernel"),
            Arm(
                name: "roof_mlx_fused_r4", rows: 4, simdgroups: 8, planes: false, bits: 4,
                fusedRows: true, note: "one interleaved stream, no arithmetic"),
            Arm(
                name: "mlx4_fused_r4", rows: 4, simdgroups: 8, planes: false, bits: 4,
                fusedRows: true, note: "one interleaved stream, decoded"),
            Arm(
                name: "mlx4_fused_r2", rows: 2, simdgroups: 8, planes: false, bits: 4,
                fusedRows: true, note: "the same at two rows"),
            Arm(
                name: "mlx4_fused_r1", rows: 1, simdgroups: 8, planes: false, bits: 4,
                fusedRows: true, note: "the same at one row"),
            Arm(
                name: "mlx4_fused_r8", rows: 8, simdgroups: 8, planes: false, bits: 4,
                fusedRows: true, note: "the same at eight rows")
        ]

        let shapes: [(rows: Int, columns: Int, label: String)] = [
            (896, 896, "q / o"), (128, 896, "k / v"), (4864, 896, "gate / up"),
            (896, 4864, "down"), (151_936, 896, "head")
        ]

        for shape in shapes {
            let planeSpan = shape.rows * (shape.columns / groupSize) * 2
            let mlxSpan = shape.rows * shape.columns / 2
            let fusedSpan =
                shape.rows
                * Diagnosis.fusedRowStride(columns: shape.columns, groupSize: groupSize)
            let streamed = mlxSpan + 2 * planeSpan
            var copies = 32
            copies = Swift.min(copies, 128 * 1_048_576 / mlxSpan)
            copies = Swift.min(copies, fusedBytes / fusedSpan)
            copies = Swift.min(copies, planeBytes / planeSpan)
            copies = Swift.max(copies, 1)
            // Arm `i` is seated at copy `i`, so the interleaved race does not
            // hand each arm the previous one's bytes warm. There are more slots
            // than arms at every shape but the head, which is ten times the
            // system level cache and cannot be warmed anyway.
            let slots = copies
            _ = fill(rows: shape.rows, columns: shape.columns, copies: copies)

            // The correctness gate for the interleaved packing, before any of its
            // timings are believed: the fused kernel against the shipping one,
            // bit for bit, on the full-mantissa region of the activation.
            let rough = roughAt * MemoryLayout<Float>.stride
            var differing = -1
            if shape.rows <= 8192 {
                _ = timeGPU(runs: 1, warm: 0) { e in
                    var gp = GEMVParams(
                        columns: UInt32(shape.columns), rowCount: UInt32(shape.rows),
                        rowStride: UInt32(shape.columns / 2), weightOffset: 0,
                        unitsPerRow: UInt32(shape.columns / 8), groupSize: UInt32(groupSize),
                        groupsPerRow: UInt32(shape.columns / groupSize), hasResidual: 0)
                    e.setComputePipelineState(pipeline("gemv_mlx4"))
                    e.setBuffer(weights, offset: 0, index: 0)
                    e.setBuffer(activation, offset: rough, index: 1)
                    e.setBuffer(reference, offset: 0, index: 2)
                    e.setBytes(&gp, length: MemoryLayout<GEMVParams>.stride, index: 3)
                    e.setBuffer(scalePlane, offset: 0, index: 4)
                    e.setBuffer(biasPlane, offset: 0, index: 5)
                    e.setBuffer(activation, offset: rough, index: 6)
                    e.dispatchThreadgroups(
                        MTLSize(width: (shape.rows + 31) / 32, height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                }
                let want = Array(
                    UnsafeBufferPointer(
                        start: reference.contents()
                            .bindMemory(
                                to: Float.self, capacity: shape.rows), count: shape.rows))
                _ = timeGPU(runs: 1, warm: 0) { e in
                    var gp = GEMVParams(
                        columns: UInt32(shape.columns), rowCount: UInt32(shape.rows),
                        rowStride: UInt32(
                            Diagnosis.fusedRowStride(
                                columns: shape.columns, groupSize: groupSize)),
                        weightOffset: 0, unitsPerRow: UInt32(shape.columns / 8),
                        groupSize: UInt32(groupSize),
                        groupsPerRow: UInt32(shape.columns / groupSize), hasResidual: 0)
                    e.setComputePipelineState(pipeline("mlx4_fused_r4"))
                    e.setBuffer(fused, offset: 0, index: 0)
                    e.setBuffer(activation, offset: rough, index: 1)
                    e.setBuffer(outputs, offset: 0, index: 2)
                    e.setBytes(&gp, length: MemoryLayout<GEMVParams>.stride, index: 3)
                    e.setBuffer(activation, offset: rough, index: 6)
                    e.dispatchThreadgroups(
                        MTLSize(width: (shape.rows + 31) / 32, height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                }
                let got = outputs.contents().bindMemory(to: Float.self, capacity: shape.rows)
                differing = (0 ..< shape.rows).count { got[$0].bitPattern != want[$0].bitPattern }
            }

            report("")
            report(
                "  --- \(shape.label): \(shape.rows) x \(shape.columns), "
                    + "\(fmt(Double(streamed) / 1e6, 3)) MB streamed, x\(copies)"
                    + (differing >= 0
                        ? "  [mlx4_fused_r4: \(differing)/\(shape.rows) bits differ]" : "") + " ---")
            report(
                "    \(pad("arm", 22))\(pad("1x us", 9))\(pad("Nx us", 10))"
                    + "\(pad("marginal", 11))\(pad("floor", 9))\(pad("GB/s", 8))\(pad("tg", 7))note")

            /// Minima across `windows` interleaved races, so that no arm is
            /// judged on the window it happened to land in.
            func race(copies: Int, passes: Int) -> [Double] {
                var best = [Double](repeating: .infinity, count: arms.count)
                for _ in 0 ..< windows {
                    let pass = raceArms(
                        arms.enumerated()
                            .map { seat, arm in
                                (
                                    name: arm.name,
                                    body: encode(
                                        arm.name, rows: shape.rows, columns: shape.columns,
                                        copies: copies, seat: seat, slots: slots,
                                        rowsPerSimdgroup: arm.rows, simdgroups: arm.simdgroups,
                                        bits: arm.bits, fusedRows: arm.fusedRows)
                                )
                            }, passes: passes)
                    for i in 0 ..< arms.count { best[i] = Swift.min(best[i], pass[i]) }
                }
                return best
            }

            let one = race(copies: 1, passes: 7)
            let many = copies > 1 ? race(copies: copies, passes: 3) : one
            for (index, arm) in arms.enumerated() {
                // Each arm is charged only for the bytes it reads: the
                // packed-plane arms move `mlxSpan`, the three-stream arms
                // `streamed`, and the fused ones `fusedSpan` — which is
                // `streamed` to the byte.
                let bytes = arm.fusedRows ? fusedSpan : (arm.planes ? streamed : mlxSpan)
                let marginal =
                    copies > 1
                    ? (many[index] - one[index]) / Double(copies - 1)
                    : many[index]
                let grid =
                    (shape.rows + arm.rows * arm.simdgroups - 1)
                    / (arm.rows * arm.simdgroups)
                report(
                    "    \(pad(arm.name, 22))\(pad(fmt(one[index] * 1e6, 2), 9))"
                        + "\(pad(fmt(many[index] * 1e6, 1), 10))"
                        + "\(pad(fmt(marginal * 1e6, 2), 11))"
                        + "\(pad(fmt((one[index] - marginal) * 1e6, 2), 9))"
                        + "\(pad(fmt(gbps(bytes, marginal)), 8))\(pad("\(grid)", 7))\(arm.note)")
            }

            // The cross-packing control: `Q8_0` at the same logical shape, its own
            // bytes, its own grid, against a bare read of those same bytes at that
            // same grid. Without it, "MLX 4-bit reaches 22.6 where Q8_0 reaches
            // 44.7" compares two rates over two different byte counts.
            let q8Stride = shape.columns / 32 * 34
            let q8Span = shape.rows * q8Stride
            guard q8Span * copies <= maxBytes else { continue }
            var q8p = GEMVParams(
                columns: UInt32(shape.columns), rowCount: UInt32(shape.rows),
                rowStride: UInt32(q8Stride), weightOffset: 0,
                unitsPerRow: UInt32(q8Stride / 4), groupSize: 32,
                groupsPerRow: UInt32(shape.columns / 32), hasResidual: 0)
            let q8Slots = Swift.max(Swift.min(copies, maxBytes / q8Span), 1)
            func q8Arm(_ function: String, copies: Int, seat: Int)
                -> (any MTLComputeCommandEncoder) -> Void
            {
                let pipe = pipeline(function)
                let grid = MTLSize(width: (shape.rows + 7) / 8, height: 1, depth: 1)
                return { e in
                    e.setComputePipelineState(pipe)
                    e.setBuffer(activation, offset: 0, index: 1)
                    e.setBuffer(outputs, offset: 0, index: 2)
                    e.setBytes(&q8p, length: MemoryLayout<GEMVParams>.stride, index: 3)
                    e.setBuffer(activation, offset: 0, index: 6)
                    for copy in 0 ..< copies {
                        e.setBuffer(weights, offset: (seat + copy) % q8Slots * q8Span, index: 0)
                        e.dispatchThreadgroups(
                            grid,
                            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                    }
                }
            }
            let q8Names = ["roof_rows_r1", "gemv_q8_0"]
            func q8Race(copies: Int, passes: Int) -> [Double] {
                var best = [Double](repeating: .infinity, count: q8Names.count)
                for _ in 0 ..< windows {
                    let pass = raceArms(
                        q8Names.enumerated()
                            .map { seat, name in
                                (name, q8Arm(name, copies: copies, seat: seat))
                            }, passes: passes)
                    for i in 0 ..< q8Names.count { best[i] = Swift.min(best[i], pass[i]) }
                }
                return best
            }
            let q8One = q8Race(copies: 1, passes: 7)
            let q8Many = q8Slots > 1 ? q8Race(copies: q8Slots, passes: 3) : q8One
            for (index, name) in q8Names.enumerated() {
                let marginal =
                    q8Slots > 1
                    ? (q8Many[index] - q8One[index]) / Double(q8Slots - 1)
                    : q8Many[index]
                report(
                    "    \(pad(name + " [Q8_0]", 22))"
                        + "\(pad(fmt(q8One[index] * 1e6, 2), 9))"
                        + "\(pad(fmt(q8Many[index] * 1e6, 1), 10))"
                        + "\(pad(fmt(marginal * 1e6, 2), 11))"
                        + "\(pad(fmt((q8One[index] - marginal) * 1e6, 2), 9))"
                        + "\(pad(fmt(gbps(q8Span, marginal)), 8))"
                        + "\(pad("\((shape.rows + 7) / 8)", 7))"
                        + "\(fmt(Double(q8Span) / 1e6, 3)) MB, one stream")
            }
        }

        // ------------------------------ the projections, at the region's grouping
        //
        // Per-dispatch minima are added up here rather than left to the reader,
        // and then the same 169 dispatches are encoded *as the region encodes
        // them* — which is not "all concurrent" and not "a barrier between every
        // pair". A block's projections sit in four epochs: `q k v` together, then
        // `o`, then `gate up`, then `down`; the head is alone at the end. That is
        // the only arrangement whose total can be subtracted from the engine's
        // measured decode step to say what is *not* projections.
        report("")
        report("== the MLX checkpoint's projections, at the region's own grouping ==")
        let step = model.dispatches
        let stepBytes = model.streamedBytes
        report("  \(step.count) projections, \(fmt(Double(stepBytes) / 1e6)) MB with both planes.")

        /// Encodes one decode step's projections, barriered as `epochs` says.
        ///
        /// `epochs` is a list of dispatch counts: a barrier follows each run.
        func encodeStep(_ epochs: [Int]) -> (any MTLComputeCommandEncoder) -> Void {
            var params: [GEMVParams] = []
            var grids: [MTLSize] = []
            var weightAt: [Int] = []
            var planeAt: [Int] = []
            var weightCursor = 0
            var planeCursor = 0
            for projection in step {
                let stride = projection.columns / 2
                let w = projection.rows * stride
                let g = projection.rows * projection.groups(groupSize) * 2
                if weightCursor + w > maxBytes { weightCursor = 0 }
                if planeCursor + g > planeBytes { planeCursor = 0 }
                params.append(
                    GEMVParams(
                        columns: UInt32(projection.columns), rowCount: UInt32(projection.rows),
                        rowStride: UInt32(stride), weightOffset: 0,
                        unitsPerRow: UInt32(stride / 4), groupSize: UInt32(groupSize),
                        groupsPerRow: UInt32(projection.columns / groupSize), hasResidual: 0))
                grids.append(MTLSize(width: (projection.rows + 31) / 32, height: 1, depth: 1))
                weightAt.append(weightCursor)
                planeAt.append(planeCursor)
                weightCursor += w
                planeCursor += g
            }
            let pipe = pipeline("gemv_mlx4")
            let width = MTLSize(width: 256, height: 1, depth: 1)
            return { e in
                e.setComputePipelineState(pipe)
                e.setBuffer(activation, offset: 0, index: 1)
                e.setBuffer(outputs, offset: 0, index: 2)
                e.setBuffer(activation, offset: 0, index: 6)
                var index = 0
                var epoch = 0
                while index < params.count {
                    let run =
                        epochs.isEmpty
                        ? params.count : epochs[Swift.min(epoch, epochs.count - 1)]
                    for _ in 0 ..< run where index < params.count {
                        e.setBuffer(weights, offset: weightAt[index], index: 0)
                        e.setBuffer(scalePlane, offset: planeAt[index], index: 4)
                        e.setBuffer(biasPlane, offset: planeAt[index], index: 5)
                        e.setBytes(
                            &params[index], length: MemoryLayout<GEMVParams>.stride, index: 3)
                        e.dispatchThreadgroups(grids[index], threadsPerThreadgroup: width)
                        index += 1
                    }
                    epoch += 1
                    if index < params.count { e.memoryBarrier(scope: .buffers) }
                }
            }
        }

        // `q k v | o | gate up | down` repeated, then the head alone.
        let region = Array(repeating: [3, 1, 2, 1], count: model.layers).flatMap { $0 } + [1]
        let stepArms: [(name: String, epochs: [Int])] = [
            ("all concurrent", []),
            ("region grouping", region),
            ("a barrier each", Array(repeating: 1, count: step.count))
        ]
        var stepBest = [Double](repeating: .infinity, count: stepArms.count)
        for _ in 0 ..< windows {
            let pass = raceArms(
                stepArms.map { ($0.name, encodeStep($0.epochs)) }, passes: 3)
            for i in 0 ..< stepArms.count { stepBest[i] = Swift.min(stepBest[i], pass[i]) }
        }
        for (index, arm) in stepArms.enumerated() {
            let barriers =
                arm.epochs.isEmpty
                ? 0 : Swift.max(arm.epochs.count - 1, 0)
            report(
                "  \(pad(arm.name, 20))\(pad(fmt(stepBest[index] * 1e3, 3) + " ms", 11))"
                    + "\(pad(fmt(gbps(stepBytes, stepBest[index])) + " GB/s", 14))"
                    + "\(pad("\(barriers) barriers", 15))"
                    + (index == 0 ? "" : "+\(fmt((stepBest[index] - stepBest[0]) * 1e3, 3)) ms"))
        }
    }

    // ================================================ 5. the bubble, per barrier
    //
    // **`MTLCounterSampleBuffer` cannot answer this on an M1.**
    // `supportsCounterSampling(.atStageBoundary)` returns `true` and the device
    // hands out a `timestamp` sample buffer, and then
    // `sampleCounters(sampleBuffer:sampleIndex:barrier:)` trips an assertion
    // inside the driver:
    //
    //     -[AGXG13GFamilyComputeContext sampleCountersInBuffer:atSampleIndex:
    //     withBarrier:]: failed assertion `MTLComputeCommandEncoder:
    //     sampleCountersInBuffer:atSampleIndex:withBarrier not supported on
    //     this device'
    //
    // So there are no per-dispatch GPU timestamps to be had here. What follows
    // measures the same quantity without them, and arguably better: the same
    // dispatches over the same bytes at the same grids, encoded once with a
    // barrier between every pair and once with none. Sampling perturbs; this
    // does not, and the difference *is* the serialisation.
    if wants("bubble") {
        report("")
        report("== the bubble: identical work, barriers on and off ==")
        report("  model                     n-1 bars  concurrent  barriered   bubble   us/barrier")
        for model in models {
            let bytes = model.streamedBytes
            guard bytes <= maxBytes else { continue }
            for (label, roofOnly) in [("bare read", true), ("real GEMV", false)] {
                let free = decodeSweep(
                    model, kernelFor: { shipping[$0.packing.name]! },
                    barrierEvery: 0, roofOnly: roofOnly)
                let barred = decodeSweep(
                    model, kernelFor: { shipping[$0.packing.name]! },
                    barrierEvery: 1, roofOnly: roofOnly)
                let barriers = Double(free.launches - 1)
                report(
                    "  \(pad("\(model.name) \(label)", 25)) \(pad("\(free.launches - 1)", 10))"
                        + "\(pad(fmt(free.seconds * 1e3, 3) + " ms", 12))"
                        + "\(pad(fmt(barred.seconds * 1e3, 3) + " ms", 12))"
                        + "\(pad(fmt((1 - free.seconds / barred.seconds) * 100) + "%", 9))"
                        + fmt((barred.seconds - free.seconds) * 1e6 / barriers, 2))
            }
        }
    }

    // ------------------------------------------------- variant correctness
    if wants("check") {
        report("")
        report("== variant correctness against the shipping kernel ==")
        let rows = 512
        let columns = 1536
        func evaluate(_ function: String, _ kernel: Kernel, into buffer: any MTLBuffer) {
            let stride = kernel.packing.rowStride(k: columns)
            let staged = function.hasSuffix("_staged") ? columns * 4 : 0
            var gp = GEMVParams(
                columns: UInt32(columns), rowCount: UInt32(rows), rowStride: UInt32(stride),
                weightOffset: 0, unitsPerRow: UInt32(kernel.units(k: columns)),
                groupSize: UInt32(kernel.packing.blockElements),
                groupsPerRow: UInt32(columns / kernel.packing.blockElements), hasResidual: 0,
                hasGain: 1, epsilon: 1e-5)
            _ = timeGPU(runs: 1, warm: 0) { e in
                e.setComputePipelineState(pipeline(function))
                e.setBuffer(weights, offset: 0, index: 0)
                e.setBuffer(activation, offset: 0, index: 1)
                e.setBuffer(buffer, offset: 0, index: 2)
                e.setBytes(&gp, length: MemoryLayout<GEMVParams>.stride, index: 3)
                e.setBuffer(activation, offset: 0, index: 6)
                e.setBuffer(activation, offset: 1 << 20, index: 7)
                if staged > 0 { e.setThreadgroupMemoryLength(staged, index: 0) }
                e.dispatchThreadgroups(
                    MTLSize(width: kernel.threadgroups(rows: rows), height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            }
        }
        let unitsFor: [String: Int] = [
            "gemv_q4_K_wide": 8, "gemv_q4_K_wide_r2": 8, "gemv_q4_K_wide_r4": 8,
            "gemv_q8_0_wide": 2, "gemv_q8_0_wide_r2": 2, "gemv_q8_0_wide_r4": 2,
            "gemv_q5_0_wide": 1, "gemv_q5_0_wide_r2": 1, "gemv_q5_0_wide_r4": 1
        ]
        for (family, functions) in [
            ("Q4_0", ["gemv_q4_0_r2", "gemv_q4_0_r4", "gemv_q4_0_s2", "gemv_q4_0_s4"]),
            (
                "Q5_0",
                [
                    "gemv_q5_0_r2", "gemv_q5_0_r4", "gemv_q5_0_wide", "gemv_q5_0_wide_r4",
                    "gemv_q5_0_s2", "gemv_q5_0_s4"
                ]
            ),
            ("Q5_1", ["gemv_q5_1_r2", "gemv_q5_1_r4", "gemv_q5_1_s2", "gemv_q5_1_s4"]),
            (
                "Q8_0",
                [
                    "gemv_q8_0_r2", "gemv_q8_0_r4", "gemv_q8_0_wide", "gemv_q8_0_wide_r4",
                    "gemv_q8_0_s2", "gemv_q8_0_s4"
                ]
            ),
            (
                "Q4_K",
                [
                    "gemv_q4_K_blk", "gemv_q4_K_pair", "gemv_q4_K_pair_r2",
                    "gemv_q4_K_r2", "gemv_q4_K_r4", "gemv_q4_K_wide", "gemv_q4_K_wide_r4",
                    "gemv_q4_K_s2", "gemv_q4_K_s4"
                ]
            ),
            ("Q5_K", ["gemv_q5_K_r2", "gemv_q5_K_s2", "gemv_q5_K_s4"]),
            (
                "Q6_K",
                [
                    "gemv_q6_K_r2", "gemv_q6_K_r4", "gemv_q6_K_s2", "gemv_q6_K_s4"
                ]
            )
        ] {
            guard let ship = shipping[family] else { continue }
            evaluate(ship.function, ship, into: reference)
            let want = reference.contents().bindMemory(to: Float.self, capacity: rows)
            for function in functions {
                let r =
                    function == "gemv_q4_K_blk"
                    ? 2
                    : (function.hasSuffix("_r2") || function.hasSuffix("_s2"))
                        ? 2
                        : ((function.hasSuffix("_r4") || function.hasSuffix("_s4")) ? 4 : 1)
                let kernel = Kernel(
                    function: function, packing: ship.packing,
                    unitsPerBlock: unitsFor[function] ?? ship.unitsPerBlock, rows: r)
                evaluate(function, kernel, into: outputs)
                let got = outputs.contents().bindMemory(to: Float.self, capacity: rows)
                // Reported against the row's own magnitude AND against the
                // largest row, because the per-row denominator is floored at
                // 1e-3: a dot product that cancels to near zero inflates the
                // relative error without anything being wrong. An indexing
                // fault shows up in `scaled`, which reassociation cannot move.
                var worst = 0.0
                var absolute = 0.0
                var peak = 0.0
                for i in 0 ..< rows {
                    let scale = Swift.max(abs(Double(want[i])), 1e-3)
                    worst = Swift.max(worst, abs(Double(got[i] - want[i])) / scale)
                    absolute = Swift.max(absolute, abs(Double(got[i] - want[i])))
                    peak = Swift.max(peak, abs(Double(want[i])))
                }
                let scaled = absolute / Swift.max(peak, 1e-30)
                report(
                    "  \(pad(function, 24)) relative error \(String(format: "%.3e", worst))"
                        + "  vs peak \(String(format: "%.3e", scaled))"
                        + (worst < 1e-4 || scaled < 1e-5 ? "  ok" : "  MISMATCH"))
            }
        }

        // The staged normalising twin is judged against the *normalising*
        // kernel and at zero tolerance, not against the plain one at 1e-4. Its
        // whole claim is that lifting the application out of the inner loop
        // changes no bit; "close" would be a different claim, and on a project
        // whose gate is byte-identical output against llama.cpp it would be the
        // wrong one.
        report("")
        report("== the staged normalising twin, against the shipping twin, exactly ==")
        // Q8_0 is absent on purpose and its absence is the engine's, not this
        // list's: ``MetalKernel/stagedNormalising`` gives a staged twin to seven
        // packings and not to Q8_0, and naming it here made `check` exit(1) on a
        // missing kernel before it reached the K-quants below it.
        for family in ["Q4_0", "Q5_0", "Q5_1", "Q4_K", "Q5_K", "Q6_K"] {
            guard let ship = shipping[family] else { continue }
            evaluate(ship.function + "_norm", ship, into: reference)
            let want = reference.contents().bindMemory(to: Float.self, capacity: rows)
            let expected = Array(UnsafeBufferPointer(start: want, count: rows))
            evaluate(ship.function + "_norm_staged", ship, into: outputs)
            let got = outputs.contents().bindMemory(to: Float.self, capacity: rows)
            let differing = (0 ..< rows).filter { got[$0].bitPattern != expected[$0].bitPattern }
            report(
                "  \(pad(ship.function + "_norm_staged", 24)) "
                    + "\(differing.count) of \(rows) rows differ in any bit"
                    + (differing.isEmpty ? "  ok" : "  MISMATCH"))
        }
    }
}

run()

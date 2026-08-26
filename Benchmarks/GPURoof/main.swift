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
// Modes: `roof`, `decode`, `wide`, `variants`, `bubble`, `check`. No argument
// runs all of them.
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
// pay a quarter of their time to unpack. **Q4_K and Q6_K pay two thirds**, and
// the reason is load issue rather than arithmetic: the shipping unit is four
// packed bytes, so a K-quant lane re-derives the super-block's scale pair — six
// byte loads and two unaligned fp16 loads — for every four bytes of weight it
// reads. Eleven load instructions per four useful bytes, against llama.cpp's
// twelve per sixteen.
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
    "F16": Kernel(function: "gemv_f16", packing: f16, unitsPerBlock: 1, rows: 1),
]

struct RoofParams {
    var unitsPerRow: UInt32
    var rowCount: UInt32
    var rowStride: UInt32
    var pad: UInt32 = 0
}

struct GEMVParams {
    var columns: UInt32
    var rowCount: UInt32
    var rowStride: UInt32
    var weightOffset: UInt32
    var unitsPerRow: UInt32
    var groupSize: UInt32
    var groupsPerRow: UInt32
    var hasResidual: UInt32
}

func report(_ s: String) { print(s); fflush(stdout) }

func pad(_ s: String, _ n: Int) -> String {
    s.count >= n ? s : s + String(repeating: " ", count: n - s.count)
}

func fmt(_ v: Double, _ places: Int = 1) -> String { String(format: "%.\(places)f", v) }

func run() {
    let modes = Set(CommandLine.arguments.dropFirst())
    func wants(_ m: String) -> Bool { modes.isEmpty || modes.contains(m) }

    guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
        report("no Metal device"); exit(1)
    }
    report("device: \(device.name)")
    report("counter sampling: stage=\(device.supportsCounterSampling(.atStageBoundary)) "
        + "dispatch=\(device.supportsCounterSampling(.atDispatchBoundary))")

    // ------------------------------------------------------------- library
    let repoRoot = ProcessInfo.processInfo.environment["BASALT_ROOT"]
        ?? "/Users/gc/Public/RP/.claude/worktrees/agent-a8d1fc106f7968b89/basalt"
    let metalDir = repoRoot + "/Sources/BasaltMetal"

    func slurp(_ path: String) -> String {
        guard let s = try? String(contentsOfFile: path, encoding: .utf8) else {
            report("missing \(path)"); exit(1)
        }
        return s
    }

    let decoders = slurp(metalDir + "/QuantisedDecoders.h")
    let quantised = slurp(metalDir + "/Quantised.metal")
        .replacingOccurrences(of: "#include \"QuantisedDecoders.h\"", with: "")
    // `Dense.metal` re-declares `GEMVParams` and `add_residual`; take only the
    // fp16 GEMV out of it.
    let dense = slurp(metalDir + "/Dense.metal")
    let f16Kernel: String
    if let start = dense.range(of: "kernel void gemv_f16("),
        let end = dense.range(of: "kernel void gemv_f32(") {
        f16Kernel = String(dense[start.lowerBound..<end.lowerBound])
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
            source: decoders + "\n" + quantised + "\n" + f16Kernel + "\n" + Variants.source
                + "\n" + roof,
            options: options)
    } catch {
        report("shader compile failed: \(error)"); exit(1)
    }

    var pipelineCache: [String: any MTLComputePipelineState] = [:]
    func pipeline(_ name: String) -> any MTLComputePipelineState {
        if let p = pipelineCache[name] { return p }
        guard let f = library.makeFunction(name: name) else { report("no kernel \(name)"); exit(1) }
        guard let p = try? device.makeComputePipelineState(function: f) else {
            report("pipeline failed for \(name)"); exit(1)
        }
        pipelineCache[name] = p
        return p
    }

    // ------------------------------------------------------------- buffers
    let maxBytes = 640 * 1_048_576
    guard let weights = device.makeBuffer(length: maxBytes, options: .storageModeShared),
        let outputs = device.makeBuffer(length: 8 * 1_048_576, options: .storageModeShared),
        let reference = device.makeBuffer(length: 8 * 1_048_576, options: .storageModeShared),
        let activation = device.makeBuffer(length: 64 * 1_048_576, options: .storageModeShared)
    else { report("allocation failed"); exit(1) }

    let wp = weights.contents().bindMemory(to: UInt32.self, capacity: maxBytes / 4)
    var seed: UInt32 = 0x1234_5678
    for i in 0..<(maxBytes / 4) {
        seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5
        wp[i] = (seed & 0x0FFF_0FFF) | 0x3000_3000
    }
    let ap = activation.contents().bindMemory(to: Float.self, capacity: 16 * 1_048_576)
    for i in 0..<(16 * 1_048_576) { ap[i] = Float(i % 17) * 0.031_25 - 0.25 }

    // ------------------------------------------------------------- timing
    func timeGPU(runs: Int = 9, warm: Int = 3,
                 _ body: (any MTLComputeCommandEncoder) -> Void) -> Double {
        var samples: [Double] = []
        for i in 0..<(runs + warm) {
            guard let cb = queue.makeCommandBufferWithUnretainedReferences(),
                let e = cb.makeComputeCommandEncoder(dispatchType: .concurrent)
            else { report("no encoder"); exit(1) }
            body(e)
            e.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
            if let err = cb.error { report("submission failed: \(err)"); exit(1) }
            if i >= warm { samples.append(cb.gpuEndTime - cb.gpuStartTime) }
        }
        samples.sort()
        return samples[samples.count / 2]
    }

    func gbps(_ bytes: Int, _ seconds: Double) -> Double { Double(bytes) / seconds / 1e9 }

    let pRowsU4 = pipeline("roof_rows_u4")
    let pRowsU16 = pipeline("roof_rows_u16")
    let pEmpty = pipeline("roof_empty")

    // =================================================== 1. roofs and launches
    if wants("roof") {
        func roofRows(_ pipe: any MTLComputePipelineState, rowCount: Int, unitsPerRow: Int,
                      unitBytes: Int, label: String, repeats: Int = 1) {
            let stride = unitsPerRow * unitBytes
            let bytes = rowCount * stride
            guard bytes <= maxBytes else { report("\(label): too big"); return }
            var p = RoofParams(unitsPerRow: UInt32(unitsPerRow), rowCount: UInt32(rowCount),
                               rowStride: UInt32(stride))
            let groups = MTLSize(width: (rowCount + 7) / 8, height: 1, depth: 1)
            let tg = MTLSize(width: 256, height: 1, depth: 1)
            let t = timeGPU { e in
                e.setComputePipelineState(pipe)
                e.setBuffer(weights, offset: 0, index: 0)
                e.setBuffer(outputs, offset: 0, index: 1)
                e.setBytes(&p, length: MemoryLayout<RoofParams>.stride, index: 2)
                for _ in 0..<repeats { e.dispatchThreadgroups(groups, threadsPerThreadgroup: tg) }
            }
            report("  \(pad(label, 26)) \(pad(fmt(Double(bytes) / 1e6) + " MB", 11))"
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
                e.dispatchThreadgroups(MTLSize(width: threads / 256, height: 1, depth: 1),
                                       threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            }
            report("  \(pad("\(label) threads=\(threads)", 26)) "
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

        report("")
        report("== launch and barrier pricing (empty kernel) ==")
        func priceLaunches(_ count: Int, barriers: Bool) -> Double {
            timeGPU { e in
                e.setComputePipelineState(pEmpty)
                e.setBuffer(outputs, offset: 0, index: 1)
                for i in 0..<count {
                    e.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                           threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                    if barriers, i + 1 < count { e.memoryBarrier(scope: .buffers) }
                }
            }
        }
        for n in [1, 64, 256, 422] {
            let plain = priceLaunches(n, barriers: false)
            let barred = priceLaunches(n, barriers: true)
            report("  \(pad("\(n) dispatches", 26)) concurrent \(fmt(plain * 1e3, 4)) ms "
                + "(\(fmt(plain * 1e6 / Double(n), 3)) us each)   barriered \(fmt(barred * 1e3, 4)) ms "
                + "(\(fmt(barred * 1e6 / Double(n), 3)) us each)")
        }
    }

    // ============================================ 2. a decode step, byte for byte
    /// Encodes one model's projections at fresh offsets and reports GB/s.
    ///
    /// `barrierEvery` of 1 puts a barrier between every dispatch; 0 puts none.
    func decodeSweep(_ model: ModelShape, kernelFor: (Packing) -> Kernel,
                     barrierEvery: Int, roofOnly: Bool) -> (seconds: Double, bytes: Int, launches: Int) {
        var plans: [(kernel: Kernel, rows: Int, columns: Int, offset: Int, bytes: Int)] = []
        var offset = 0
        for projection in model.dispatches {
            let kernel = kernelFor(projection.packing)
            let stride = projection.packing.rowStride(k: projection.columns)
            let bytes = projection.rows * stride
            if offset + bytes > maxBytes { offset = 0 }
            plans.append((kernel, projection.rows, projection.columns, offset, bytes))
            offset += bytes
        }
        let total = plans.reduce(0) { $0 + $1.bytes }
        let t = timeGPU(runs: 5, warm: 2) { e in
            for (index, plan) in plans.enumerated() {
                let stride = plan.kernel.packing.rowStride(k: plan.columns)
                if roofOnly {
                    var rp = RoofParams(unitsPerRow: UInt32(stride / 4), rowCount: UInt32(plan.rows),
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
        return (t, total, plans.count)
    }

    let models: [ModelShape] = [
        smolLM2(q4_0, head: q8_0),
        smolLM2(q5_0, head: q8_0),  // what "Q4_K_M" is mostly made of
        smolLM2(q4_K, head: q8_0),
        smolLM2(q6_K, head: q8_0),
        smolLM2(q8_0, head: q8_0),
        smolLM2(f16, head: f16),
        qwen25(q8_0),
    ]

    if wants("decode") {
        report("")
        report("== a decode step's GEMVs, cold weights, real kernels ==")
        report("  model                     launches  MB     roof-noBar  roof-Bar  gemv-noBar  gemv-Bar")
        for model in models {
            let bytes = model.streamedBytes
            guard bytes <= maxBytes else { report("  \(model.name): \(bytes / 1_048_576) MiB too big"); continue }
            let roofFree = decodeSweep(model, kernelFor: { shipping[$0.name]! }, barrierEvery: 0, roofOnly: true)
            let roofBar = decodeSweep(model, kernelFor: { shipping[$0.name]! }, barrierEvery: 1, roofOnly: true)
            let gemvFree = decodeSweep(model, kernelFor: { shipping[$0.name]! }, barrierEvery: 0, roofOnly: false)
            let gemvBar = decodeSweep(model, kernelFor: { shipping[$0.name]! }, barrierEvery: 1, roofOnly: false)
            report("  \(pad(model.name, 25)) \(pad("\(roofFree.launches)", 9))"
                + "\(pad(fmt(Double(bytes) / 1e6, 0), 7))"
                + "\(pad(fmt(gbps(bytes, roofFree.seconds)), 12))"
                + "\(pad(fmt(gbps(bytes, roofBar.seconds)), 10))"
                + "\(pad(fmt(gbps(bytes, gemvFree.seconds)), 12))"
                + fmt(gbps(bytes, gemvBar.seconds)))
        }
    }

    // ================================ 4. the whole model under a wider geometry
    if wants("wide") {
        report("")
        report("== the same decode step with R rows per simdgroup ==")
        report("  model                     R=1 noBar  R=2 noBar  R=4 noBar   R=1 Bar  R=2 Bar  R=4 Bar")
        func widen(_ packing: Packing, _ r: Int) -> Kernel {
            let ship = shipping[packing.name]!
            guard r > 1, packing.name != "F16" else { return ship }
            return Kernel(function: "\(ship.function)_r\(r)", packing: packing,
                          unitsPerBlock: ship.unitsPerBlock, rows: r)
        }
        for model in models {
            let bytes = model.streamedBytes
            guard bytes <= maxBytes else { continue }
            var cells: [String] = []
            for barrierEvery in [0, 1] {
                for r in [1, 2, 4] {
                    // Q5_K ships no four-row variant; fall back to two.
                    let effective = { (p: Packing) in
                        widen(p, p.name == "Q5_K" ? Swift.min(r, 2) : r)
                    }
                    let s = decodeSweep(model, kernelFor: effective, barrierEvery: barrierEvery,
                                        roofOnly: false)
                    cells.append(pad(fmt(gbps(bytes, s.seconds)), r == 4 ? 12 : 11))
                }
            }
            report("  \(pad(model.name, 25)) \(cells.joined())")
        }
    }

    // ============================================== 3. the candidate geometries
    if wants("variants") {
        report("")
        report("== candidate GEMV geometries, cold, one dispatch per shape ==")
        report("  kernel                 shape             MB      tg      ms       GB/s   vs ship")

        func priceKernel(_ kernel: Kernel, rows: Int, columns: Int, label: String,
                         baseline: Double?) -> Double {
            let stride = kernel.packing.rowStride(k: columns)
            let bytes = rows * stride
            var gp = GEMVParams(
                columns: UInt32(columns), rowCount: UInt32(rows), rowStride: UInt32(stride),
                weightOffset: 0, unitsPerRow: UInt32(kernel.units(k: columns)),
                groupSize: UInt32(kernel.packing.blockElements),
                groupsPerRow: UInt32(columns / kernel.packing.blockElements), hasResidual: 0)
            let groups = MTLSize(width: kernel.threadgroups(rows: rows), height: 1, depth: 1)
            let t = timeGPU { e in
                e.setComputePipelineState(pipeline(kernel.function))
                e.setBuffer(weights, offset: 0, index: 0)
                e.setBuffer(activation, offset: 0, index: 1)
                e.setBuffer(outputs, offset: 0, index: 2)
                e.setBytes(&gp, length: MemoryLayout<GEMVParams>.stride, index: 3)
                e.setBuffer(activation, offset: 0, index: 6)
                e.dispatchThreadgroups(groups, threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            }
            let ratio = baseline.map { " \(fmt($0 / t, 3))x" } ?? ""
            report("  \(pad(kernel.function, 22)) \(pad(label, 17)) "
                + "\(pad(fmt(Double(bytes) / 1e6), 7))\(pad("\(groups.width)", 8))"
                + "\(pad(fmt(t * 1e3, 4), 9))\(pad(fmt(gbps(bytes, t)), 7))\(ratio)")
            return t
        }

        // Shapes big enough that nothing survives in the system level cache.
        // The last two have K divisible by 256, which is what a K-quant needs.
        let shapes: [(Int, Int, String)] = [
            (49152, 576, "49152 x 576"),
            (151936, 896, "151936 x 896"),
            (49152, 1536, "49152 x 1536"),
            (24576, 4864, "24576 x 4864"),
        ]
        let families: [(String, [String])] = [
            ("Q4_0", ["gemv_q4_0", "gemv_q4_0_r2", "gemv_q4_0_r4"]),
            ("Q5_0", ["gemv_q5_0", "gemv_q5_0_r2", "gemv_q5_0_r4", "gemv_q5_0_wide",
                      "gemv_q5_0_wide_r2", "gemv_q5_0_wide_r4"]),
            ("Q5_1", ["gemv_q5_1", "gemv_q5_1_r2", "gemv_q5_1_r4"]),
            ("Q8_0", ["gemv_q8_0", "gemv_q8_0_r2", "gemv_q8_0_r4", "gemv_q8_0_wide",
                      "gemv_q8_0_wide_r2", "gemv_q8_0_wide_r4"]),
            ("Q4_K", ["gemv_q4_K", "gemv_q4_K_r2", "gemv_q4_K_r4", "gemv_q4_K_wide",
                      "gemv_q4_K_wide_r2", "gemv_q4_K_wide_r4"]),
            ("Q5_K", ["gemv_q5_K", "gemv_q5_K_r2"]),
            ("Q6_K", ["gemv_q6_K", "gemv_q6_K_r2", "gemv_q6_K_r4"]),
        ]
        let unitsFor: [String: Int] = [
            "gemv_q4_K_wide": 8, "gemv_q4_K_wide_r2": 8, "gemv_q4_K_wide_r4": 8,
            "gemv_q8_0_wide": 2, "gemv_q8_0_wide_r2": 2, "gemv_q8_0_wide_r4": 2,
            "gemv_q5_0_wide": 1, "gemv_q5_0_wide_r2": 1, "gemv_q5_0_wide_r4": 1,
        ]
        for (rows, columns, label) in shapes {
            report("  --- \(label) ---")
            for (family, functions) in families {
                guard let ship = shipping[family] else { continue }
                guard columns % ship.packing.blockElements == 0 else { continue }
                guard rows * ship.packing.rowStride(k: columns) <= maxBytes else { continue }
                var baseline: Double?
                for function in functions {
                    let r = function.hasSuffix("_r2") ? 2 : (function.hasSuffix("_r4") ? 4 : 1)
                    let kernel = Kernel(
                        function: function, packing: ship.packing,
                        unitsPerBlock: unitsFor[function] ?? ship.unitsPerBlock, rows: r)
                    let t = priceKernel(kernel, rows: rows, columns: columns, label: label,
                                        baseline: baseline)
                    if baseline == nil { baseline = t }
                }
            }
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
                let free = decodeSweep(model, kernelFor: { shipping[$0.name]! },
                                       barrierEvery: 0, roofOnly: roofOnly)
                let barred = decodeSweep(model, kernelFor: { shipping[$0.name]! },
                                         barrierEvery: 1, roofOnly: roofOnly)
                let barriers = Double(free.launches - 1)
                report("  \(pad("\(model.name) \(label)", 25)) \(pad("\(free.launches - 1)", 10))"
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
        let rows = 512, columns = 1536
        func evaluate(_ kernel: Kernel, into buffer: any MTLBuffer) {
            let stride = kernel.packing.rowStride(k: columns)
            var gp = GEMVParams(
                columns: UInt32(columns), rowCount: UInt32(rows), rowStride: UInt32(stride),
                weightOffset: 0, unitsPerRow: UInt32(kernel.units(k: columns)),
                groupSize: UInt32(kernel.packing.blockElements),
                groupsPerRow: UInt32(columns / kernel.packing.blockElements), hasResidual: 0)
            _ = timeGPU(runs: 1, warm: 0) { e in
                e.setComputePipelineState(pipeline(kernel.function))
                e.setBuffer(weights, offset: 0, index: 0)
                e.setBuffer(activation, offset: 0, index: 1)
                e.setBuffer(buffer, offset: 0, index: 2)
                e.setBytes(&gp, length: MemoryLayout<GEMVParams>.stride, index: 3)
                e.setBuffer(activation, offset: 0, index: 6)
                e.dispatchThreadgroups(
                    MTLSize(width: kernel.threadgroups(rows: rows), height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            }
        }
        let unitsFor: [String: Int] = [
            "gemv_q4_K_wide": 8, "gemv_q4_K_wide_r2": 8, "gemv_q4_K_wide_r4": 8,
            "gemv_q8_0_wide": 2, "gemv_q8_0_wide_r2": 2, "gemv_q8_0_wide_r4": 2,
            "gemv_q5_0_wide": 1, "gemv_q5_0_wide_r2": 1, "gemv_q5_0_wide_r4": 1,
        ]
        for (family, functions) in [
            ("Q4_0", ["gemv_q4_0_r2", "gemv_q4_0_r4"]),
            ("Q5_0", ["gemv_q5_0_r2", "gemv_q5_0_r4", "gemv_q5_0_wide", "gemv_q5_0_wide_r4"]),
            ("Q5_1", ["gemv_q5_1_r2", "gemv_q5_1_r4"]),
            ("Q8_0", ["gemv_q8_0_r2", "gemv_q8_0_r4", "gemv_q8_0_wide", "gemv_q8_0_wide_r4"]),
            ("Q4_K", ["gemv_q4_K_r2", "gemv_q4_K_r4", "gemv_q4_K_wide", "gemv_q4_K_wide_r4"]),
            ("Q5_K", ["gemv_q5_K_r2"]),
            ("Q6_K", ["gemv_q6_K_r2", "gemv_q6_K_r4"]),
        ] {
            guard let ship = shipping[family] else { continue }
            evaluate(ship, into: reference)
            let want = reference.contents().bindMemory(to: Float.self, capacity: rows)
            for function in functions {
                let r = function.hasSuffix("_r2") ? 2 : (function.hasSuffix("_r4") ? 4 : 1)
                let kernel = Kernel(function: function, packing: ship.packing,
                                    unitsPerBlock: unitsFor[function] ?? ship.unitsPerBlock, rows: r)
                evaluate(kernel, into: outputs)
                let got = outputs.contents().bindMemory(to: Float.self, capacity: rows)
                var worst = 0.0
                for i in 0..<rows {
                    let scale = Swift.max(abs(Double(want[i])), 1e-3)
                    worst = Swift.max(worst, abs(Double(got[i] - want[i])) / scale)
                }
                report("  \(pad(function, 24)) relative error \(String(format: "%.3e", worst))"
                    + (worst < 1e-4 ? "  ok" : "  MISMATCH"))
            }
        }
    }
}

run()

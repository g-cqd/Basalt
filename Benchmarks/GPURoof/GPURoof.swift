// GPU bandwidth-roof and dispatch-bubble probe.
//
// Measures the three things a decode budget rests on:
//   * achievable read bandwidth for a *quantised-weight streaming* access
//     pattern, not a memcpy — the same lane geometry the GEMV uses;
//   * the marginal cost of a dispatch and of a barrier, by holding the bytes
//     fixed and varying how many launches move them;
//   * per-dispatch GPU timestamps through `MTLCounterSampleBuffer`, which give
//     the bubble between consecutive dispatches directly.

import Foundation
import Metal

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

/// One quantisation's block geometry, as `ggml` lays it out.
struct Packing {
    let name: String
    let kernel: String
    let blockElements: Int
    let blockBytes: Int
    /// Decode units one block is divided into.
    let unitsPerBlock: Int

    func rowStride(k: Int) -> Int { k / blockElements * blockBytes }
    func units(k: Int) -> Int { k / blockElements * unitsPerBlock }
}

let packings: [Packing] = [
    Packing(name: "Q4_0", kernel: "gemv_q4_0", blockElements: 32, blockBytes: 18, unitsPerBlock: 4),
    Packing(name: "Q8_0", kernel: "gemv_q8_0", blockElements: 32, blockBytes: 34, unitsPerBlock: 8),
    Packing(name: "Q4_K", kernel: "gemv_q4_K", blockElements: 256, blockBytes: 144, unitsPerBlock: 32),
    Packing(name: "Q5_K", kernel: "gemv_q5_K", blockElements: 256, blockBytes: 176, unitsPerBlock: 32),
    Packing(name: "Q6_K", kernel: "gemv_q6_K", blockElements: 256, blockBytes: 210, unitsPerBlock: 64),
]

func report(_ s: String) { print(s); fflush(stdout) }

func pad(_ s: String, _ n: Int) -> String {
    s.count >= n ? s : s + String(repeating: " ", count: n - s.count)
}

func run() {
    guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
        report("no Metal device"); exit(1)
    }

    report("device: \(device.name)")
    report("counter sampling: stage=\(device.supportsCounterSampling(.atStageBoundary)) "
        + "dispatch=\(device.supportsCounterSampling(.atDispatchBoundary)) "
        + "blit=\(device.supportsCounterSampling(.atBlitBoundary))")
    for set in device.counterSets ?? [] {
        report("counterSet \(set.name): \(set.counters.map(\.name).joined(separator: ", "))")
    }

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

    // Same geometry, 16-byte unit — four times the bytes in flight per lane.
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

    // Flat grid stride over the whole buffer, 16 bytes per thread per step. No
    // row structure, no per-row reduction — the least constrained read this GPU
    // can be asked for, and therefore the honest upper bound.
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
            source: decoders + "\n" + quantised + "\n" + roof, options: options)
    } catch {
        report("shader compile failed: \(error)"); exit(1)
    }

    func pipeline(_ name: String) -> any MTLComputePipelineState {
        guard let f = library.makeFunction(name: name) else { report("no kernel \(name)"); exit(1) }
        guard let p = try? device.makeComputePipelineState(function: f) else {
            report("pipeline failed for \(name)"); exit(1)
        }
        return p
    }

    // ------------------------------------------------------------- buffers
    let maxBytes = 700 * 1_048_576
    guard let weights = device.makeBuffer(length: maxBytes, options: .storageModeShared),
        let outputs = device.makeBuffer(length: 8 * 1_048_576, options: .storageModeShared),
        let activation = device.makeBuffer(length: 64 * 1_048_576, options: .storageModeShared)
    else { report("allocation failed"); exit(1) }

    let wp = weights.contents().bindMemory(to: UInt32.self, capacity: maxBytes / 4)
    var s: UInt32 = 0x1234_5678
    for i in 0..<(maxBytes / 4) {
        s ^= s << 13; s ^= s >> 17; s ^= s << 5
        wp[i] = (s & 0x0FFF_0FFF) | 0x3000_3000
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
    let pFlatU16 = pipeline("roof_flat_u16")
    let pFlatU4 = pipeline("roof_flat_u4")
    let pEmpty = pipeline("roof_empty")

    // ------------------------------------------------------------- roofs
    func roofRows(_ pipe: any MTLComputePipelineState, rowCount: Int, unitsPerRow: Int,
                  unitBytes: Int, label: String, repeats: Int = 1) {
        let stride = unitsPerRow * unitBytes
        let bytes = rowCount * stride
        guard bytes <= maxBytes else { report("\(label): \(bytes) too big"); return }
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
        report("  \(pad(label, 26)) \(pad(String(format: "%.1f MB", Double(bytes) / 1e6), 11))"
            + "tg=\(pad("\(groups.width)", 7))\(pad(String(format: "%.4f ms", t * 1e3 / Double(repeats)), 12))"
            + String(format: "%.1f GB/s", gbps(bytes * repeats, t)))
    }

    func roofFlat(_ pipe: any MTLComputePipelineState, bytes: Int, unitBytes: Int, label: String,
                  threads: Int) {
        var p = RoofParams(unitsPerRow: UInt32(bytes / unitBytes), rowCount: 0, rowStride: 0)
        let tg = MTLSize(width: 256, height: 1, depth: 1)
        let groups = MTLSize(width: threads / 256, height: 1, depth: 1)
        let t = timeGPU { e in
            e.setComputePipelineState(pipe)
            e.setBuffer(weights, offset: 0, index: 0)
            e.setBuffer(outputs, offset: 0, index: 1)
            e.setBytes(&p, length: MemoryLayout<RoofParams>.stride, index: 2)
            e.dispatchThreadgroups(groups, threadsPerThreadgroup: tg)
        }
        report("  \(pad("\(label) threads=\(threads)", 26)) "
            + "\(pad(String(format: "%.1f MB", Double(bytes) / 1e6), 11))"
            + "tg=\(pad("\(groups.width)", 7))\(pad(String(format: "%.4f ms", t * 1e3), 12))"
            + String(format: "%.1f GB/s", gbps(bytes, t)))
    }

    report("")
    report("== uncontested read roof ==")
    for threads in [8192, 32768, 131_072, 262_144] {
        roofFlat(pFlatU16, bytes: 512 * 1_048_576, unitBytes: 16, label: "flat uint4", threads: threads)
    }
    for threads in [32768, 131_072] {
        roofFlat(pFlatU4, bytes: 512 * 1_048_576, unitBytes: 4, label: "flat uint ", threads: threads)
    }
    roofRows(pRowsU16, rowCount: 8192, unitsPerRow: 4096, unitBytes: 16, label: "rows uint4  8192 x 64K")
    roofRows(pRowsU4, rowCount: 8192, unitsPerRow: 16384, unitBytes: 4, label: "rows uchar4 8192 x 64K")
    roofRows(pRowsU4, rowCount: 65536, unitsPerRow: 2048, unitBytes: 4, label: "rows uchar4 64K x 8K")

    // ------------------------------------- roof at the shapes decode asks for
    report("")
    report("== roof at decode shapes (30 back-to-back dispatches, no barrier) ==")
    let shapes: [(Int, Int, String)] = [
        (576, 72, "smol  qkv  576 x 576"),
        (1536, 72, "smol  up  1536 x 576"),
        (576, 192, "smol  down 576 x 1536"),
        (49152, 72, "smol  head 49152x576"),
        (896, 112, "qwen  qkv  896 x 896"),
        (4864, 112, "qwen  up  4864 x 896"),
        (896, 608, "qwen  down 896 x 4864"),
    ]
    for (rows, units, tag) in shapes {
        roofRows(pRowsU4, rowCount: rows, unitsPerRow: units, unitBytes: 4, label: tag, repeats: 30)
    }
    report("")
    report("== same shapes, ONE dispatch each (what a decode step actually does) ==")
    for (rows, units, tag) in shapes {
        roofRows(pRowsU4, rowCount: rows, unitsPerRow: units, unitBytes: 4, label: tag, repeats: 1)
    }

    // ------------------------------------------------------- launch pricing
    report("")
    report("== launch and barrier pricing ==")
    func priceLaunches(_ count: Int, barriers: Bool) -> Double {
        timeGPU { e in
            e.setComputePipelineState(pEmpty)
            e.setBuffer(outputs, offset: 0, index: 1)
            let one = MTLSize(width: 1, height: 1, depth: 1)
            let tg = MTLSize(width: 256, height: 1, depth: 1)
            for i in 0..<count {
                e.dispatchThreadgroups(one, threadsPerThreadgroup: tg)
                if barriers, i + 1 < count { e.memoryBarrier(scope: .buffers) }
            }
        }
    }
    for n in [1, 64, 256, 422] {
        let plain = priceLaunches(n, barriers: false)
        let barred = priceLaunches(n, barriers: true)
        report("  \(pad("\(n) empty dispatches", 26)) "
            + String(format: "concurrent %.4f ms (%.3f us/launch)   with barrier %.4f ms (%.3f us/pair)",
                     plain * 1e3, plain * 1e6 / Double(n), barred * 1e3, barred * 1e6 / Double(n)))
    }

    // A real 8-row-per-threadgroup dispatch, empty of memory work, at the grid
    // sizes decode uses — prices a launch that actually fills the machine.
    report("")
    report("== bytes fixed, launches varied: 96 MB read as N dispatches ==")
    let totalBytes = 96 * 1_048_576
    for splits in [1, 2, 8, 32, 128, 422] {
        let perDispatch = totalBytes / splits
        // Square-ish rows so the grid stays wide: rows chosen to keep 8 rows/TG.
        let unitsPerRow = 72
        let stride = unitsPerRow * 4
        let rows = perDispatch / stride
        guard rows >= 8 else { continue }
        var p = RoofParams(unitsPerRow: UInt32(unitsPerRow), rowCount: UInt32(rows),
                           rowStride: UInt32(stride))
        let groups = MTLSize(width: (rows + 7) / 8, height: 1, depth: 1)
        let tg = MTLSize(width: 256, height: 1, depth: 1)
        for barriers in [false, true] {
            let t = timeGPU { e in
                e.setComputePipelineState(pRowsU4)
                e.setBuffer(outputs, offset: 0, index: 1)
                e.setBytes(&p, length: MemoryLayout<RoofParams>.stride, index: 2)
                for i in 0..<splits {
                    e.setBuffer(weights, offset: i * perDispatch, index: 0)
                    e.dispatchThreadgroups(groups, threadsPerThreadgroup: tg)
                    if barriers, i + 1 < splits { e.memoryBarrier(scope: .buffers) }
                }
            }
            report("  \(pad("\(splits) x \(rows) rows", 26)) \(barriers ? "barriers " : "concurrent")"
                + String(format: "  %.4f ms  %.1f GB/s", t * 1e3, gbps(rows * stride * splits, t)))
        }
    }

    // ------------------------------------------------------- the real kernel
    report("")
    report("== the engine's own GEMV kernels, one dispatch per shape ==")
    report("  quant  shape                bytes      tg     ms        GB/s   roof%")
    let realShapes: [(Int, Int, String)] = [
        (576, 576, "smol qkv"),
        (1536, 576, "smol up"),
        (576, 1536, "smol down"),
        (49152, 576, "smol head"),
        (896, 896, "qwen qkv"),
        (4864, 896, "qwen up"),
        (896, 4864, "qwen down"),
        (151936, 896, "qwen head"),
    ]
    for packing in packings {
        for (n, k, tag) in realShapes {
            guard k % packing.blockElements == 0 else { continue }
            let stride = packing.rowStride(k: k)
            let bytes = n * stride
            guard bytes <= maxBytes else { continue }
            var p = GEMVParams(
                columns: UInt32(k), rowCount: UInt32(n), rowStride: UInt32(stride),
                weightOffset: 0, unitsPerRow: UInt32(packing.units(k: k)),
                groupSize: UInt32(packing.blockElements),
                groupsPerRow: UInt32(k / packing.blockElements), hasResidual: 0)
            let pipe = pipeline(packing.kernel)
            let groups = MTLSize(width: (n + 7) / 8, height: 1, depth: 1)
            let tg = MTLSize(width: 256, height: 1, depth: 1)
            let t = timeGPU { e in
                e.setComputePipelineState(pipe)
                e.setBuffer(weights, offset: 0, index: 0)
                e.setBuffer(activation, offset: 0, index: 1)
                e.setBuffer(outputs, offset: 0, index: 2)
                e.setBytes(&p, length: MemoryLayout<GEMVParams>.stride, index: 3)
                e.setBuffer(activation, offset: 0, index: 6)
                e.dispatchThreadgroups(groups, threadsPerThreadgroup: tg)
            }
            // Roof for the same bytes at the same grid.
            var rp = RoofParams(unitsPerRow: UInt32(stride / 4), rowCount: UInt32(n),
                                rowStride: UInt32(stride))
            let rt = timeGPU { e in
                e.setComputePipelineState(pRowsU4)
                e.setBuffer(weights, offset: 0, index: 0)
                e.setBuffer(outputs, offset: 0, index: 1)
                e.setBytes(&rp, length: MemoryLayout<RoofParams>.stride, index: 2)
                e.dispatchThreadgroups(groups, threadsPerThreadgroup: tg)
            }
            report("  \(pad(packing.name, 6)) \(pad("\(tag) \(n)x\(k)", 20)) "
                + "\(pad(String(format: "%.1f MB", Double(bytes) / 1e6), 10))"
                + "\(pad("\(groups.width)", 7))"
                + String(format: "%-9.4f %6.1f  %5.1f%%", t * 1e3, gbps(bytes, t),
                         100 * (rt / t)))
        }
    }

    report("")
    report("pipeline occupancy: gemv_q4_K maxTotalThreads="
        + "\(pipeline("gemv_q4_K").maxTotalThreadsPerThreadgroup)"
        + " execWidth=\(pipeline("gemv_q4_K").threadExecutionWidth)"
        + " staticTGMem=\(pipeline("gemv_q4_K").staticThreadgroupMemoryLength)")
    report("pipeline occupancy: roof_rows_u4 maxTotalThreads="
        + "\(pRowsU4.maxTotalThreadsPerThreadgroup)")
    _ = pFlatU16
    _ = pRowsU16
}

run()

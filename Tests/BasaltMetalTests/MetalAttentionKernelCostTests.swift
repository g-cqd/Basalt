import BasaltCore
import Foundation
import Metal
import Testing

@testable import BasaltMetal

/// What the two halves of the split reduction cost *separately*, at a decode
/// step's shape.
///
/// ``MetalDecodeAttributionTests`` prices the `.attention` category by ablating
/// it out of a compiled region. That is the honest end-to-end number, but it
/// cannot separate the split from the combine — both steps carry the same
/// category and the probe omits by category — and it cannot compare two
/// arrangements of the same kernel at all. This drives the two kernels directly:
/// a cache the size of the real one, at the grid the graph would hand them, one
/// dispatch per layer with the barrier between layers the encoder would impose.
/// No model, no weights, no graph.
///
/// ### Two things this exists to keep straight
///
/// **Bandwidth is quoted two ways, and neither of them turned out to be the
/// diagnosis.** Nine query heads share three key/value heads, and each query
/// head's threadgroup reads its group's plane for itself — so the reduction
/// *requests* three times the bytes the cache holds. `unique` divides by what
/// is resident; `requested` divides by what the kernel asked for; the split has
/// been called the worst kernel in the engine on the first (22% of the
/// 62.4 GB/s roof) and nearly acquitted on the second (51 GB/s, 82%). The
/// traffic census then measured what actually reaches DRAM: **18.1 MB, not the
/// 55 requested — the cache absorbs the grouped-query re-read**, so the kernel
/// was at 21% of roof on the bytes it truly moved and was never
/// bandwidth-limited in either direction. It was latency-bound on a serial
/// chain — a threadgroup-memory accumulator, two `exp`s and a `simd_sum` per
/// cached position — which is what `attention_split2_*` removes;
/// ``MetalRegisteredSplitTests`` prices the two against each other in one
/// submission. The columns below keep both denominators anyway, because the gap
/// between them is what the census had to explain.
///
/// **A measurement here is a minimum over interleaved passes, not a mean over
/// one.** This machine is shared, and interference comes in bursts that outlast
/// a whole cell — an early pass of this sweep measured the *combine*, whose work
/// does not depend on the cache length at all, at 0.742 ms in one row and 0.162
/// in the next. Sweeping every configuration each pass and keeping the per-cell
/// best across passes puts each cell at a different point in the burst each
/// time. That the combine column now reads the same at 64 positions as at 800 is
/// the check that it worked.
///
/// Reports rather than asserts: this is an instrument, and the machine it runs
/// on is shared. The one thing it asserts is that the kernels ran.
@Suite("Attention kernel cost")
struct MetalAttentionKernelCostTests {
    /// SmolLM2-135M's attention shape — the checkpoint the decode budget was
    /// closed against.
    struct Shape: Sendable {
        var layers = 30
        var heads = 9
        var keyValueHeads = 3
        var headDimension = 64
        var length: Int
        var chunks: Int

        /// Floats of threadgroup memory the split carves: the staged query, one
        /// accumulator per simdgroup, and each one's maximum and denominator.
        var scratchFloats: Int { headDimension * (1 + 8) + 2 * 8 }
        var capacity: Int { length + 64 }
        /// Key/value elements one layer's planes hold, both planes together.
        var planeElements: Int { 2 * keyValueHeads * capacity * headDimension }
        /// Bytes resident and read once, across every layer.
        var uniqueBytes: Int { layers * 2 * keyValueHeads * length * headDimension * 2 }
        /// Bytes the kernel asks for, counting the grouped-query re-read.
        var requestedBytes: Int { layers * 2 * heads * length * headDimension * 2 }
        /// Floats one layer's partial records occupy.
        var partialElements: Int { heads * chunks * (headDimension + 2) }
    }

    /// The device buffers the two kernels read and write, sized for `shape`.
    private struct Operands {
        let keys: any MTLBuffer
        let values: any MTLBuffer
        let queries: any MTLBuffer
        let partials: any MTLBuffer
        let output: any MTLBuffer
    }

    /// Allocates and fills the operands.
    ///
    /// Filled with a bounded deterministic ramp rather than zeroes: a plane of
    /// zeroes gives every score the same value, which is a softmax the running
    /// maximum never has to rescale for, and the rescale is on the loop's
    /// dependency chain. Zeroes would price a branch the real kernel does not
    /// take.
    ///
    /// - Complexity: O(*plane elements* · *layers*) once per shape.
    private func operands(_ shape: Shape, on context: MetalContext) -> Operands? {
        let planes = shape.layers * shape.planeElements
        guard let keys = context.emptyBuffer(byteCount: planes * 2),
            let values = context.emptyBuffer(byteCount: planes * 2),
            let queries = context.emptyBuffer(
                byteCount: shape.heads * shape.headDimension * 4),
            let partials = context.emptyBuffer(byteCount: shape.partialElements * 4),
            let output = context.emptyBuffer(byteCount: shape.heads * shape.headDimension * 4)
        else { return nil }
        var cache = [Float16](repeating: 0, count: planes)
        for index in cache.indices {
            cache[index] = Float16(Float(index % 61) * 0.03 - 0.9)
        }
        var query = [Float](repeating: 0, count: shape.heads * shape.headDimension)
        for index in query.indices { query[index] = Float(index % 37) * 0.05 - 0.9 }
        cache.withUnsafeBytes { source in
            guard let base = source.baseAddress else { return }
            unsafe keys.contents().copyMemory(from: base, byteCount: source.count)
            unsafe values.contents().copyMemory(from: base, byteCount: source.count)
        }
        query.withUnsafeBytes { source in
            guard let base = source.baseAddress else { return }
            unsafe queries.contents().copyMemory(from: base, byteCount: source.count)
        }
        return Operands(
            keys: keys, values: values, queries: queries, partials: partials, output: output)
    }

    /// The constant block one layer's dispatch reads.
    ///
    /// - Complexity: O(1).
    private func parameters(_ shape: Shape, layer: Int) -> AttentionParams {
        AttentionParams(
            headCount: UInt32(shape.heads), keyValueHeadCount: UInt32(shape.keyValueHeads),
            headDimension: UInt32(shape.headDimension), length: UInt32(shape.length),
            tokenCount: 1, capacity: UInt32(shape.capacity), start: 0, layer: UInt32(layer),
            chunkCount: UInt32(shape.chunks),
            scale: 1.0 / Float(shape.headDimension).squareRoot())
    }

    /// The fastest of `iterations` submissions of `encode`, in device seconds.
    ///
    /// Device time rather than wall time, from the command buffer's own clock,
    /// because the machine this runs on is shared and a wall-clock figure would
    /// price whatever else was scheduled.
    ///
    /// **The fastest rather than the mean, and that is not cherry-picking.**
    /// Contention for the GPU only ever *adds* time to a submission — there is
    /// no mechanism by which a preempted dispatch finishes early — so the
    /// distribution is a floor with a one-sided tail and the minimum estimates
    /// the floor. A mean over eight submissions moved the same cell by 20%
    /// between two runs at the same load, which is more than most of the effects
    /// worth measuring here. This is the reasoning `bench.py` gives for
    /// preferring the median to the mean, taken one step further because a
    /// device-time figure has no cold-start population mixed into it.
    ///
    /// - Complexity: *iterations* submissions.
    private func deviceSeconds(
        _ context: MetalContext, iterations: Int,
        _ encode: (any MTLComputeCommandEncoder) -> Void
    ) -> Double? {
        var fastest = Double.infinity
        for _ in 0..<iterations {
            guard let commands = context.queue.makeCommandBuffer(),
                let encoder = commands.makeComputeCommandEncoder(dispatchType: .concurrent)
            else { return nil }
            encode(encoder)
            encoder.endEncoding()
            commands.commit()
            commands.waitUntilCompleted()
            if commands.error != nil { return nil }
            fastest = Swift.min(
                fastest, Swift.max(commands.gpuEndTime - commands.gpuStartTime, 0))
        }
        return fastest.isFinite ? fastest : nil
    }

    /// One decode step's split dispatches, barriered apart the way layers are.
    ///
    /// - Complexity: *layers* dispatches.
    private func encodeSplit(
        _ shape: Shape, _ operands: Operands, on encoder: any MTLComputeCommandEncoder,
        pipeline: any MTLComputePipelineState
    ) {
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(operands.queries, offset: 0, index: 0)
        encoder.setBuffer(operands.keys, offset: 0, index: 1)
        encoder.setBuffer(operands.values, offset: 0, index: 2)
        encoder.setBuffer(operands.partials, offset: 0, index: 3)
        encoder.setThreadgroupMemoryLength(shape.scratchFloats * 4, index: 0)
        for layer in 0..<shape.layers {
            var block = parameters(shape, layer: layer)
            unsafe encoder.setBytes(
                &block, length: MemoryLayout<AttentionParams>.stride, index: 4)
            encoder.dispatchThreadgroups(
                MTLSize(width: shape.heads, height: 1, depth: shape.chunks),
                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            if layer + 1 < shape.layers { encoder.memoryBarrier(scope: .buffers) }
        }
    }

    /// One decode step's combine dispatches, barriered apart the way layers are.
    ///
    /// - Complexity: *layers* dispatches.
    private func encodeCombine(
        _ shape: Shape, _ operands: Operands, on encoder: any MTLComputeCommandEncoder,
        pipeline: any MTLComputePipelineState
    ) {
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(operands.partials, offset: 0, index: 0)
        encoder.setBuffer(operands.output, offset: 0, index: 1)
        for layer in 0..<shape.layers {
            var block = parameters(shape, layer: layer)
            unsafe encoder.setBytes(
                &block, length: MemoryLayout<AttentionParams>.stride, index: 2)
            encoder.dispatchThreadgroups(
                MTLSize(width: shape.heads, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            if layer + 1 < shape.layers { encoder.memoryBarrier(scope: .buffers) }
        }
    }

    /// - Complexity: O(1).
    private static func rounded(_ value: Double, places: Int) -> String {
        var scale = 1.0
        for _ in 0..<places { scale *= 10 }
        let ticks = Int((value * scale).rounded())
        let sign = ticks < 0 ? "-" : ""
        let magnitude = abs(ticks)
        var fraction = "\(magnitude % Int(scale))"
        while fraction.count < places { fraction = "0" + fraction }
        return "\(sign)\(magnitude / Int(scale)).\(fraction)"
    }

    /// - Complexity: O(1).
    private static func gigabytes(_ bytes: Int, per seconds: Double) -> String {
        seconds > 0 ? rounded(Double(bytes) / seconds / 1e9, places: 1) : "-"
    }

    /// - Complexity: O(*width*).
    private static func pad(_ text: String, _ width: Int) -> String {
        text.count >= width ? text : text + String(repeating: " ", count: width - text.count)
    }

    @Test func `what the split and the combine cost apart, against context`() throws {
        guard let backend = MetalFixtures.backend() else { return }
        let context = backend.context
        let split = context.pipeline(.attentionFloat16)
        let combine = context.pipeline(.attentionCombine)
        var shapes: [Shape] = []
        for length in [64, 800] {
            for chunks in [4, 8, 16, 32] {
                shapes.append(Shape(length: length, chunks: chunks))
            }
        }
        // Keys and values depend only on the length and are 40 MB apiece at 800
        // positions, so they are shared across every chunk count that reads them
        // rather than reallocated for each. The partials are sized for the
        // widest chunk count in the sweep and the kernel writes only as many
        // records as `chunkCount` names.
        var shared: [Int: Operands] = [:]
        for length in [64, 800] {
            shared[length] = operands(Shape(length: length, chunks: 32), on: context)
        }
        // Ramp the clock before the first timed pass. The GPU enters a
        // submission at a low power state and takes tens of milliseconds of
        // sustained work to reach its sustained frequency; timed cold, whichever
        // rows are measured first come back uniformly slow.
        if let warmup = shared[800] {
            _ = deviceSeconds(context, iterations: 24) { encoder in
                encodeSplit(Shape(length: 800, chunks: 8), warmup, on: encoder, pipeline: split)
            }
        }
        var best: [Int: (split: Double, combine: Double)] = [:]
        for pass in 0..<3 {
            for (index, shape) in shapes.enumerated() {
                guard let operands = shared[shape.length] else { continue }
                guard
                    let splitSeconds = deviceSeconds(context, iterations: 8, { encoder in
                        encodeSplit(shape, operands, on: encoder, pipeline: split)
                    }),
                    let combineSeconds = deviceSeconds(context, iterations: 8, { encoder in
                        encodeCombine(shape, operands, on: encoder, pipeline: combine)
                    })
                else { continue }
                let standing = best[index]
                best[index] = (
                    split: Swift.min(standing?.split ?? .infinity, splitSeconds),
                    combine: Swift.min(standing?.combine ?? .infinity, combineSeconds)
                )
                if pass == 0 { #expect(splitSeconds > 0) }
            }
        }
        var lines: [String] = []
        for (index, shape) in shapes.enumerated() {
            guard let timing = best[index] else { continue }
            lines.append(
                "  len \(Self.pad("\(shape.length)", 5))"
                    + " chunks \(Self.pad("\(shape.chunks)", 4))"
                    + " grid \(Self.pad("\(shape.heads * shape.chunks)", 4))"
                    + " split \(Self.pad(Self.rounded(timing.split * 1e3, places: 3), 7)) ms"
                    + "  combine \(Self.pad(Self.rounded(timing.combine * 1e3, places: 3), 7))"
                    + " ms  total "
                    + "\(Self.pad(Self.rounded((timing.split + timing.combine) * 1e3, places: 3), 7))"
                    + " ms   unique \(Self.pad(Self.gigabytes(shape.uniqueBytes, per: timing.split), 6))"
                    + " GB/s  requested \(Self.gigabytes(shape.requestedBytes, per: timing.split)) GB/s")
        }
        print("[attention kernel cost]\n" + lines.joined(separator: "\n"))
    }
}

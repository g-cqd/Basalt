import BasaltBackends
import BasaltFormats
import Foundation
import Metal
import Testing

@testable import BasaltCore
@testable import BasaltMetal

/// `attention_split2_*` against the kernel it replaces, on the same operands.
///
/// **The old kernel is kept precisely so that this suite can exist.** Two
/// arrangements of one reduction cannot be compared against a remembered
/// number on this machine — consecutive windows differ by more than most of the
/// effects worth measuring — so both are compiled into one library and
/// dispatched in one submission, and the old one is the oracle for the new
/// one's arithmetic as well as the baseline for its cost.
///
/// ### Why the arithmetic is allowed to differ, and by how much
///
/// The new kernel scores `SPLIT_POSITIONS` cached positions per pass and folds
/// their weights into the accumulator together, where the old one folds each
/// position as it is scored. That is the same sum in a different association,
/// so the two agree to fp32 rounding over the reduction's length and not
/// exactly. The tolerance below is *relative* to the largest output magnitude
/// for that reason: an absolute one would be a different test at every cache
/// length. Note the difference is the same in kind as the one between two chunk
/// counts, which this engine already treats as interchangeable.
///
/// ### What the cases are chosen to catch
///
/// The interesting inputs are all at the edges of the blocking, because that is
/// what is new: a length that is not a multiple of the block, a chunk whose
/// share is empty, and a ring whose oldest position is near the end of the
/// buffer so that a block straddles the wrap. The clamped tail read — a block
/// past `upto` reads the last valid slot and multiplies it by a zero weight —
/// is exercised by every length that is not a multiple of `8 · SPLIT_POSITIONS`.
@Suite("The registered split reduction")
struct MetalRegisteredSplitTests {
    private struct Shape: Sendable {
        var heads: Int
        var keyValueHeads: Int
        var headDimension = 64
        var length: Int
        var chunks: Int
        var start: Int

        var capacity: Int { Swift.max(length, 1) + 224 }
        var scratchFloats: Int { headDimension * (1 + 8) + 2 * 8 }
        var planeElements: Int { keyValueHeads * capacity * headDimension }
        var partialElements: Int { heads * chunks * (headDimension + 2) }
        var queryElements: Int { heads * headDimension }
    }

    private struct Operands {
        let keys: any MTLBuffer
        let values: any MTLBuffer
        let queries: any MTLBuffer
        let partials: any MTLBuffer
        let output: any MTLBuffer
    }

    /// Operands filled with a bounded deterministic ramp.
    ///
    /// Two different periods for the keys and the values, and a third for the
    /// query, so that no score ties another by construction — the running
    /// maximum has to actually rescale, which is the term the blocking moves.
    private func operands(_ shape: Shape, on context: MetalContext) -> Operands? {
        guard let keys = context.emptyBuffer(byteCount: shape.planeElements * 2),
            let values = context.emptyBuffer(byteCount: shape.planeElements * 2),
            let queries = context.emptyBuffer(byteCount: shape.queryElements * 4),
            let partials = context.emptyBuffer(byteCount: shape.partialElements * 4),
            let output = context.emptyBuffer(byteCount: shape.queryElements * 4)
        else { return nil }
        var keyPlane = [Float16](repeating: 0, count: shape.planeElements)
        var valuePlane = [Float16](repeating: 0, count: shape.planeElements)
        for index in keyPlane.indices {
            keyPlane[index] = Float16(Float(index % 61) * 0.031 - 0.9)
            valuePlane[index] = Float16(Float(index % 47) * 0.041 - 0.8)
        }
        var query = [Float](repeating: 0, count: shape.queryElements)
        for index in query.indices { query[index] = Float(index % 37) * 0.05 - 0.9 }
        keyPlane.withUnsafeBytes { source in
            guard let base = source.baseAddress else { return }
            unsafe keys.contents().copyMemory(from: base, byteCount: source.count)
        }
        valuePlane.withUnsafeBytes { source in
            guard let base = source.baseAddress else { return }
            unsafe values.contents().copyMemory(from: base, byteCount: source.count)
        }
        query.withUnsafeBytes { source in
            guard let base = source.baseAddress else { return }
            unsafe queries.contents().copyMemory(from: base, byteCount: source.count)
        }
        return Operands(
            keys: keys, values: values, queries: queries, partials: partials, output: output)
    }

    private func parameters(_ shape: Shape) -> AttentionParams {
        AttentionParams(
            headCount: UInt32(shape.heads), keyValueHeadCount: UInt32(shape.keyValueHeads),
            headDimension: UInt32(shape.headDimension), length: UInt32(shape.length),
            tokenCount: 1, capacity: UInt32(shape.capacity), start: UInt32(shape.start),
            layer: 0, chunkCount: UInt32(shape.chunks),
            scale: 1.0 / Float(shape.headDimension).squareRoot())
    }

    /// One split and one combine, encoded `passes` times onto `encoder`.
    private func encode(
        _ shape: Shape, _ operands: Operands, on encoder: any MTLComputeCommandEncoder,
        split: any MTLComputePipelineState, combine: any MTLComputePipelineState, passes: Int
    ) {
        var block = parameters(shape)
        for _ in 0..<passes {
            encoder.setComputePipelineState(split)
            encoder.setBuffer(operands.queries, offset: 0, index: 0)
            encoder.setBuffer(operands.keys, offset: 0, index: 1)
            encoder.setBuffer(operands.values, offset: 0, index: 2)
            encoder.setBuffer(operands.partials, offset: 0, index: 3)
            unsafe encoder.setBytes(
                &block, length: MemoryLayout<AttentionParams>.stride, index: 4)
            encoder.setThreadgroupMemoryLength(shape.scratchFloats * 4, index: 0)
            encoder.dispatchThreadgroups(
                MTLSize(width: shape.heads, height: 1, depth: shape.chunks),
                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            encoder.memoryBarrier(scope: .buffers)
            encoder.setComputePipelineState(combine)
            encoder.setBuffer(operands.partials, offset: 0, index: 0)
            encoder.setBuffer(operands.output, offset: 0, index: 1)
            unsafe encoder.setBytes(
                &block, length: MemoryLayout<AttentionParams>.stride, index: 2)
            encoder.dispatchThreadgroups(
                MTLSize(width: shape.heads, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            encoder.memoryBarrier(scope: .buffers)
        }
    }

    /// Runs one arrangement and answers its output and its device seconds.
    private func run(
        _ shape: Shape, _ operands: Operands, on context: MetalContext,
        split: any MTLComputePipelineState, passes: Int
    ) -> (output: [Float], seconds: Double)? {
        guard let commands = context.queue.makeCommandBuffer(),
            let encoder = commands.makeComputeCommandEncoder(dispatchType: .concurrent)
        else { return nil }
        encode(
            shape, operands, on: encoder, split: split,
            combine: context.pipeline(.attentionCombine), passes: passes)
        encoder.endEncoding()
        commands.commit()
        commands.waitUntilCompleted()
        guard commands.error == nil else { return nil }
        let raw = unsafe operands.output.contents().bindMemory(
            to: Float.self, capacity: shape.queryElements)
        let output = unsafe Array(UnsafeBufferPointer(start: raw, count: shape.queryElements))
        return (output, Swift.max(commands.gpuEndTime - commands.gpuStartTime, 0))
    }

    private static let cases: [(name: String, shape: Shape)] = [
        ("Qwen2 at 800", Shape(heads: 14, keyValueHeads: 2, length: 800, chunks: 4, start: 0)),
        ("SmolLM2 at 800", Shape(heads: 9, keyValueHeads: 3, length: 800, chunks: 8, start: 0)),
        // A length of one leaves every chunk but the first empty, which is the
        // `-INFINITY` contract the combine depends on.
        ("one position", Shape(heads: 9, keyValueHeads: 3, length: 1, chunks: 8, start: 0)),
        // Lengths that are not multiples of the block, so the last pass clamps.
        ("a partial block", Shape(heads: 9, keyValueHeads: 3, length: 7, chunks: 4, start: 0)),
        ("an odd length", Shape(heads: 14, keyValueHeads: 2, length: 813, chunks: 4, start: 0)),
        // A ring whose oldest position sits near the end of the buffer, so a
        // block of four straddles the wrap.
        ("a wrapped ring", Shape(heads: 14, keyValueHeads: 2, length: 800, chunks: 4, start: 900)),
        ("a wrap inside a block", Shape(heads: 9, keyValueHeads: 3, length: 5, chunks: 2, start: 222)),
        // More chunks than positions, and the widest count the combine's table
        // holds.
        ("sixteen chunks", Shape(heads: 9, keyValueHeads: 3, length: 300, chunks: 16, start: 0)),
    ]

    @Test("it answers what the kernel it replaces answers")
    func matchesTheUnspecialisedKernel() throws {
        guard let backend = MetalFixtures.backend() else { return }
        let context = backend.context
        guard
            let registered = context.flashPipelines.splitPair(headDimension: 64)?.float16
        else {
            Issue.record("this device declined attention_split2_f16 at a head dimension of 64")
            return
        }
        let plain = context.pipeline(.attentionFloat16)
        for (name, shape) in Self.cases {
            guard let operands = operands(shape, on: context),
                let old = run(shape, operands, on: context, split: plain, passes: 1),
                let new = run(shape, operands, on: context, split: registered, passes: 1)
            else {
                Issue.record("\(name): a submission failed")
                return
            }
            var difference = 0.0
            var magnitude = 0.0
            for index in old.output.indices {
                difference = Swift.max(
                    difference, Double(abs(old.output[index] - new.output[index])))
                magnitude = Swift.max(magnitude, Double(abs(old.output[index])))
                // Neither kernel may produce one, and a NaN compares unequal to
                // itself, so a difference of zero would not catch a pair of them.
                #expect(old.output[index].isFinite, "\(name): the oracle produced a non-finite")
                #expect(new.output[index].isFinite, "\(name): the registered split produced a non-finite")
            }
            let relative = difference / Swift.max(magnitude, 1e-9)
            print("[split2] \(name): relative difference \(relative)")
            #expect(
                relative < 1e-5,
                "\(name): the two arrangements disagree by \(relative), which is past rounding")
            // A shape whose output is all zeroes would pass the comparison above
            // while proving nothing, so the fixture is checked rather than
            // trusted.
            #expect(magnitude > 1e-3, "\(name): the fixture produced no signal to compare")
        }
    }

    /// What the arrangement is worth, both arms in one submission.
    ///
    /// Reports rather than asserts, for the reason
    /// ``MetalAttentionKernelCostTests`` gives: this is an instrument and the
    /// machine is shared. The ratio is the durable part — both arms move
    /// together with the load, and they are alternated so that neither owns the
    /// warmer half of the window.
    @Test("what the registered accumulator is worth")
    func cost() throws {
        guard let backend = MetalFixtures.backend() else { return }
        let context = backend.context
        guard let registered = context.flashPipelines.splitPair(headDimension: 64)?.float16
        else { return }
        let plain = context.pipeline(.attentionFloat16)
        print("[split2] split+combine device ms, 20 passes, minimum of 9 alternated windows")
        for (name, shape) in Self.cases where shape.length > 64 {
            guard let operands = operands(shape, on: context) else {
                Issue.record("\(name): could not allocate operands")
                return
            }
            var best: [String: Double] = [:]
            for index in 0..<9 {
                let arms =
                    index % 2 == 0
                    ? [("old", plain), ("new", registered)]
                    : [("new", registered), ("old", plain)]
                for (arm, pipeline) in arms {
                    guard
                        let measured = run(
                            shape, operands, on: context, split: pipeline, passes: 20)
                    else {
                        Issue.record("\(name): the \(arm) arm's submission failed")
                        return
                    }
                    best[arm] = Swift.min(best[arm] ?? .infinity, measured.seconds)
                }
            }
            guard let old = best["old"], let new = best["new"], new > 0 else {
                Issue.record("\(name): a submission reported no device time")
                return
            }
            print(
                "  \(name): old \(old * 1000) ms, new \(new * 1000) ms, \(old / new)x")
        }
    }

    /// Where models the region A/B needs live. Absent on a machine that has not
    /// fetched them, and every test that wants one returns quietly.
    private static let models = URL(fileURLWithPath: "/tmp/basalt-models")

    /// Compiles a decode region for `name` with the reduction lowered to `arm`,
    /// and walks the cache out to `context` positions.
    private func compile(
        model name: String, context: Int, registered: Bool
    ) async throws -> (region: MetalCompiledGraph, cache: MetalKeyValueCache)? {
        let url = Self.models.appendingPathComponent(name)
        guard FileManager.default.fileExists(atPath: url.path) else { return nil }
        guard let backend = MetalFixtures.backend() else { return nil }
        AttentionParams.registeredSplit.withLock { $0 = registered }
        defer { AttentionParams.registeredSplit.withLock { $0 = true } }
        let weights = try ModelLoader(formats: [GGUFFormat.self, MLXFormat.self]).load(at: url)
        let architecture = weights.architecture
        let model = try LanguageModel(
            weights: weights,
            dispatcher: BackendDispatcher(backends: [ReferenceBackend(), backend]))
        let shape = try KeyValueCacheShape(
            architecture: architecture, capacity: context + 64,
            storage: .none(.float16), eviction: .refuse, budgetBytes: 1 << 32)
        let cache = try MetalKeyValueCache(shape: shape, on: backend)
        let prepared = await model.preparingDecode(over: cache)
        guard let decoder = prepared.model.compiledDecoder,
            let compiled = decoder.compiled as? MetalCompiledGraph
        else { return nil }
        for position in 0..<context {
            _ = try decoder.logits(
                token: position % architecture.vocabularySize, position: position, cache: cache)
        }
        return (compiled, cache)
    }

    /// What the arrangement is worth to a *region*, which is the only number
    /// that decides anything.
    ///
    /// The kernel A/B above prices the two dispatches against each other. This
    /// prices a whole decode step, so it charges the arrangement for everything
    /// it does not change as well — and a 2x on a stage that is a fifth of the
    /// step is a much smaller number here, which is the honest one to quote.
    ///
    /// Both arms are compiled in this process and submitted alternately by
    /// ``MetalCompiledGraph/race(_:passes:warm:)``, because two consecutive
    /// windows of this machine differ by more than the effect being measured.
    /// Reports rather than asserts, for that same reason.
    @Test("what the registered accumulator is worth to a region")
    func regionCost() async throws {
        for name in ["mlx-qwen", "qwen2.5-0.5b-instruct-q8_0.gguf", "SmolLM2-135M-Instruct-Q8_0.gguf"] {
            guard let plain = try await compile(model: name, context: 800, registered: false),
                let registered = try await compile(model: name, context: 800, registered: true)
            else { continue }
            // The two arms are the two *shipping configurations*, and since the
            // combine folded into the registered kernel's one-chunk epilogue
            // they are no longer the same step list: the registered region is
            // one launch and one level shorter per attention block. Asserted as
            // exactly that difference, so an arm that diverged any other way —
            // a fold or a grid moving with the kernel choice — still fails.
            let combines = plain.region.program.steps.count {
                $0.kernel == .fixed(.attentionCombine)
            }
            #expect(combines > 0)
            #expect(
                plain.region.program.steps.count - registered.region.program.steps.count
                    == combines)
            #expect(
                plain.region.program.groups.count - registered.region.program.groups.count
                    == combines)
            let raced = try MetalCompiledGraph.race(
                [
                    (region: plain.region, cache: plain.cache as MetalKeyValueCache?),
                    (region: registered.region, cache: registered.cache as MetalKeyValueCache?),
                ], passes: 41)
            let attention = try registered.region.probeDeviceSeconds(
                omitting: [.attention], cache: registered.cache, iterations: 16)
            let whole = try registered.region.probeDeviceSeconds(
                omitting: [], cache: registered.cache, iterations: 16)
            print(
                "[split2 region] \(name) @ 800: old \(raced[0] * 1000) ms, "
                    + "new \(raced[1] * 1000) ms, \(raced[0] / raced[1])x "
                    + "— attention now \((whole - attention) * 1000) ms of \(whole * 1000)")
        }
    }
}

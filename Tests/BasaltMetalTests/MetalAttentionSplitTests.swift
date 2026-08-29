import BasaltBackends
import BasaltFormats
import Foundation
import Metal
import Testing

@testable import BasaltCore
@testable import BasaltMetal

/// `attention_split2_*` against a host oracle in Double, and the shares of a
/// shipping decode region's device time. The oracle computes plain two-pass
/// softmax attention; the kernel is the online form blocked four positions per
/// pass, so they agree to fp32 rounding and no further. The cases sit at the
/// edges of the blocking: lengths off the block, rings that wrap, a wrap
/// inside one block.
@Suite("The split reduction")
struct MetalAttentionSplitTests {
    private struct Shape: Sendable {
        var heads: Int
        var keyValueHeads: Int
        var headDimension = 64
        var length: Int
        var start: Int

        var capacity: Int { Swift.max(length, 1) + 224 }
        var scratchFloats: Int { (headDimension + 2) * 8 }
        var planeElements: Int { keyValueHeads * capacity * headDimension }
        var queryElements: Int { heads * headDimension }
    }

    private struct Operands {
        let keys: any MTLBuffer
        let values: any MTLBuffer
        let queries: any MTLBuffer
        let output: any MTLBuffer
        let keyPlane: [Float16]
        let valuePlane: [Float16]
        let query: [Float]
    }

    /// Deterministic ramps with three different periods, so no score ties
    /// another and the running maximum genuinely rescales.
    private func operands(_ shape: Shape, on context: MetalContext) -> Operands? {
        guard let keys = context.emptyBuffer(byteCount: shape.planeElements * 2),
            let values = context.emptyBuffer(byteCount: shape.planeElements * 2),
            let queries = context.emptyBuffer(byteCount: shape.queryElements * 4),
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
            keys: keys, values: values, queries: queries, output: output,
            keyPlane: keyPlane, valuePlane: valuePlane, query: query)
    }

    private func parameters(_ shape: Shape) -> AttentionParams {
        AttentionParams(
            headCount: UInt32(shape.heads), keyValueHeadCount: UInt32(shape.keyValueHeads),
            headDimension: UInt32(shape.headDimension), length: UInt32(shape.length),
            tokenCount: 1, capacity: UInt32(shape.capacity), start: UInt32(shape.start),
            layer: 0, scale: 1.0 / Float(shape.headDimension).squareRoot())
    }

    private func run(
        _ shape: Shape, _ operands: Operands, on context: MetalContext,
        split: any MTLComputePipelineState
    ) -> [Float]? {
        guard let commands = context.queue.makeCommandBuffer(),
            let encoder = commands.makeComputeCommandEncoder(dispatchType: .concurrent)
        else { return nil }
        var block = parameters(shape)
        encoder.setComputePipelineState(split)
        encoder.setBuffer(operands.queries, offset: 0, index: 0)
        encoder.setBuffer(operands.keys, offset: 0, index: 1)
        encoder.setBuffer(operands.values, offset: 0, index: 2)
        encoder.setBuffer(operands.output, offset: 0, index: 3)
        unsafe encoder.setBytes(&block, length: MemoryLayout<AttentionParams>.stride, index: 4)
        encoder.setThreadgroupMemoryLength(shape.scratchFloats * 4, index: 0)
        encoder.dispatchThreadgroups(
            MTLSize(width: shape.heads, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        encoder.endEncoding()
        commands.commit()
        commands.waitUntilCompleted()
        guard commands.error == nil else { return nil }
        let raw = unsafe operands.output.contents().bindMemory(
            to: Float.self, capacity: shape.queryElements)
        return unsafe Array(UnsafeBufferPointer(start: raw, count: shape.queryElements))
    }

    /// Two-pass softmax attention in Double from the same fp16 planes.
    private func oracle(_ shape: Shape, _ operands: Operands) -> [Float] {
        let hd = shape.headDimension
        let group = shape.heads / shape.keyValueHeads
        let scale = Double(1.0 / Float(hd).squareRoot())
        var out = [Float](repeating: 0, count: shape.queryElements)
        for head in 0..<shape.heads {
            let kvHead = head / group
            var scores = [Double](repeating: 0, count: shape.length)
            for at in 0..<shape.length {
                let slot = (shape.start + at) % shape.capacity
                let base = (kvHead * shape.capacity + slot) * hd
                var dot = 0.0
                for i in 0..<hd {
                    dot +=
                        Double(operands.query[head * hd + i])
                        * Double(Float(operands.keyPlane[base + i]))
                }
                scores[at] = dot * scale
            }
            let peak = scores.max() ?? 0
            var denominator = 0.0
            var accumulator = [Double](repeating: 0, count: hd)
            for at in 0..<shape.length {
                let weight = exp(scores[at] - peak)
                denominator += weight
                let slot = (shape.start + at) % shape.capacity
                let base = (kvHead * shape.capacity + slot) * hd
                for i in 0..<hd {
                    accumulator[i] += weight * Double(Float(operands.valuePlane[base + i]))
                }
            }
            for i in 0..<hd { out[head * hd + i] = Float(accumulator[i] / denominator) }
        }
        return out
    }

    private static let cases: [(name: String, shape: Shape)] = [
        ("Qwen2 at 800", Shape(heads: 14, keyValueHeads: 2, length: 800, start: 0)),
        ("SmolLM2 at 800", Shape(heads: 9, keyValueHeads: 3, length: 800, start: 0)),
        ("Qwen3 at 800, head 128",
            Shape(heads: 16, keyValueHeads: 8, headDimension: 128, length: 800, start: 0)),
        ("one position", Shape(heads: 9, keyValueHeads: 3, length: 1, start: 0)),
        ("a partial block", Shape(heads: 9, keyValueHeads: 3, length: 7, start: 0)),
        ("an odd length", Shape(heads: 14, keyValueHeads: 2, length: 813, start: 0)),
        ("a wrapped ring", Shape(heads: 14, keyValueHeads: 2, length: 800, start: 900)),
        ("a wrap inside a block", Shape(heads: 9, keyValueHeads: 3, length: 5, start: 222)),
        ("a mid-size ring", Shape(heads: 9, keyValueHeads: 3, length: 300, start: 0)),
    ]

    @Test("it answers what the host oracle answers")
    func matchesTheOracle() throws {
        guard let backend = MetalFixtures.backend() else { return }
        let context = backend.context
        for (name, shape) in Self.cases {
            guard
                let pipeline = context.flashPipelines.splitPair(
                    headDimension: shape.headDimension)?.float16
            else {
                Issue.record("\(name): this device declined attention_split2_f16")
                return
            }
            guard let operands = operands(shape, on: context),
                let answered = run(shape, operands, on: context, split: pipeline)
            else {
                Issue.record("\(name): a submission failed")
                return
            }
            let expected = oracle(shape, operands)
            var difference = 0.0
            var magnitude = 0.0
            for index in expected.indices {
                difference = Swift.max(
                    difference, Double(abs(expected[index] - answered[index])))
                magnitude = Swift.max(magnitude, Double(abs(expected[index])))
                #expect(answered[index].isFinite, "\(name): the kernel produced a non-finite")
            }
            let relative = difference / Swift.max(magnitude, 1e-9)
            print("[split2] \(name): relative difference \(relative)")
            #expect(
                relative < 1e-4,
                "\(name): the kernel disagrees with the oracle by \(relative)")
            // An all-zero output would pass the comparison while proving
            // nothing, so the fixture is checked rather than trusted.
            #expect(magnitude > 1e-3, "\(name): the fixture produced no signal to compare")
        }
    }

    /// Absent on a machine that has not fetched them; every test that wants
    /// one returns quietly.
    private static let models = URL(fileURLWithPath: "/tmp/basalt-models")

    private func compile(
        model name: String, context: Int
    ) async throws -> (region: MetalCompiledGraph, cache: MetalKeyValueCache)? {
        let url = Self.models.appendingPathComponent(name)
        guard FileManager.default.fileExists(atPath: url.path) else { return nil }
        guard let backend = MetalFixtures.backend() else { return nil }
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

    /// Where a decode region's device time goes, one ablation per category.
    /// An instrument, not an assertion: the machine is shared, and the shares
    /// are what later kernel work is aimed with.
    @Test("where a decode region's device time goes")
    func regionShares() async throws {
        for name in [
            "Qwen2.5-1.5B-Instruct-Q4_K_M.gguf", "OLMo-2-0425-1B-Instruct-Q4_K_M.gguf",
            "mlx-qwen", "qwen2.5-0.5b-instruct-q8_0.gguf", "SmolLM2-135M-Instruct-Q8_0.gguf",
        ] {
            guard let built = try await compile(model: name, context: 800) else { continue }
            let whole = try built.region.probeDeviceSeconds(
                omitting: [], cache: built.cache, iterations: 16)
            #expect(whole > 0, "\(name): the region reported no device time")
            var lines = ["[shares] \(name) @ 800: whole \(whole * 1000) ms"]
            for category in MetalGraphStep.Category.allCases {
                let without = try built.region.probeDeviceSeconds(
                    omitting: [category], cache: built.cache, iterations: 16)
                lines.append("  \(category.rawValue): \((whole - without) * 1000) ms")
            }
            print(lines.joined(separator: "\n"))
        }
    }
}

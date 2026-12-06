import BasaltBackends
import BasaltCore
import Foundation
import Testing

@testable import BasaltMetal

@Suite("Fused Split-K Decode Attention (Q/K RoPE + KV Append + Flash-Decoding)")
struct MetalFusedSplitKDecodeTests {
    @Test("fusedDecodeAttentionFold absorbs Q and K RoPE even when flashDecodeSplits > 1")
    func fusionAbsorbsRopesWithSplitK() throws {
        let q = try GraphValue(name: "q", shape: TensorShape([64 * 4, 1]), dataType: .float32)
        let k = try GraphValue(name: "k", shape: TensorShape([64 * 2, 1]), dataType: .float32)
        let v = try GraphValue(name: "v", shape: TensorShape([64 * 2, 1]), dataType: .float32)
        let qc = try GraphValue(name: "qc", shape: TensorShape([64 * 4, 1]), dataType: .float32)
        let qs = try GraphValue(name: "qs", shape: TensorShape([64 * 4, 1]), dataType: .float32)
        let kc = try GraphValue(name: "kc", shape: TensorShape([64 * 2, 1]), dataType: .float32)
        let ks = try GraphValue(name: "ks", shape: TensorShape([64 * 2, 1]), dataType: .float32)
        let qr = try GraphValue(name: "qr", shape: TensorShape([64 * 4, 1]), dataType: .float32)
        let kr = try GraphValue(name: "kr", shape: TensorShape([64 * 2, 1]), dataType: .float32)
        let out = try GraphValue(name: "out", shape: TensorShape([64 * 4, 1]), dataType: .float32)

        let nodes = [
            GraphNode(
                operation: .rope, inputs: ["q", "qc", "qs"], output: qr,
                attributes: GraphAttributes(pairing: .halved, headDimension: 64)),
            GraphNode(
                operation: .rope, inputs: ["k", "kc", "ks"], output: kr,
                attributes: GraphAttributes(pairing: .halved, headDimension: 64)),
            GraphNode(
                operation: .attention, inputs: ["qr", "kr", "v"], output: out,
                attributes: GraphAttributes(
                    scale: 0.125, headDimension: 64, headCount: 4, keyValueHeadCount: 2,
                    layerIndex: 0, flashDecodeSplits: 4))
        ]
        let graph = ComputeGraph(
            name: "splitk-fused", inputs: [q, k, v, qc, qs, kc, ks], outputs: [out],
            constants: [:], nodes: nodes)
        let readers = MetalValueReaders(of: graph)
        let fusion = MetalGraphFusion(of: graph, readers: readers)

        #expect(fusion.actions[0] == .folded)
        #expect(fusion.actions[1] == .folded)
        guard case .fused(let fold) = fusion.actions[2] else {
            Issue.record("expected fusedDecodeAttention fold for split-K, got \(fusion.actions)")
            return
        }
        #expect(fold.kind == .fusedDecodeAttention)
        #expect(fold.absorbed == [0, 1])
        #expect(fusion.objections(against: graph, readers: readers).isEmpty)
    }

    private func makeSplitKGraph(
        heads: Int, kvHeads: Int, hd: Int, slidingWindow: Int?, splits: Int
    ) throws -> ComputeGraph {
        let qWidth = heads * hd
        let kvWidth = kvHeads * hd
        let q = try GraphValue(name: "q", shape: TensorShape([qWidth, 1]), dataType: .float32)
        let k = try GraphValue(name: "k", shape: TensorShape([kvWidth, 1]), dataType: .float32)
        let v = try GraphValue(name: "v", shape: TensorShape([kvWidth, 1]), dataType: .float32)
        let qc = try GraphValue(name: "qc", shape: TensorShape([qWidth, 1]), dataType: .float32)
        let qs = try GraphValue(name: "qs", shape: TensorShape([qWidth, 1]), dataType: .float32)
        let kc = try GraphValue(name: "kc", shape: TensorShape([kvWidth, 1]), dataType: .float32)
        let ks = try GraphValue(name: "ks", shape: TensorShape([kvWidth, 1]), dataType: .float32)
        let qr = try GraphValue(name: "qr", shape: TensorShape([qWidth, 1]), dataType: .float32)
        let kr = try GraphValue(name: "kr", shape: TensorShape([kvWidth, 1]), dataType: .float32)
        let out = try GraphValue(name: "out", shape: TensorShape([qWidth, 1]), dataType: .float32)
        let nodes = [
            GraphNode(
                operation: .rope, inputs: ["q", "qc", "qs"], output: qr,
                attributes: GraphAttributes(pairing: .halved, headDimension: hd)),
            GraphNode(
                operation: .rope, inputs: ["k", "kc", "ks"], output: kr,
                attributes: GraphAttributes(pairing: .halved, headDimension: hd)),
            GraphNode(
                operation: .attention, inputs: ["qr", "kr", "v"], output: out,
                attributes: GraphAttributes(
                    scale: 1.0 / Float(hd).squareRoot(), headDimension: hd,
                    headCount: heads, keyValueHeadCount: kvHeads,
                    layerIndex: 0, slidingWindow: slidingWindow, flashDecodeSplits: splits))
        ]
        return ComputeGraph(
            name: "splitk-parity", inputs: [q, k, v, qc, qs, kc, ks], outputs: [out],
            constants: [:], nodes: nodes)
    }

    @Test("fused split-K decode emits 2 dispatches and matches unfused reference across GQA & sliding window")
    func fusedSplitKNumericalParity() async throws {
        guard let backend = MetalFixtures.backend() else { return }
        let (heads, kvHeads, hd, capacity) = (4, 2, 64, 32)
        let (qWidth, kvWidth) = (heads * hd, kvHeads * hd)
        let graph = try makeSplitKGraph(
            heads: heads, kvHeads: kvHeads, hd: hd, slidingWindow: 12, splits: 4)

        let fusedCompiled = try await backend.compile(graph)
        #expect((fusedCompiled as? MetalCompiledGraph)?.stepCount == 2)

        let unfusedCompiled = try await MetalGraphFusion.$fusesDecodeAttention.withValue(false) {
            try await backend.compile(graph)
        }
        #expect((unfusedCompiled as? MetalCompiledGraph)?.stepCount == 4)

        let shape = try KeyValueCacheShape(
            layerCount: 1, keyValueHeadCount: kvHeads, headDimension: hd,
            capacity: capacity, storage: .none(.float16), budgetBytes: 64 * 1024 * 1024)
        let fusedCache = try MetalKeyValueCache(shape: shape, on: backend)
        let unfusedCache = try MetalKeyValueCache(shape: shape, on: backend)

        func makeTensor(_ values: [Float], width: Int) throws -> MutableTensor {
            var tensor = try MutableTensor(dataType: .float32, shape: TensorShape([width, 1]))
            tensor.withMutableSpan(of: Float.self) { span in
                for i in 0 ..< width { span[i] = values[i] }
            }
            return tensor
        }

        // Run 18 tokens (exceeds slidingWindow=12 and tests multi-split reduction across splits=4)
        for step in 0 ..< 18 {
            let qVals = (0 ..< qWidth).map { sin(Float(step * 17 + $0) * 0.13) * 0.5 }
            let kVals = (0 ..< kvWidth).map { cos(Float(step * 11 + $0) * 0.17) * 0.5 }
            let vVals = (0 ..< kvWidth).map { sin(Float(step * 23 + $0) * 0.09) * 0.5 }
            let qcVals = (0 ..< qWidth).map { cos(Float(step + 1) * Float(($0 % hd) + 1) * 0.02) }
            let qsVals = (0 ..< qWidth).map { sin(Float(step + 1) * Float(($0 % hd) + 1) * 0.02) }
            let kcVals = (0 ..< kvWidth).map { cos(Float(step + 1) * Float(($0 % hd) + 1) * 0.02) }
            let ksVals = (0 ..< kvWidth).map { sin(Float(step + 1) * Float(($0 % hd) + 1) * 0.02) }

            let inputs: [String: TensorView] = [
                "q": try makeTensor(qVals, width: qWidth).view(named: "q"),
                "k": try makeTensor(kVals, width: kvWidth).view(named: "k"),
                "v": try makeTensor(vVals, width: kvWidth).view(named: "v"),
                "qc": try makeTensor(qcVals, width: qWidth).view(named: "qc"),
                "qs": try makeTensor(qsVals, width: qWidth).view(named: "qs"),
                "kc": try makeTensor(kcVals, width: kvWidth).view(named: "kc"),
                "ks": try makeTensor(ksVals, width: kvWidth).view(named: "ks")
            ]
            var fusedOut: [String: MutableTensor] = [
                "out": try MutableTensor(dataType: .float32, shape: TensorShape([qWidth, 1]))
            ]
            var unfusedOut: [String: MutableTensor] = [
                "out": try MutableTensor(dataType: .float32, shape: TensorShape([qWidth, 1]))
            ]
            try fusedCompiled.execute(inputs: inputs, outputs: &fusedOut, cache: fusedCache)
            try unfusedCompiled.execute(inputs: inputs, outputs: &unfusedOut, cache: unfusedCache)

            let fArr = try fusedOut["out"]?.view(named: "out").materialisedFloat32() ?? []
            let uArr = try unfusedOut["out"]?.view(named: "out").materialisedFloat32() ?? []
            #expect(fArr.count == qWidth)
            #expect(uArr.count == qWidth)
            var maxDiff: Float = 0
            for i in 0 ..< qWidth {
                maxDiff = Swift.max(maxDiff, abs(fArr[i] - uArr[i]))
            }
            #expect(maxDiff < 1e-3, "step=\(step) maxDiff=\(maxDiff)")
        }
    }
}

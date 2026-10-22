import BasaltCore
import Foundation

/// A checkpoint every weight of which this suite chose, for the tests that need
/// a whole model rather than one kernel.
///
/// A second copy of `BasaltBackendsTests`' `HandBuiltModel` rather than a shared
/// one, and deliberately: ``ReferenceBackend`` is the oracle for this backend, so
/// the two suites must not be able to drift into agreeing because they share a
/// fixture. What they do share is the *file format* — fp32 tensors written to a
/// temporary file and mapped — because ``ModelWeights`` reaches its bytes
/// through ``MappedFile`` and nothing here is worth special-casing to avoid a
/// 4 KiB write.
struct GraphFixtures {
    struct Tensor {
        let name: String
        let shape: [Int]
        let values: [Float]
    }

    let architecture: ArchitectureMetadata
    private(set) var tensors: [Tensor] = []

    /// For a model whose architecture the memberwise convenience below cannot state: a hybrid one.
    init(architecture: ArchitectureMetadata) {
        self.architecture = architecture
    }

    init(
        width: Int, heads: Int, keyValueHeads: Int, headDimension: Int, feedForward: Int,
        layers: Int, vocabulary: Int = 24, pairing: RotaryPairing = .interleaved
    ) {
        architecture = ArchitectureMetadata(
            architecture: "handbuilt",
            layerCount: layers,
            embeddingDimension: width,
            feedForwardDimension: feedForward,
            headCount: heads,
            keyValueHeadCount: keyValueHeads,
            headDimension: headDimension,
            vocabularySize: vocabulary,
            contextLength: 4096,
            normEpsilon: 1e-5,
            ropeTheta: 10_000,
            ropePairing: pairing,
            activation: .silu,
            tiesWordEmbeddings: false)
    }

    /// - Complexity: O(*tensors*).
    mutating func set(_ name: String, shape: [Int], values: [Float]) {
        tensors.removeAll { $0.name == name }
        tensors.append(Tensor(name: name, shape: shape, values: values))
    }

    /// Deterministic values in `[-scale, scale)`.
    ///
    /// A linear congruential generator rather than `Float.random`, because a
    /// fixture that differs between runs turns a numerical disagreement into a
    /// flake that looks like hardware.
    ///
    /// - Complexity: O(*count*).
    static func values(count: Int, seed: UInt64, scale: Float = 0.5) -> [Float] {
        var state = seed &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        return (0 ..< count)
            .map { _ in
                state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
                return (Float(state >> 40) / Float(1 << 24) * 2 - 1) * scale
            }
    }

    /// Fills every tensor a whole model of this shape needs.
    ///
    /// Gains are centred on one rather than zero: a normalisation whose gain
    /// averaged zero would collapse the residual stream and every comparison
    /// downstream of it would be a comparison of noise.
    ///
    /// `attentionBiases`: whether the query, key and value
    /// projections ship a bias row beside their weights, which is the Qwen2
    /// shape and not the llama one. ``LayerTensorNames`` decides a bias exists
    /// by looking for the tensor, so writing it is the whole of the switch.
    /// - Complexity: O(*weights*).
    mutating func fill(seed: UInt64 = 7, attentionBiases: Bool = false) {
        let width = architecture.embeddingDimension
        let queryWidth = architecture.headCount * architecture.headDimension
        let keyWidth = architecture.keyValueHeadCount * architecture.headDimension
        let feedForward = architecture.feedForwardDimension
        func random(_ count: Int, _ offset: UInt64, _ scale: Float = 0.5) -> [Float] {
            Self.values(count: count, seed: seed &+ offset, scale: scale)
        }
        func gains(_ count: Int, _ offset: UInt64) -> [Float] {
            random(count, offset, 0.3).map { 1 + $0 }
        }
        set(
            "token_embd.weight", shape: [width, architecture.vocabularySize],
            values: random(width * architecture.vocabularySize, 100))
        set("output_norm.weight", shape: [width], values: gains(width, 101))
        set(
            "output.weight", shape: [width, architecture.vocabularySize],
            values: random(width * architecture.vocabularySize, 102))
        for layer in 0 ..< architecture.layerCount {
            let base = UInt64(layer) &* 37
            set("blk.\(layer).attn_norm.weight", shape: [width], values: gains(width, base &+ 1))
            set(
                "blk.\(layer).attn_q.weight", shape: [width, queryWidth],
                values: random(width * queryWidth, base &+ 2))
            set(
                "blk.\(layer).attn_k.weight", shape: [width, keyWidth],
                values: random(width * keyWidth, base &+ 3))
            set(
                "blk.\(layer).attn_v.weight", shape: [width, keyWidth],
                values: random(width * keyWidth, base &+ 4))
            set(
                "blk.\(layer).attn_output.weight", shape: [queryWidth, width],
                values: random(queryWidth * width, base &+ 5))
            set("blk.\(layer).ffn_norm.weight", shape: [width], values: gains(width, base &+ 6))
            set(
                "blk.\(layer).ffn_gate.weight", shape: [width, feedForward],
                values: random(width * feedForward, base &+ 7))
            set(
                "blk.\(layer).ffn_up.weight", shape: [width, feedForward],
                values: random(width * feedForward, base &+ 8))
            set(
                "blk.\(layer).ffn_down.weight", shape: [feedForward, width],
                values: random(feedForward * width, base &+ 9))
            guard attentionBiases else { continue }
            set(
                "blk.\(layer).attn_q.bias", shape: [queryWidth],
                values: random(queryWidth, base &+ 10))
            set(
                "blk.\(layer).attn_k.bias", shape: [keyWidth],
                values: random(keyWidth, base &+ 11))
            set(
                "blk.\(layer).attn_v.bias", shape: [keyWidth],
                values: random(keyWidth, base &+ 12))
        }
    }

    /// Writes the tensors to a temporary file and maps them.
    ///
    /// - Complexity: O(*weights*), one write and one map.
    /// `storage`: what the weights are written as.
    /// ``TensorDataType/float16`` is not decoration: it is the element type
    /// that decides whether a compiled region takes the mixed-precision GEMM
    /// family, and therefore whether ``MetalNarrowing`` may keep a
    /// normalisation in fp16 at all. A suite that only ever built fp32 weights
    /// could not reach either.
    func build(storage: TensorDataType = .float32) throws -> ModelWeights {
        var bytes = Data()
        var offsets: [(Tensor, Int)] = []
        for tensor in tensors {
            offsets.append((tensor, bytes.count))
            for value in tensor.values {
                if storage == .float16 {
                    var pattern = Float16(value).bitPattern.littleEndian
                    for _ in 0 ..< 2 {
                        bytes.append(UInt8(truncatingIfNeeded: pattern))
                        pattern >>= 8
                    }
                    continue
                }
                var pattern = value.bitPattern.littleEndian
                for _ in 0 ..< 4 {
                    bytes.append(UInt8(truncatingIfNeeded: pattern))
                    pattern >>= 8
                }
            }
        }
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("basalt-metal-graph-\(UUID().uuidString).bin")
        try bytes.write(to: url)
        let file = try MappedFile(contentsOf: url)
        try? FileManager.default.removeItem(at: url)

        var placements: [TensorPlacement] = []
        for (tensor, offset) in offsets {
            placements.append(
                TensorPlacement(
                    descriptor: try TensorDescriptor(
                        name: tensor.name, shape: try TensorShape(tensor.shape),
                        quantisation: .none(storage), dataOffset: offset),
                    file: file, baseOffset: 0))
        }
        return ModelWeights(
            format: "handbuilt", sourcePath: url.path, architecture: architecture,
            tokenizer: .absent, metadata: ModelMetadata([]), placements: placements)
    }
}

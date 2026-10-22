import BasaltBackends
import BasaltCore
import Foundation

/// A checkpoint every weight of which the test chose.
///
/// The refusal fixtures in `BasaltCoreTests` need only names and shapes, because
/// a refusal is a decision about what a file *declares*. Proving that a term is
/// **applied** needs the opposite: numbers the test can recompute from, so that
/// the block's output can be compared against arithmetic written out by hand
/// rather than against itself.
///
/// The whole model is written to one temporary file and mapped, because
/// ``ModelWeights`` reaches its bytes through ``MappedFile`` and nothing here is
/// worth special-casing to avoid a 4 KiB write.
struct HandBuiltModel {
    /// One named tensor and the fp32 values it holds, innermost extent first.
    struct Tensor {
        let name: String
        let shape: [Int]
        let values: [Float]
    }

    let architecture: ArchitectureMetadata
    private(set) var tensors: [Tensor] = []

    init(
        width: Int, heads: Int, keyValueHeads: Int, headDimension: Int, feedForward: Int,
        layers: Int = 1, ropeTheta: Float = 10_000, normEpsilon: Float = 1e-5,
        pairing: RotaryPairing = .interleaved, contextLength: Int = 4096,
        architecture family: String = "handbuilt", vocabularySize: Int = 32,
        ropeDimension: Int? = nil, attentionOutputGate: Bool = false, hybrid: HybridLayout? = nil
    ) {
        architecture = ArchitectureMetadata(
            architecture: family,
            layerCount: layers,
            embeddingDimension: width,
            feedForwardDimension: feedForward,
            headCount: heads,
            keyValueHeadCount: keyValueHeads,
            headDimension: headDimension,
            vocabularySize: vocabularySize,
            contextLength: contextLength,
            normEpsilon: normEpsilon,
            ropeTheta: ropeTheta,
            ropePairing: pairing,
            activation: .silu,
            tiesWordEmbeddings: false,
            ropeDimension: ropeDimension,
            attentionOutputGate: attentionOutputGate,
            hybrid: hybrid)
    }

    /// Adds one tensor, replacing any tensor of the same name.
    ///
    /// - Complexity: O(*tensors*).
    mutating func set(_ name: String, shape: [Int], values: [Float]) {
        tensors.removeAll { $0.name == name }
        tensors.append(Tensor(name: name, shape: shape, values: values))
    }

    /// Adds the nine tensors one llama block needs, filled pseudo-randomly.
    ///
    /// The gains are centred on one rather than on zero: a normalisation whose
    /// gain averaged zero would collapse the residual stream and every
    /// comparison downstream of it would be a comparison of noise.
    ///
    /// - Complexity: O(*weights*).
    mutating func addBlock(_ index: Int, seed: UInt64) {
        let width = architecture.embeddingDimension
        let queryWidth = architecture.headCount * architecture.headDimension
        let keyWidth = architecture.keyValueHeadCount * architecture.headDimension
        let feedForward = architecture.feedForwardDimension
        func random(_ count: Int, _ offset: UInt64, scale: Float = 0.5) -> [Float] {
            TensorFixtures.values(count: count, seed: seed &+ offset, scale: scale)
        }
        func gains(_ count: Int, _ offset: UInt64) -> [Float] {
            random(count, offset, scale: 0.3).map { 1 + $0 }
        }
        set("blk.\(index).attn_norm.weight", shape: [width], values: gains(width, 1))
        set(
            "blk.\(index).attn_q.weight", shape: [width, queryWidth],
            values: random(width * queryWidth, 2))
        set(
            "blk.\(index).attn_k.weight", shape: [width, keyWidth],
            values: random(width * keyWidth, 3))
        set(
            "blk.\(index).attn_v.weight", shape: [width, keyWidth],
            values: random(width * keyWidth, 4))
        set(
            "blk.\(index).attn_output.weight", shape: [queryWidth, width],
            values: random(queryWidth * width, 5))
        set("blk.\(index).ffn_norm.weight", shape: [width], values: gains(width, 6))
        set(
            "blk.\(index).ffn_gate.weight", shape: [width, feedForward],
            values: random(width * feedForward, 7))
        set(
            "blk.\(index).ffn_up.weight", shape: [width, feedForward],
            values: random(width * feedForward, 8))
        set(
            "blk.\(index).ffn_down.weight", shape: [feedForward, width],
            values: random(feedForward * width, 9))
    }

    /// The `n` by `n` identity, in the layout a projection's weights use: `n`
    /// rows of `n`, row `j` selecting input `j`.
    static func identity(_ n: Int) -> [Float] {
        var values = [Float](repeating: 0, count: n * n)
        for index in 0 ..< n { values[index * n + index] = 1 }
        return values
    }

    /// Writes the tensors to a temporary file and maps them.
    ///
    /// - Throws: whatever mapping or descriptor construction throws.
    /// - Complexity: O(*weights*), one write and one map.
    func build(metadata: [(String, MetadataValue)] = []) throws -> ModelWeights {
        var bytes = Data()
        var placements: [TensorPlacement] = []
        var offsets: [(Tensor, Int)] = []
        for tensor in tensors {
            offsets.append((tensor, bytes.count))
            for value in tensor.values {
                var pattern = value.bitPattern.littleEndian
                for _ in 0 ..< 4 {
                    bytes.append(UInt8(truncatingIfNeeded: pattern))
                    pattern >>= 8
                }
            }
        }
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("basalt-handbuilt-\(UUID().uuidString).bin")
        try bytes.write(to: url)
        let file = try MappedFile(contentsOf: url)
        try? FileManager.default.removeItem(at: url)

        for (tensor, offset) in offsets {
            placements.append(
                TensorPlacement(
                    descriptor: try TensorDescriptor(
                        name: tensor.name, shape: try TensorShape(tensor.shape),
                        quantisation: .none(.float32), dataOffset: offset),
                    file: file, baseOffset: 0))
        }
        return ModelWeights(
            format: "handbuilt",
            sourcePath: url.path,
            architecture: architecture,
            tokenizer: .absent,
            metadata: ModelMetadata(metadata),
            placements: placements)
    }
}

/// Root-mean-square normalisation, transcribed from its definition for tests
/// that need to predict what a block will produce.
///
/// Written here rather than reached for through ``ReferenceBackend`` so that a
/// test's expectation and the block's arithmetic do not share a call — the
/// oracle for "the term was applied" has to be independent of the term.
///
/// `values`: one row.
/// `gain`: one gain per element, or `nil` for a bare normalisation.
/// `Complexity`: O(*n*).
func rootMeanSquareNormalise(
    _ values: [Float], gain: [Float]? = nil, epsilon: Float = 1e-5
) -> [Float] {
    guard !values.isEmpty else { return values }
    var sumOfSquares: Float = 0
    for value in values { sumOfSquares += value * value }
    let scale = 1 / (sumOfSquares / Float(values.count) + epsilon).squareRoot()
    return values.enumerated().map { $0.element * scale * (gain?[$0.offset] ?? 1) }
}

/// One head vector through the rotary embedding, as a block's own kernel would
/// do it.
///
/// Reached for through ``ReferenceBackend`` rather than transcribed, because
/// the questions these tests ask about the rotation are all about *order* —
/// what happens before it and what happens after — and never about the rotation
/// itself, which ``ReferenceBackendElementwiseTests`` already pins against its
/// definition.
///
/// - Complexity: O(*headDimension*).
func rotatedHead(
    _ values: [Float], position: Int, headDimension: Int, theta: Float = 10_000
) throws -> [Float] {
    let request = try RotaryRequest(
        input: try TensorFixtures.float32(values, shape: [headDimension, 1]),
        headDimension: headDimension, headCount: 1, positions: [position],
        theta: theta, pairing: .interleaved)
    var output = MutableTensor(dataType: .float32, shape: try TensorShape([headDimension, 1]))
    try ReferenceBackend().rotaryEmbedding(request, into: &output)
    return try output.toFloat32Array()
}

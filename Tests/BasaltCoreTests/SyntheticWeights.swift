import Foundation

@testable import BasaltCore

/// A checkpoint that exists only as names, shapes and header keys.
///
/// The architectural refusals are decisions about *what a file declares*, not
/// about what its weights hold, so testing them against a 100 MB download would
/// be testing the download. This builds a ``ModelWeights`` whose tensors are all
/// real enough to be named and none of which is ever read — which is exactly the
/// surface ``ArchitectureSupport`` inspects.
enum SyntheticWeights {
    /// One mapping, shared by every placement. Its contents are irrelevant: the
    /// refusals are header decisions and never fault a page.
    private static let backing: MappedFile? = {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("basalt-synthetic-weights.bin")
        if !FileManager.default.fileExists(atPath: url.path) {
            try? Data(count: 1 << 16).write(to: url)
        }
        return try? MappedFile(contentsOf: url)
    }()

    /// A llama-shaped checkpoint, plus whatever extra tensors and keys a test
    /// wants to add to it.
    ///
    /// `architecture`: the family name, which prefixes every GGUF key.
    /// `layers`: how many blocks to name.
    /// `extraTensors`: names to add on top of the nine per block.
    /// `withoutTensors`: names to take *away* from the nine. The only way to
    /// build a checkpoint that is shaped unlike a llama rather than shaped
    /// like one with extras, which is what a post-normalised family is: it
    /// is defined by the tensor it does not ship.
    /// `metadata`: header keys to add.
    static func llama(
        architecture: String = "llama",
        layers: Int = 2,
        headDimension: Int = 16,
        contextLength: Int = 4096,
        vocabularySize: Int = 32,
        ropeTheta: Float = 10000,
        tiesWordEmbeddings: Bool = false,
        sparsity: SparseActivation? = nil,
        layerAttention: [AttentionLayerGeometry]? = nil,
        extraTensors: [String] = [],
        withoutTensors: Set<String> = [],
        metadata: [(String, MetadataValue)] = []
    ) throws -> ModelWeights {
        guard let file = backing else { throw SyntheticFixtureError.unavailable }
        let width = 64
        var names = ["token_embd.weight", "output_norm.weight"]
        for layer in 0 ..< layers {
            names += [
                "blk.\(layer).attn_norm.weight", "blk.\(layer).attn_q.weight",
                "blk.\(layer).attn_k.weight", "blk.\(layer).attn_v.weight",
                "blk.\(layer).attn_output.weight", "blk.\(layer).ffn_norm.weight",
                "blk.\(layer).ffn_gate.weight", "blk.\(layer).ffn_up.weight",
                "blk.\(layer).ffn_down.weight"
            ]
        }
        names.removeAll(where: withoutTensors.contains)
        names += extraTensors

        var placements: [TensorPlacement] = []
        for name in names {
            // Only tensors whose declared shape is actually read get a real
            // layout. The embedding is one: one row per token. The query and
            // key normalisation gains became another when the runtime started
            // resolving their width from the tensor — `headDimension` long is
            // the per-head form, against `heads * headDimension` for the
            // whole-projection one OLMo 2 ships.
            let dimensions: [Int]
            if name == "token_embd.weight" {
                dimensions = [width, vocabularySize]
            } else if name.hasSuffix("attn_q_norm.weight") || name.hasSuffix("attn_k_norm.weight") {
                dimensions = [headDimension, 1]
            } else {
                dimensions = [4, 1]
            }
            placements.append(
                TensorPlacement(
                    descriptor: try TensorDescriptor(
                        name: name, shape: try TensorShape(dimensions),
                        quantisation: .none(.float32), dataOffset: 0),
                    file: file, baseOffset: 0))
        }

        return ModelWeights(
            format: "synthetic",
            sourcePath: "/dev/null",
            architecture: ArchitectureMetadata(
                architecture: architecture,
                layerCount: layers,
                embeddingDimension: width,
                feedForwardDimension: width * 2,
                headCount: 4,
                keyValueHeadCount: 4,
                headDimension: headDimension,
                vocabularySize: vocabularySize,
                contextLength: contextLength,
                normEpsilon: 1e-5,
                ropeTheta: ropeTheta,
                ropePairing: .interleaved,
                activation: .silu,
                tiesWordEmbeddings: tiesWordEmbeddings,
                sparsity: sparsity, layerAttention: layerAttention),
            tokenizer: .absent,
            metadata: ModelMetadata(metadata),
            placements: placements)
    }
}

/// The one way building a synthetic checkpoint can fail: the temporary file
/// backing every placement could not be mapped.
enum SyntheticFixtureError: Error { case unavailable }

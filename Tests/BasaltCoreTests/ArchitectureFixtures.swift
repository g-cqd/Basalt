@testable import BasaltCore

/// Model shapes for tests that care about two or three of the numbers and not
/// about the other twelve.
///
/// Built with defaults rather than with a literal at every call site, so a test
/// asserting something about grouped-query attention says only what the head
/// counts are and a reader can see immediately which numbers are load-bearing.
enum ArchitectureFixtures {
    static func metadata(
        layerCount: Int = 1,
        embeddingDimension: Int = 64,
        headCount: Int = 4,
        keyValueHeadCount: Int = 4,
        headDimension: Int = 16,
        hybrid: HybridLayout? = nil,
        layerAttention: [AttentionLayerGeometry]? = nil
    ) -> ArchitectureMetadata {
        ArchitectureMetadata(
            architecture: "test",
            layerCount: layerCount,
            embeddingDimension: embeddingDimension,
            feedForwardDimension: embeddingDimension * 2,
            headCount: headCount,
            keyValueHeadCount: keyValueHeadCount,
            headDimension: headDimension,
            vocabularySize: 32,
            contextLength: 4096,
            normEpsilon: 1e-5,
            ropeTheta: 10000,
            ropePairing: .interleaved,
            activation: .silu,
            tiesWordEmbeddings: false, hybrid: hybrid, layerAttention: layerAttention)
    }
}

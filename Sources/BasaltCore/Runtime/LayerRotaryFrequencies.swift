/// The frequency series each block rotates by, for checkpoints that don't give every block the same one (e.g. Gemma 3/4 alternate short-window and global blocks at different bases). The pattern is read from the header, never assumed: a base placed on the wrong blocks is worse than no per-block base, since it still produces fluent text.
public struct LayerRotaryFrequencies: Sendable, Hashable {
    /// The series the blocks that attend over the whole cache turn by.
    public let global: [Float]

    /// The base ``global`` was derived from — `rope_theta`.
    public let globalBase: Float

    /// `nil` when every block turns by ``global``.
    public let local: [Float]?

    public let localBase: Float?

    /// `true` where the block attends locally; empty outside the Gemma 3 family.
    public let localLayers: [Bool]

    public var variesByLayer: Bool { local != nil }

    public func table(ofLayer layer: Int) -> [Float] {
        guard let local, isLocal(layer) else { return global }
        return local
    }

    /// Carried beside ``table(ofLayer:)`` since ``RotaryRequest`` takes both; the two disagreeing would be a rotation that changes depending on which backend ran it.
    public func base(ofLayer layer: Int) -> Float {
        guard let localBase, isLocal(layer) else { return globalBase }
        return localBase
    }

    public func isLocal(_ layer: Int) -> Bool {
        layer >= 0 && layer < localLayers.count && localLayers[layer]
    }

    public init(uniform frequencies: [Float], base: Float) {
        self.global = frequencies
        self.globalBase = base
        self.local = nil
        self.localBase = nil
        self.localLayers = []
    }

    /// Refuses (``EngineError/unsupportedArchitecture(feature:detail:)``) when the header states a second rotary base but doesn't say which blocks get it, or doesn't say whether the long-context scheme applies to them.
    init(
        frequencies: [Float], metadata: ModelMetadata, key: (String) -> String,
        architecture: ArchitectureMetadata, scaling: RotaryScaling
    ) throws(EngineError) {
        let base = architecture.ropeTheta
        var series: [Float]?
        var secondBase: Float?
        var pattern: [Bool] = []

        if let declared = metadata.first(of: [
            key("rope.freq_base_swa"), key("rope.local_freq_base"), "rope_local_base_freq"
        ])?
        .floatValue, declared > 0, declared != base {
            guard
                let flags = Self.localLayers(
                    metadata: metadata, key: key, layerCount: architecture.layerCount)
            else {
                throw EngineError.unsupportedArchitecture(
                    feature: "per-layer rotary bases",
                    detail:
                        "\(key("rope.freq_base_swa")) is \(declared) against a base of \(base), so "
                        + "some blocks turn by one series and some by the other — and nothing in "
                        + "the header says which. \(key("attention.sliding_window_pattern")) is "
                        + "what states it; without it, placing the second base is a guess, and a "
                        + "base on the wrong blocks is wrong on the blocks that were right")
            }
            // Refused rather than applied to both tables or one of them: whether the local blocks are stretched too is a fact llama.cpp's converter states in a comment, not in the file, and the two readings differ by the whole scaling factor.
            guard scaling == .none else {
                throw EngineError.unsupportedArchitecture(
                    feature: "per-layer rotary bases",
                    detail:
                        "the checkpoint states a second rotary base of \(declared) and a "
                        + "\(scaling) long-context scheme, and does not state whether the scheme "
                        + "stretches the blocks that use the second base. Stretching them and not "
                        + "stretching them are both fluent and only one is the model")
            }
            series = RotaryScaling.none.inverseFrequencies(
                headDimension: architecture.ropeDimension, theta: declared)
            secondBase = declared
            pattern = flags
        }

        self.global = frequencies
        self.globalBase = base
        self.local = series
        self.localBase = secondBase
        self.localLayers = pattern
    }

    /// Reads any of three spellings a checkpoint may use (a per-block flag array, a Hugging Face period, or `transformers`' layer-type strings). A pattern of the wrong length is treated as unreadable rather than padded.
    private static func localLayers(
        metadata: ModelMetadata, key: (String) -> String, layerCount: Int
    ) -> [Bool]? {
        let keys = [key("attention.sliding_window_pattern"), "sliding_window_pattern"]
        if let value = metadata.first(of: keys) {
            if let flags = value.intArrayValue, flags.count == layerCount {
                return flags.map { $0 != 0 }
            }
            if value.arrayValue == nil, let period = value.intValue, period > 0 {
                return (0 ..< layerCount).map { $0 % period < period - 1 }
            }
        }
        if let types = metadata.first(of: [key("attention.layer_types"), "layer_types"])?
            .stringArrayValue, types.count == layerCount
        {
            return types.map { $0.lowercased().contains("sliding") }
        }
        return nil
    }
}

/// The frequency series each block rotates by, for the checkpoints that do not
/// give every block the same one.
///
/// **Why one number per model is not enough any more.** Gemma 3 and Gemma 4
/// alternate two kinds of block — five that attend over a short window, then one
/// that attends over everything — and they rotate by *different bases*: 10 000
/// on the local blocks and 1 000 000 on the global ones. The Gemma 4 E4B
/// checkpoint states both, under `gemma4.rope.freq_base` and
/// `gemma4.rope.freq_base_swa`, and states which blocks are which under
/// `gemma4.attention.sliding_window_pattern`.
///
/// A runtime carrying one base runs five sixths of the stack at a wavelength a
/// hundred times too long. Nothing about that fails: the rotation is still
/// orthogonal, every head still has unit norm, every activation is still finite.
/// What changes is how far apart two tokens have to be before the model treats
/// them as far apart — which is the model's sense of distance, in the blocks
/// that were trained to have the shortest one.
///
/// ### The pattern is read, never assumed
/// llama.cpp hardcodes `set_swa_pattern(6)` for the Gemma 3 family, and that is
/// a fact about Gemma 3 rather than a fact about transformers. Here the pattern
/// comes from the header or the checkpoint is refused, because a base placed on
/// the wrong blocks is worse than no per-block base at all: it is wrong on the
/// blocks that were right and right on the blocks that were wrong, and it still
/// produces fluent text.
public struct LayerRotaryFrequencies: Sendable, Hashable {
    /// The series the blocks that attend over the whole cache turn by.
    public let global: [Float]

    /// The base ``global`` was derived from — `rope_theta`.
    public let globalBase: Float

    /// The series the local blocks turn by, or `nil` when every block turns by
    /// ``global``.
    public let local: [Float]?

    /// The base ``local`` was derived from.
    public let localBase: Float?

    /// One flag per block, `true` where the block attends locally. Empty when
    /// the checkpoint turns every block by the same series, which is every
    /// checkpoint outside the Gemma 3 family.
    public let localLayers: [Bool]

    /// Whether two blocks of this model can rotate by different angles.
    ///
    /// Worth asking as a single question because it is what a caller that
    /// *shares* a rotation across blocks — the compiled region does — has to
    /// check before sharing it.
    public var variesByLayer: Bool { local != nil }

    /// The series block `layer` turns by.
    ///
    /// - Complexity: O(1); the tables are built once at load.
    public func table(ofLayer layer: Int) -> [Float] {
        guard let local, isLocal(layer) else { return global }
        return local
    }

    /// The base block `layer` turns by.
    ///
    /// Carried beside ``table(ofLayer:)`` because ``RotaryRequest`` takes both:
    /// the table is what a kernel uses, and the base is what it falls back to
    /// when a caller passes no table. The two disagreeing would be a rotation
    /// that changes depending on which backend ran it.
    ///
    /// - Complexity: O(1).
    public func base(ofLayer layer: Int) -> Float {
        guard let localBase, isLocal(layer) else { return globalBase }
        return localBase
    }

    /// Whether block `layer` is one of the local ones.
    ///
    /// - Complexity: O(1).
    public func isLocal(_ layer: Int) -> Bool {
        layer >= 0 && layer < localLayers.count && localLayers[layer]
    }

    /// Every block turning by the same series, which is the ordinary case.
    ///
    /// - Complexity: O(1).
    public init(uniform frequencies: [Float], base: Float) {
        self.global = frequencies
        self.globalBase = base
        self.local = nil
        self.localBase = nil
        self.localLayers = []
    }

    /// Reads whatever the header says about a second rotary base.
    ///
    /// - Parameters:
    ///   - frequencies: the global blocks' series, already scaled by whatever
    ///     scheme the checkpoint declared and already divided by any
    ///     precomputed per-pair multipliers it ships.
    ///   - metadata: the checkpoint's whole header.
    ///   - key: prefixes a suffix with the architecture family, for GGUF's
    ///     namespaced keys.
    ///   - scaling: the scheme the checkpoint declared, consulted only to
    ///     *refuse* — see below.
    /// - Throws: ``EngineError/unsupportedArchitecture(feature:detail:)`` under
    ///   the wording `per-layer rotary bases`, when the header states a second
    ///   base and either does not say which blocks get it or does not say
    ///   whether the long-context scheme applies to them.
    /// - Complexity: O(*layers*) plus O(*headDimension*) to derive the second
    ///   table, once per model.
    init(
        frequencies: [Float], metadata: ModelMetadata, key: (String) -> String,
        architecture: ArchitectureMetadata, scaling: RotaryScaling
    ) throws(EngineError) {
        let base = architecture.ropeTheta
        var series: [Float]?
        var secondBase: Float?
        var pattern: [Bool] = []

        if let declared = metadata.first(of: [
            key("rope.freq_base_swa"), key("rope.local_freq_base"), "rope_local_base_freq",
        ])?.floatValue, declared > 0, declared != base {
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
            // The scheme is refused rather than applied to both tables or to one
            // of them. llama.cpp answers this for Gemma 3 by setting
            // `rope_freq_scale_train_swa = 1.0f` — its local blocks are not
            // stretched — and its converter says so in a comment rather than in
            // the file: "this rope_scaling is only applied for global layers". A
            // comment in another project's source is not a checkpoint stating a
            // fact, and the two readings differ by the whole scaling factor on
            // the blocks with the shortest memory. So this is named instead of
            // chosen.
            guard scaling == .none else {
                throw EngineError.unsupportedArchitecture(
                    feature: "per-layer rotary bases",
                    detail:
                        "the checkpoint states a second rotary base of \(declared) and a "
                        + "\(scaling) long-context scheme, and does not state whether the scheme "
                        + "stretches the blocks that use the second base. Stretching them and not "
                        + "stretching them are both fluent and only one is the model")
            }
            // Derived from the base alone, which is what the guard above just
            // established: nothing here is stretched.
            series = RotaryScaling.none.inverseFrequencies(
                headDimension: architecture.headDimension, theta: declared)
            secondBase = declared
            pattern = flags
        }

        self.global = frequencies
        self.globalBase = base
        self.local = series
        self.localBase = secondBase
        self.localLayers = pattern
    }

    /// Which blocks attend locally, as the header states it, or `nil` when it
    /// does not.
    ///
    /// Three spellings, because three exist and a converter that mixes them
    /// then still loads:
    ///
    /// - An array of one flag per block, which is what a current GGUF writes
    ///   (`[true, true, true, true, true, false]` repeating, in the E4B
    ///   checkpoint on which this was read).
    /// - A single integer *period*, which is what a Hugging Face config writes.
    ///   `layer % period < period - 1` is local, matching llama.cpp's
    ///   `set_swa_pattern` — so a period of six gives five local blocks and then
    ///   a global one, which is the array above.
    /// - An array of layer *types*, which recent `transformers` writes as
    ///   `sliding_attention` and `full_attention`.
    ///
    /// - Returns: `layerCount` flags, or `nil` if no spelling produced exactly
    ///   that many. A pattern of the wrong length is treated as unreadable
    ///   rather than padded: a checkpoint whose pattern and block count
    ///   disagree is one where somebody's assumption is already wrong.
    /// - Complexity: O(*layers*).
    private static func localLayers(
        metadata: ModelMetadata, key: (String) -> String, layerCount: Int
    ) -> [Bool]? {
        let keys = [key("attention.sliding_window_pattern"), "sliding_window_pattern"]
        if let value = metadata.first(of: keys) {
            if let flags = value.intArrayValue, flags.count == layerCount {
                return flags.map { $0 != 0 }
            }
            if value.arrayValue == nil, let period = value.intValue, period > 0 {
                return (0..<layerCount).map { $0 % period < period - 1 }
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

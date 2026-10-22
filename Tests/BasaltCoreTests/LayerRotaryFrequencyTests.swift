import Testing

@testable import BasaltCore

/// Gemma 3 and Gemma 4 turn their local blocks by a base of 10 000 and their
/// global blocks by 1 000 000, and say which is which in the header.
///
/// The keys and the values here were read out of the Gemma 4 E4B checkpoint on
/// this machine rather than remembered: `gemma4.rope.freq_base` is 1 000 000,
/// `gemma4.rope.freq_base_swa` is 10 000, and
/// `gemma4.attention.sliding_window_pattern` is forty-two booleans reading
/// `[true, true, true, true, true, false]` seven times over. That is the shape
/// this suite is written against.
///
/// What makes it worth a suite rather than a line is that placing the second
/// base *badly* is worse than not having one. A runtime that turned every block
/// by the global base would give five sixths of the stack a wavelength a hundred
/// times too long; one that read the pattern upside down would give the right
/// base to the wrong blocks. Neither crashes, neither produces a NaN, and both
/// write English.
@Suite("Per-layer rotary bases")
struct LayerRotaryFrequencyTests {
    /// A gemma3 checkpoint stating whatever the caller wants about its rotation.
    private func weights(
        layers: Int = 6, theta: Float = 1_000_000, extra: [(String, MetadataValue)]
    ) throws -> ModelWeights {
        try SyntheticWeights.llama(
            architecture: "gemma3", layers: layers, headDimension: 16, ropeTheta: theta,
            metadata: extra)
    }

    private func rotary(
        layers: Int = 6, extra: [(String, MetadataValue)]
    ) throws -> LayerRotaryFrequencies {
        try ArchitectureSupport(of: try weights(layers: layers, extra: extra)).rotary
    }

    // MARK: - Reading the pattern

    @Test func `a flag per block places the two bases exactly where the header says`() throws {
        // The spelling a current GGUF writes, and the one the E4B checkpoint on
        // this machine uses. `true` is the local block.
        let sut = try rotary(extra: [
            ("gemma3.rope.freq_base_swa", .float(10_000)),
            (
                "gemma3.attention.sliding_window_pattern",
                .array([
                    .boolean(true), .boolean(true), .boolean(true), .boolean(true),
                    .boolean(true), .boolean(false)
                ])
            )
        ])
        #expect(sut.variesByLayer)
        #expect(sut.globalBase == 1_000_000)
        #expect(sut.localBase == 10_000)
        for layer in 0 ..< 5 {
            #expect(sut.isLocal(layer), "block \(layer) should be a local one")
            #expect(sut.base(ofLayer: layer) == 10_000)
        }
        #expect(!sut.isLocal(5), "the sixth block attends over everything")
        #expect(sut.base(ofLayer: 5) == 1_000_000)
        // Two different tables, not one table handed out twice.
        #expect(sut.table(ofLayer: 0) != sut.table(ofLayer: 5))
        #expect(sut.table(ofLayer: 5) == sut.global)
    }

    @Test func `a period means the same blocks a flag array would have named`() throws {
        // What a Hugging Face config writes: one integer. llama.cpp turns it into
        // flags with `il % n < n - 1`, which for six gives five local blocks and
        // then a global one — the array in the test above. The two spellings
        // agreeing is the point: a converter that wrote one and a runtime that
        // read the other must not disagree about which block is which.
        let fromPeriod = try rotary(extra: [
            ("gemma3.rope.freq_base_swa", .float(10_000)),
            ("gemma3.attention.sliding_window_pattern", .integer(6))
        ])
        #expect(fromPeriod.localLayers == [true, true, true, true, true, false])
        // And off the end of one period, so that a period is not just a way of
        // spelling the first six.
        let twelve = try rotary(
            layers: 12,
            extra: [
                ("gemma3.rope.freq_base_swa", .float(10_000)),
                ("gemma3.attention.sliding_window_pattern", .integer(6))
            ])
        #expect(
            twelve.localLayers == [true, true, true, true, true, false] + [
                true, true, true, true, true, false
            ])
    }

    @Test func `layer types name the same blocks in words`() throws {
        // What a recent `transformers` writes. Same question, third vocabulary.
        let sut = try rotary(
            layers: 3,
            extra: [
                ("rope_local_base_freq", .float(10_000)),
                (
                    "layer_types",
                    .array([
                        .string("sliding_attention"), .string("sliding_attention"),
                        .string("full_attention")
                    ])
                )
            ])
        #expect(sut.localLayers == [true, true, false])
        #expect(sut.base(ofLayer: 1) == 10_000)
        #expect(sut.base(ofLayer: 2) == 1_000_000)
    }

    @Test func `a pattern of the wrong length is unreadable rather than padded`() throws {
        // A checkpoint whose pattern names four blocks and whose header declares
        // six is one where somebody's assumption is already wrong. Padding it
        // would place the second base on blocks nobody named.
        #expect(throws: EngineError.self) {
            _ = try rotary(extra: [
                ("gemma3.rope.freq_base_swa", .float(10_000)),
                (
                    "gemma3.attention.sliding_window_pattern",
                    .array([.boolean(true), .boolean(true), .boolean(true), .boolean(false)])
                )
            ])
        }
    }

    // MARK: - Refusing

    @Test func `a second base nobody placed is refused rather than guessed`() throws {
        // llama.cpp hardcodes a period of six for the Gemma 3 family, which is a
        // fact about Gemma 3 rather than a fact about transformers. Reading it
        // out of the header or refusing is the only version of this that stays
        // true for the next family.
        do {
            _ = try rotary(extra: [("gemma3.rope.freq_base_swa", .float(10_000))])
            Issue.record("a second base with no pattern was accepted")
        } catch let error as EngineError {
            guard case .unsupportedArchitecture(let feature, _) = error else {
                Issue.record("wrong error: \(error)")
                return
            }
            #expect(feature == "per-layer rotary bases")
        }
    }

    @Test func `a second base beside a stretching scheme is refused`() throws {
        // Gemma 3's larger checkpoints declare a linear factor, and llama.cpp's
        // converter says in a comment — not in the file — that it applies to the
        // global blocks only. Stretching the local blocks and not stretching
        // them differ by the whole factor on the blocks with the shortest
        // memory, and the header does not choose between them.
        do {
            _ = try rotary(extra: [
                ("gemma3.rope.freq_base_swa", .float(10_000)),
                ("gemma3.attention.sliding_window_pattern", .integer(6)),
                ("gemma3.rope.scaling.type", .string("linear")),
                ("gemma3.rope.scaling.factor", .float(8))
            ])
            Issue.record("a stretched checkpoint with two bases was accepted")
        } catch let error as EngineError {
            guard case .unsupportedArchitecture(let feature, _) = error else {
                Issue.record("wrong error: \(error)")
                return
            }
            #expect(feature == "per-layer rotary bases")
        }
    }

    // MARK: - Not per-layer

    @Test func `a checkpoint that states one base twice is not a per-layer model`() throws {
        // Restating the same number is not a second base, and a runtime that
        // treated it as one would build two identical tables and a pattern
        // requirement out of nothing — then refuse a checkpoint it runs
        // perfectly well for want of a `sliding_window_pattern` that changes
        // no arithmetic.
        let sut = try rotary(extra: [("gemma3.rope.freq_base_swa", .float(1_000_000))])
        #expect(!sut.variesByLayer)
        #expect(sut.localLayers.isEmpty)
        #expect(sut.table(ofLayer: 0) == sut.global)
        #expect(sut.base(ofLayer: 4) == 1_000_000)
    }

    @Test func `every other family turns every block by one series`() throws {
        for family in ["llama", "qwen2", "mistral", "phi3"] {
            let sut = try ArchitectureSupport(
                of: try SyntheticWeights.llama(architecture: family)
            )
            .rotary
            #expect(!sut.variesByLayer, "\(family)")
            #expect(sut.table(ofLayer: 0) == sut.global, "\(family)")
        }
    }

    @Test func `a region that shares one rotation declines a model with two`() throws {
        // The four rotation tables a compiled region builds are filled once per
        // step from one frequency series and read by every block. That is the
        // same computation the blocks do only while every block turns by that
        // series. Declined by name rather than shared anyway, and the model
        // keeps the per-operation path — where each block carries its own.
        let sut = try weights(
            extra: [
                ("gemma3.rope.freq_base_swa", .float(10_000)),
                ("gemma3.attention.sliding_window_pattern", .integer(6))
            ])
        let support = try ArchitectureSupport(of: sut)
        #expect(support.rotary.variesByLayer)
        do {
            _ = try DecodeGraph.lower(
                of: sut, support: support, layerCount: 6,
                outputNorm: "output_norm.weight", head: nil)
            Issue.record("the region was built and would have shared one rotation")
        } catch {
            guard case .unsupportedArchitecture(let feature, _) = error else {
                Issue.record("lowered and failed for another reason: \(error)")
                return
            }
            #expect(feature == "per-layer rotary bases in a compiled region")
        }
    }
}

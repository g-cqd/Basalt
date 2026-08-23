import Testing

@testable import BasaltCore

/// Every one of these checkpoints would load, resolve all its tensors, run
/// without a NaN, and produce fluent text that means the wrong thing — because
/// this runtime would have silently dropped a term from its arithmetic. There is
/// no downstream test for that, which is why each of them has to be refused
/// here, by name, before a token is generated.
@Suite("Architecture support")
struct ArchitectureSupportTests {
    /// The feature a refusal named, or `nil` if it did not refuse.
    private func refusal(_ weights: ModelWeights) -> String? {
        do {
            _ = try ArchitectureSupport(of: weights)
            return nil
        } catch {
            guard case .unsupportedArchitecture(let feature, _) = error else {
                return "wrong error: \(error)"
            }
            return feature
        }
    }

    @Test func `a plain llama is accepted and gets an unscaled frequency series`() throws {
        let weights = try SyntheticWeights.llama()
        let sut = try ArchitectureSupport(of: weights)
        #expect(sut.scaling == .none)
        #expect(sut.inverseFrequencies.count == weights.architecture.headDimension / 2)
        #expect(sut.inverseFrequencies[0] == 1)
    }

    // MARK: - Refused because a tensor gives it away

    @Test(
        arguments: [
            ("blk.0.attn_q_norm.weight", "QK normalisation"),
            ("model.layers.0.self_attn.k_norm.weight", "QK normalisation"),
            ("blk.0.ffn_gate_inp.weight", "mixture-of-experts routing"),
            ("blk.0.attn_norm.bias", "layer normalisation with a bias"),
        ])
    func `a tensor this runtime would ignore is a refusal`(
        tensor: String, feature: String
    ) throws {
        // The tensor is the announcement. A Qwen2 export says nothing in its
        // header about attention biases and a Gemma3 says nothing about QK
        // normalisation; both simply ship the tensor, and a runtime that
        // resolved only the nine it knows about would never notice.
        let weights = try SyntheticWeights.llama(extraTensors: [tensor])
        #expect(refusal(weights) == feature, "\(tensor) was not refused as \(feature)")
    }

    @Test(
        arguments: [
            "blk.1.post_attention_norm.weight", "blk.0.ffn_post_norm.weight",
            "blk.0.post_ffw_norm.weight", "model.layers.0.post_feedforward_layernorm.weight",
            "blk.1.attn_q.bias", "blk.0.attn_output.bias", "blk.0.ffn_up.bias",
            "model.layers.0.self_attn.k_proj.bias", "model.layers.1.mlp.down_proj.bias",
        ])
    func `a term the block now computes is run rather than refused`(tensor: String) throws {
        // The refusals these replace were never about the tensor being
        // unreadable — they were about the block having nowhere to put it. It
        // has somewhere now, so presence is an instruction rather than a wall.
        let weights = try SyntheticWeights.llama(extraTensors: [tensor])
        #expect(refusal(weights) == nil, "\(tensor) is implemented and was still refused")
    }

    @Test func `the last block is checked, not just the first`() throws {
        // Gemma3 alternates local and global attention and a mixture of experts
        // routes per layer, so a checkpoint can be an ordinary llama for its
        // first block and not for its eleventh. Checking block zero and
        // stopping is the bug this asserts against.
        let weights = try SyntheticWeights.llama(
            layers: 6, extraTensors: ["blk.5.attn_q_norm.weight"])
        #expect(refusal(weights) == "QK normalisation")
    }

    // MARK: - Refused because the header says so

    @Test func `a sliding window in force is refused`() throws {
        let weights = try SyntheticWeights.llama(
            contextLength: 32768,
            metadata: [("llama.attention.sliding_window", .integer(4096))])
        #expect(refusal(weights) == "sliding-window attention")
    }

    @Test func `a window the checkpoint has switched off is not a refusal`() throws {
        // Qwen2 ships `sliding_window` alongside `use_sliding_window: false` and
        // attends over everything. Refusing it would reject a model this runtime
        // runs perfectly well, which is the other half of getting this right:
        // a gate that refuses too much is a gate nobody leaves on.
        let weights = try SyntheticWeights.llama(
            contextLength: 32768,
            metadata: [
                ("sliding_window", .integer(4096)), ("use_sliding_window", .boolean(false)),
            ])
        #expect(refusal(weights) == nil)
    }

    @Test func `a rotary dimension short of the head width is refused`() throws {
        let weights = try SyntheticWeights.llama(
            headDimension: 16, metadata: [("llama.rope.dimension_count", .integer(8))])
        #expect(refusal(weights) == "partial RoPE")
    }

    @Test func `logit softcapping is refused`() throws {
        let weights = try SyntheticWeights.llama(
            metadata: [("final_logit_softcapping", .float(30))])
        #expect(refusal(weights) == "logit softcapping")
    }

    @Test(
        arguments: [
            ("attention_bias", "attention bias"), ("mlp_bias", "feed-forward bias"),
        ])
    func `a bias the header promises and no block carries is refused`(
        key: String, feature: String
    ) throws {
        // The refusal that survives implementing the biases, and it points the
        // other way. A header that says its projections carry biases and a
        // checkpoint in which none can be found under either naming convention
        // means the file is incomplete or spells them a third way. Running it
        // would drop a term the header has just named, which is the whole
        // failure this type exists to catch.
        let weights = try SyntheticWeights.llama(metadata: [(key, .boolean(true))])
        #expect(refusal(weights) == feature)
    }

    @Test func `a declared bias whose tensors are present is run`() throws {
        let weights = try SyntheticWeights.llama(
            extraTensors: ["blk.0.attn_q.bias", "blk.0.ffn_gate.bias"],
            metadata: [("attention_bias", .boolean(true)), ("mlp_bias", .boolean(true))])
        #expect(refusal(weights) == nil)
    }

    @Test func `a mixture of experts is refused from its declared sparsity`() throws {
        let weights = try SyntheticWeights.llama(
            sparsity: SparseActivation(expertCount: 8, activeExpertCount: 2))
        #expect(refusal(weights) == "mixture-of-experts routing")
    }

    @Test func `a gemma is refused for the two terms it adds`() throws {
        // Gemma's differences are invisible in the tensor names: it has the same
        // nine per block under the same spellings, and adds a sqrt(d) scale on
        // the embeddings and two more normalisations. So the family name is the
        // only signal, and it is used.
        let weights = try SyntheticWeights.llama(architecture: "gemma3")
        #expect(refusal(weights) == "embedding scaling")
    }

    @Test func `an empty vocabulary is refused rather than sampled from`() throws {
        let weights = try SyntheticWeights.llama(vocabularySize: 0)
        #expect(refusal(weights) == "an empty vocabulary")
    }

    // MARK: - The escape hatch

    @Test func `a caller may state the scaling a header could not express`() throws {
        // The honest answer to a loader that flattened `rope_scaling` past
        // recognition: refuse to guess, and let a caller that knows say so.
        let opaque = try SyntheticWeights.llama(
            metadata: [("rope_scaling", .array([.float(32), .float(4)]))])
        #expect(refusal(opaque) == "RoPE scaling")

        let stated = RotaryScaling.llama3(
            factor: 32, lowFrequencyFactor: 1, highFrequencyFactor: 4,
            originalContextLength: 8192)
        let sut = try ArchitectureSupport(of: opaque, scaling: stated)
        #expect(sut.scaling == stated)
        #expect(
            sut.inverseFrequencies
                == stated.inverseFrequencies(
                    headDimension: opaque.architecture.headDimension,
                    theta: opaque.architecture.ropeTheta))
    }

    @Test func `the refusable list names every feature the suite checks`() {
        // A cheap guard against the list going stale: it is public, callers show
        // it to users, and a feature detected but unlisted is a support burden.
        for feature in [
            "sliding-window attention", "attention bias", "feed-forward bias",
            "QK normalisation", "embedding scaling",
            "partial RoPE", "logit softcapping", "mixture-of-experts routing",
            "layer normalisation with a bias",
        ] {
            #expect(
                ArchitectureSupport.refusableFeatures.contains(feature),
                "\(feature) is refused but not advertised")
        }
    }
}

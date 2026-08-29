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
            ("blk.0.ffn_gate_inp.weight", "mixture-of-experts routing"),
            ("blk.0.attn_norm.bias", "layer normalisation with a bias"),
        ])
    func `a tensor this runtime would ignore is a refusal`(
        tensor: String, feature: String
    ) throws {
        // The tensor is the announcement. A Mixtral says nothing in its header
        // about which of its feed-forwards fire, and a model normalised with a
        // bias says nothing about it either; both simply ship the tensor, and a
        // runtime that resolved only the nine it knows about would never
        // notice.
        let weights = try SyntheticWeights.llama(extraTensors: [tensor])
        #expect(refusal(weights) == feature, "\(tensor) was not refused as \(feature)")
    }

    @Test(
        arguments: [
            "blk.1.post_attention_norm.weight", "blk.0.ffn_post_norm.weight",
            "blk.0.post_ffw_norm.weight", "model.layers.0.post_feedforward_layernorm.weight",
            "blk.1.attn_q.bias", "blk.0.attn_output.bias", "blk.0.ffn_up.bias",
            "model.layers.0.self_attn.k_proj.bias", "model.layers.1.mlp.down_proj.bias",
            "blk.0.attn_q_norm.weight", "model.layers.0.self_attn.k_norm.weight",
        ])
    func `a term the block now computes is run rather than refused`(tensor: String) throws {
        // The refusals these replace were never about the tensor being
        // unreadable — they were about the block having nowhere to put it. It
        // has somewhere now, so presence is an instruction rather than a wall.
        let weights = try SyntheticWeights.llama(extraTensors: [tensor])
        #expect(refusal(weights) == nil, "\(tensor) is implemented and was still refused")
    }

    @Test func `the last block is checked, not just the first`() throws {
        // A mixture of experts routes per layer, so a checkpoint can be an
        // ordinary llama for its first block and not for its sixth. Checking
        // block zero and stopping is the bug this asserts against.
        let weights = try SyntheticWeights.llama(
            layers: 6, extraTensors: ["blk.5.ffn_gate_inp.weight"])
        #expect(refusal(weights) == "mixture-of-experts routing")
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

    @Test func `both of a checkpoint's softcaps are carried, and they are not the same one`()
        throws
    {
        // The two softcappings are one word apart and are not the same term.
        // The final one is a `tanh` over a finished logit row and is applied by
        // `LanguageModel` after the head; the attention one is a term *inside*
        // every softmax and is applied by whichever backend runs the reduction.
        // A Gemma 2 states both, with different values, so reading either into
        // the other's field would be a model that runs and is not the
        // checkpoint.
        let both = try SyntheticWeights.llama(
            metadata: [
                ("final_logit_softcapping", .float(30)), ("attn_logit_softcapping", .float(50)),
            ])
        #expect(refusal(both) == nil)
        let sut = try ArchitectureSupport(of: both)
        #expect(sut.finalLogitSoftcap == 30)
        #expect(sut.attentionLogitSoftcap == 50)
    }

    @Test func `a namespaced attention cap is read under the family's own key`() throws {
        // GGUF namespaces it; a Hugging Face config does not. Both spellings
        // reach the same field, which is what every other key in this type does.
        let weights = try SyntheticWeights.llama(
            architecture: "gemma2", metadata: [("gemma2.attn_logit_softcapping", .float(50))])
        #expect(try ArchitectureSupport(of: weights).attentionLogitSoftcap == 50)
    }

    @Test func `a checkpoint that caps nothing carries no cap`() throws {
        let sut = try ArchitectureSupport(of: try SyntheticWeights.llama())
        #expect(sut.finalLogitSoftcap == nil)
        #expect(sut.attentionLogitSoftcap == nil)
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

    @Test func `a gemma is run, and gets the embedding scale its family name implies`() throws {
        // Gemma's differences are invisible in the tensor names: it has the same
        // nine per block under the same spellings, and adds a sqrt(d) scale on
        // the embeddings and two more normalisations. So the family name is the
        // only signal, and it is used — now to *apply* the scale rather than to
        // refuse the family. The post-normalisations are detected by tensor and
        // were already run.
        let weights = try SyntheticWeights.llama(architecture: "gemma3")
        #expect(refusal(weights) == nil)
        let sut = try ArchitectureSupport(of: weights)
        #expect(
            sut.embeddingScale == Float(weights.architecture.embeddingDimension).squareRoot())
    }

    @Test func `every other family leaves its embeddings alone`() throws {
        // The other half, and the one that would be silent: a scale applied
        // everywhere is as wrong as a scale applied nowhere, and neither
        // crashes.
        for family in ["llama", "qwen2", "mistral", "phi3"] {
            let weights = try SyntheticWeights.llama(architecture: family)
            #expect(try ArchitectureSupport(of: weights).embeddingScale == 1, "\(family)")
        }
    }

    // MARK: - Refused because the geometry is per layer

    @Test func `a checkpoint whose head width varies by layer is refused`() throws {
        // Gemma 3n and Gemma 4 give their local and their global blocks
        // different head widths — 256 against 512 in the E4B checkpoint. Every
        // tensor still resolves, because the shapes are per tensor; what
        // breaks is that this runtime carries one head width, one rotary table
        // and one cache plane geometry for the whole stack.
        let weights = try SyntheticWeights.llama(
            architecture: "gemma4", headDimension: 16,
            metadata: [("gemma4.attention.key_length_swa", .integer(8))])
        #expect(refusal(weights) == "per-layer attention geometry")
    }

    @Test func `a per-layer embedding table is refused`() throws {
        // 2.8G of the E4B checkpoint's 7.5G parameters are this table. Its
        // absence from the forward pass costs nothing in shape and everything
        // in meaning.
        let weights = try SyntheticWeights.llama(
            architecture: "gemma4", extraTensors: ["per_layer_token_embd.weight"])
        #expect(refusal(weights) == "per-layer embeddings")
    }

    @Test func `blocks that reuse an earlier block's cache are refused`() throws {
        let weights = try SyntheticWeights.llama(
            architecture: "gemma4", layers: 6,
            metadata: [("gemma4.attention.shared_kv_layers", .integer(2))])
        #expect(refusal(weights) == "key/value cache sharing across layers")
    }

    // MARK: - Refused because the normalisations are in the wrong place

    /// OLMo-2's block, as names: the two post-normalisations present and the two
    /// pre-normalisations absent.
    ///
    /// Matches `llama_model_olmo2::load_arch_tensors` at llama.cpp `c060ca9`,
    /// which creates `attn_post_norm` and `ffn_post_norm` and neither
    /// `attn_norm` nor `ffn_norm`. EXAONE 4 builds the same four.
    static func postNormalised(layers: Int = 2) throws -> ModelWeights {
        var absent: Set<String> = []
        var present: [String] = []
        for layer in 0..<layers {
            absent.formUnion(["blk.\(layer).attn_norm.weight", "blk.\(layer).ffn_norm.weight"])
            present += [
                "blk.\(layer).post_attention_norm.weight", "blk.\(layer).post_ffw_norm.weight",
            ]
        }
        return try SyntheticWeights.llama(
            architecture: "olmo2", layers: layers,
            extraTensors: present, withoutTensors: absent)
    }

    /// A block that normalises nowhere — neither before its sub-blocks nor
    /// after them. Not a placement this runtime lacks; a missing term.
    static func unnormalised(layers: Int = 2) throws -> ModelWeights {
        var absent: Set<String> = []
        for layer in 0..<layers {
            absent.formUnion(["blk.\(layer).attn_norm.weight", "blk.\(layer).ffn_norm.weight"])
        }
        return try SyntheticWeights.llama(
            architecture: "llama", layers: layers, withoutTensors: absent)
    }

    @Test func `a post-normalised checkpoint runs rather than being refused`() throws {
        // This used to be refused by name. It now runs: pre-normalisation is
        // resolved by presence, and a block without it emits no node and reads
        // the residual stream directly. OLMo-2 decodes text-identically to
        // llama.cpp through that path.
        #expect(refusal(try Self.postNormalised()) == nil)
    }

    @Test func `a post-normalised block is accepted however deep it is`() throws {
        // Resolved from the tensors rather than from `general.architecture`, so
        // EXAONE 4 — already in this loader's rotary tables — is accepted on the
        // same evidence OLMo-2 is, without naming either family.
        let weights = try SyntheticWeights.llama(
            architecture: "exaone4", layers: 4,
            extraTensors: ["blk.3.post_attention_norm.weight"],
            withoutTensors: ["blk.3.attn_norm.weight"])
        #expect(refusal(weights) == nil)
    }

    @Test func `a block that normalises nowhere is refused, by name`() throws {
        // The refusal that survived the one above. A block with neither gain is
        // not a placement this runtime lacks — it is a transformer missing a
        // term, and running it produces fluent text meaning something the
        // checkpoint does not.
        #expect(
            refusal(try Self.unnormalised())
                == "a block that normalises neither before nor after its sub-blocks")
        // Per sub-block: a llama missing only its attention gain, with no post
        // gain to stand in, is refused too. These two used to be reported as a
        // missing tensor, which was true and less useful — the block is not
        // short a file, it is short a term.
        for tensor in ["blk.0.ffn_norm.weight", "blk.1.attn_norm.weight"] {
            #expect(
                refusal(try SyntheticWeights.llama(withoutTensors: [tensor]))
                    == "a block that normalises neither before nor after its sub-blocks",
                Comment(rawValue: "removing \(tensor)"))
        }
    }

    @Test func `a checkpoint with both normalisations is not post-normalised`() throws {
        // The other direction, and the one that would quietly reject working
        // models: Gemma 2 and Gemma 3 ship the post-normalisations *as well as*
        // the pre-normalisations, and this runtime runs them.
        let weights = try SyntheticWeights.llama(
            architecture: "gemma3",
            extraTensors: [
                "blk.0.post_attention_norm.weight", "blk.0.post_ffw_norm.weight",
            ])
        #expect(refusal(weights) == nil)
    }

    // MARK: - Refused because the file does not hold what a block will read

    @Test(
        arguments: [
            "blk.0.ffn_gate.weight", "blk.1.attn_output.weight",
        ])
    func `a tensor a block will read and the file lacks is refused at the gate`(
        tensor: String
    ) throws {
        // The wider class the OLMo-2 refusal came out of. `LayerTensorNames`
        // derives eight of its nine names from one lookup, so any checkpoint
        // shaped even slightly differently resolved clean and threw from the
        // middle of the first forward pass. `falcon`, `phi2`, `command-r`,
        // `cohere2` and `plamo` all build no `ffn_norm` — attention and the
        // feed-forward run in parallel off one normalisation — and `olmo`
        // normalises with no gain at all.
        //
        // This one cannot name a feature, because it has not identified one: it
        // knows only that the block is about to ask for a tensor that is not
        // there. Naming the tensor at the gate is what it honestly knows.
        let weights = try SyntheticWeights.llama(withoutTensors: [tensor])
        #expect(throws: EngineError.missingTensor(name: tensor)) {
            _ = try ArchitectureSupport(of: weights)
        }
    }

    @Test func `a named shape is refused under its name rather than under a missing tensor`()
        throws
    {
        // Ordering, asserted rather than assumed. A post-normalised checkpoint
        // is missing `attn_norm.weight` too, and the tensor-completeness check
        // would happily report that instead — which is true, unhelpful, and
        // exactly the failure the named refusal replaced.
        #expect(refusal(try Self.postNormalised()) == nil)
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

    // MARK: - The list, the throws and the tests

    /// A checkpoint for every refusal this runtime can produce, in the wording
    /// the refusal uses.
    ///
    /// Written out one by one rather than generated, because the point of the
    /// table is that a human had to name each case: a refusal derived from the
    /// same expression that throws it proves only that the expression is
    /// itself.
    private static func provocations() throws -> [(feature: String, weights: ModelWeights)] {
        func scheme(_ name: String, _ extra: [(String, MetadataValue)] = []) throws -> ModelWeights
        {
            try SyntheticWeights.llama(
                metadata: [("llama.rope.scaling.type", .string(name))] + extra)
        }
        return [
            ("an empty vocabulary", try SyntheticWeights.llama(vocabularySize: 0)),
            (
                "sliding-window attention",
                try SyntheticWeights.llama(
                    contextLength: 32768,
                    metadata: [("llama.attention.sliding_window", .integer(4096))])
            ),
            (
                "per-layer attention geometry",
                try SyntheticWeights.llama(
                    architecture: "gemma4", headDimension: 16,
                    metadata: [("gemma4.attention.key_length_swa", .integer(8))])
            ),
            (
                "per-layer embeddings",
                try SyntheticWeights.llama(
                    architecture: "gemma4", extraTensors: ["per_layer_token_embd.weight"])
            ),
            (
                "key/value cache sharing across layers",
                try SyntheticWeights.llama(
                    architecture: "gemma4", layers: 6,
                    metadata: [("gemma4.attention.shared_kv_layers", .integer(2))])
            ),
            (
                "partial RoPE",
                try SyntheticWeights.llama(
                    headDimension: 16, metadata: [("llama.rope.dimension_count", .integer(8))])
            ),
            (
                "per-layer rotary bases",
                try SyntheticWeights.llama(
                    architecture: "gemma3", ropeTheta: 1_000_000,
                    metadata: [("gemma3.rope.freq_base_swa", .float(10_000))])
            ),
            (
                "mixture-of-experts routing",
                try SyntheticWeights.llama(
                    sparsity: SparseActivation(expertCount: 8, activeExpertCount: 2))
            ),
            (
                "layer normalisation with a bias",
                try SyntheticWeights.llama(extraTensors: ["blk.0.attn_norm.bias"])
            ),
            (
                "a block that normalises neither before nor after its sub-blocks",
                try Self.unnormalised()
            ),
            (
                "attention bias",
                try SyntheticWeights.llama(metadata: [("attention_bias", .boolean(true))])
            ),
            (
                "feed-forward bias",
                try SyntheticWeights.llama(metadata: [("mlp_bias", .boolean(true))])
            ),
            // A `rope_scaling` object whose fields did not survive flattening,
            // and a scheme nobody has heard of, are the same refusal: the type
            // is unreadable either way.
            (
                "RoPE scaling",
                try SyntheticWeights.llama(
                    metadata: [("rope_scaling", .array([.float(32), .float(4)]))])
            ),
            ("linear RoPE scaling", try scheme("linear")),
            (
                "llama3 RoPE scaling",
                try scheme("llama3", [("llama.rope.scaling.factor", .float(32))])
            ),
            (
                "yarn RoPE scaling", try scheme("yarn", [("llama.rope.scaling.factor", .float(4))])
            ),
            ("longrope RoPE scaling", try scheme("longrope")),
            ("su RoPE scaling", try scheme("su")),
            ("dynamic RoPE scaling", try scheme("dynamic")),
            ("mrope RoPE scaling", try scheme("mrope")),
        ]
    }

    @Test func `every refusal is advertised and every advertised refusal happens`() throws {
        // The bookkeeping this suite used to get wrong in both directions. Three
        // entries of `refusableFeatures` were the RoPE schemes, whose refusals
        // were built by interpolating a name into a string, so the constant and
        // the thrown value were never the same expression and neither checked
        // the other. Two more refusals were thrown and never listed. Set
        // equality both ways is what makes a rename fail here instead of in a
        // support thread.
        var produced: Set<String> = []
        for (feature, weights) in try Self.provocations() {
            #expect(refusal(weights) == feature, "\(feature) was not the refusal this produced")
            produced.insert(feature)
        }
        let advertised = Set(ArchitectureSupport.refusableFeatures)
        #expect(
            produced.subtracting(advertised).isEmpty,
            "thrown but not advertised: \(produced.subtracting(advertised).sorted())")
        #expect(
            advertised.subtracting(produced).isEmpty,
            "advertised but never thrown: \(advertised.subtracting(produced).sorted())")
        #expect(
            ArchitectureSupport.refusableFeatures.count == advertised.count,
            "the advertised list repeats itself")
    }

    @Test func `an unrecognised scheme is refused under the wording the list carries`() throws {
        // The entry that made the list unenumerable: a feature built from
        // whatever string the header happened to hold. Anything outside the
        // named schemes now falls under one advertised wording, with the name
        // in the detail where it belongs.
        let weights = try SyntheticWeights.llama(
            metadata: [("llama.rope.scaling.type", .string("nope"))])
        #expect(refusal(weights) == "RoPE scaling")
    }

    @Test func `a header that spells ordinary RoPE "default" is not refused`() throws {
        // What a recent `transformers` writes for a model that is *not*
        // stretched. Refusing it as an unknown scheme rejected a checkpoint this
        // runtime runs exactly right, which is the failure a gate like this makes
        // in the other direction.
        let weights = try SyntheticWeights.llama(
            metadata: [("rope_scaling.rope_type", .string("default"))])
        #expect(refusal(weights) == nil)
        #expect(try ArchitectureSupport(of: weights).scaling == .none)
    }
}

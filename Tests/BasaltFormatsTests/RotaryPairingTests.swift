import BasaltCore
import Testing

@testable import BasaltFormats

/// Which two elements of a head the rotation turns together, decided from the
/// family because GGUF does not state it.
///
/// **This is the one term in the loader that was silently wrong for years of
/// checkpoints.** The file answered "interleaved, always", on the reasoning that
/// pairing is a property of the converter and llama.cpp's converter writes one
/// layout. It does not: `convert_hf_to_gguf.py` permutes the query and key
/// weights into the interleaved layout for the llama lineage and leaves the
/// Hugging Face halved layout alone for everything else, which is why
/// `llama_model_rope_type` has two lists and every architecture is in one of
/// them. Gemma, Qwen, Phi, Falcon and StableLM are all in the *other* one.
///
/// **What the mistake looks like from outside.** Rotating `(2i, 2i+1)` where the
/// checkpoint means `(i, i + d/2)` is the identity at position zero and a
/// rounding error at position one, because the two pairings agree to first order
/// in the angle. So the model is exactly right on a short prompt and drifts on a
/// long one. Measured against llama.cpp on a real `gemma-2b-it`: logits agreeing
/// to three decimal places at two positions, visibly reordered at five, and a
/// different token at six. That is not a shape error or a magnitude error; it is
/// a model with a subtly poor sense of word order, and no check downstream of
/// here would ever name it.
///
/// **Why this suite is now exhaustive rather than a sample.** The fix replaced
/// one wrong answer with a hand-written list, and a hand-written list has its own
/// failure mode: a transposition in it is exactly as invisible as the bug it
/// replaced. Three were found by checking it against llama.cpp name by name —
/// `glm4` and `neo-bert` sitting in the halved list when llama.cpp rotates both
/// in pairs, and `openai-moe`, which is not a `general.architecture` string any
/// converter writes. So both lists are pinned in full here, and a family in
/// neither of them is a refusal rather than a default.
@Suite("Rotary pairing by family")
struct RotaryPairingTests {
    /// The rotation the loader derives for `family`, or the refusal it raised.
    private func outcome(of family: String) -> String {
        do {
            let metadata = try GGUFArchitecture.metadata(
                from: ModelMetadata([
                    ("general.architecture", .string(family)),
                    ("\(family).block_count", .integer(2)),
                    ("\(family).embedding_length", .integer(64)),
                    ("\(family).attention.head_count", .integer(4))
                ]))
            return metadata.ropePairing.rawValue
        } catch {
            guard case .unsupportedArchitecture(let feature, _) = error else {
                return "wrong error: \(error)"
            }
            return feature
        }
    }

    /// Asserts that every name in `families` classifies as `rotation` and that
    /// the loader carries that through, except where a family is refused first
    /// for a feed-forward this runtime cannot express.
    private func pinList(
        _ families: Set<String>, _ rotation: GGUFFamily.Rotation, _ pairing: RotaryPairing,
        count: Int
    ) {
        for family in families {
            #expect(GGUFFamily.rotation(of: family) == rotation, "\(family)")
            let expected =
                GGUFFamily.activation(of: family) == nil
                ? "feed-forward activation" : pairing.rawValue
            #expect(outcome(of: family) == expected, "\(family)")
        }
        // Pinned so that a name silently dropped from a set literal fails here
        // rather than becoming a family that loads under the other layout.
        #expect(families.count == count)
    }

    @Test func `every family llama_cpp rotates by halves is rotated by halves here`() throws {
        // Every name in llama.cpp's `LLAMA_ROPE_TYPE_NEOX` list, spelled as
        // `llama-arch.cpp` spells it. A name that drifts out of this set is a
        // checkpoint that loads, runs, and means something else.
        pinList(GGUFFamily.halvedFamilies, .halved, .halved, count: 70)
    }

    @Test func `every family llama_cpp rotates in pairs keeps the interleaved layout`() throws {
        // The other list, and it has to be checked too: a loader that answered
        // `halved` everywhere would break every model the engine already runs
        // correctly, in exactly the same invisible way. `neo-bert` is in this
        // list and spent the life of the fix in the other one.
        pinList(GGUFFamily.interleavedFamilies, .interleaved, .interleaved, count: 44)
    }

    @Test func `the two lists do not overlap and do not name the same family twice`() throws {
        // The failure a set literal cannot have and a reviewer cannot see: a
        // name appearing in both lists resolves to whichever is tested first.
        let all = [
            GGUFFamily.interleavedFamilies, GGUFFamily.halvedFamilies,
            GGUFFamily.sectionedFamilies, GGUFFamily.textOnlySectionedFamilies,
            GGUFFamily.unrotatedFamilies, Set(GGUFFamily.sectionBranchingFamilies.keys)
        ]
        for (index, left) in all.enumerated() {
            for right in all[(index + 1)...] {
                #expect(left.isDisjoint(with: right), "\(left.intersection(right).sorted())")
            }
        }
    }

    @Test func `a family in neither list is refused rather than rotated one of the two ways`()
        throws
    {
        // The inference this suite used to record as acceptable. Twenty families
        // in llama.cpp's halved list were missing from the set that replaced the
        // original mistake, and every one of them would have fallen through to
        // interleaved and been fluent and wrong — which is precisely the bug
        // that fix existed to remove.
        #expect(outcome(of: "an-architecture-nobody-has-shipped") == "rotary pairing")
        #expect(outcome(of: "dflash") == "rotary pairing")
    }

    @Test(arguments: ["qwen2vl", "qwen3vl", "paddleocr"])
    func `a family whose position is split into sections is refused`(family: String) throws {
        // These sat in the halved list, which is closer to right than
        // interleaved and still not right: m-RoPE turns different slices of the
        // head by different components of the position, and a runtime carrying
        // one position per token cannot express that by choosing a pairing.
        #expect(outcome(of: family) == "sectioned rotary positions")
    }

    /// Qwen3.5 (dense and MoE) splits its position into sections, one per axis of an image or video. A text token has one axis,
    /// so every section carries the same position and the rotation is plain NeoX over the rotated slice. That is
    /// only so while no section is left for an axis that text does not have.
    @Test(arguments: ["qwen35", "qwen35moe"])
    func `a sectioned family whose sections all carry the text position runs as halved`(
        family: String
    ) {
        #expect(outcome(of: family) == "halved")
    }

    @Test(arguments: [[11, 11, 10, 0], [11, 11, 9, 1], [8, 8, 8, 8]])
    func `a fourth section means an axis text does not have and is refused`(sections: [Int]) {
        let family = "qwen35"
        let result: String
        do {
            _ = try GGUFArchitecture.metadata(
                from: ModelMetadata([
                    ("general.architecture", .string(family)),
                    ("\(family).block_count", .integer(2)),
                    ("\(family).embedding_length", .integer(64)),
                    ("\(family).attention.head_count", .integer(4)),
                    (
                        "\(family).rope.dimension_sections",
                        .array(sections.map { .integer(Int64($0)) })
                    )
                ]))
            result = "accepted"
        } catch {
            guard case .unsupportedArchitecture(let feature, _) = error else { return }
            result = feature
        }
        #expect(result == (sections.last == 0 ? "accepted" : "sectioned rotary positions"))
    }

    @Test func `a model that attends in both directions is refused, not run under a causal mask`() {
        let result: String
        do {
            _ = try GGUFArchitecture.metadata(
                from: ModelMetadata([
                    ("general.architecture", .string("llama")),
                    ("llama.block_count", .integer(2)),
                    ("llama.embedding_length", .integer(64)),
                    ("llama.attention.head_count", .integer(4)),
                    ("llama.attention.causal", .boolean(false))
                ]))
            result = "accepted"
        } catch {
            guard case .unsupportedArchitecture(let feature, _) = error else { return }
            result = feature
        }
        #expect(result == "bidirectional attention")
    }

    @Test(arguments: ["gpt2", "bloom", "mamba", "rwkv7", "t5", "jina-bert-v2"])
    func `a family llama_cpp does not rotate at all is refused`(family: String) throws {
        // ALiBi, learned position embeddings and recurrent state are all
        // "position is already handled". Rotating on top of that is not a
        // pairing mistake, it is an extra term. `gpt2` and `bloom` were named in
        // this loader's activation table, which advertised a support that the
        // rotary path would have silently corrupted.
        #expect(outcome(of: family) == "an architecture that is not rotated")
    }

    @Test func `a family that branches on m_RoPE is read from the header, not from its name`()
        throws
    {
        // llama.cpp asks `hparams.use_mrope()` for these three, so the family
        // name alone does not decide them. `glm4` is the one that matters: it
        // was in the halved list, and llama.cpp rotates a plain GLM-4 in pairs.
        func pairing(_ family: String, sections: Bool) -> String {
            var pairs: [(String, MetadataValue)] = [
                ("general.architecture", .string(family)),
                ("\(family).block_count", .integer(2)),
                ("\(family).embedding_length", .integer(64)),
                ("\(family).attention.head_count", .integer(4))
            ]
            if sections {
                pairs.append(("\(family).rope.dimension_sections", .array([.integer(16)])))
            }
            return (try? GGUFArchitecture.metadata(from: ModelMetadata(pairs)))?
                .ropePairing.rawValue ?? "refused"
        }
        #expect(pairing("glm4", sections: false) == RotaryPairing.interleaved.rawValue)
        #expect(pairing("glm4moe", sections: false) == RotaryPairing.halved.rawValue)
        #expect(pairing("hunyuan_vl", sections: false) == RotaryPairing.halved.rawValue)
        #expect(pairing("glm4", sections: true) == "refused")
    }

    // MARK: - The other term the same table decides

    @Test(
        arguments: [
            ("llama", ActivationFunction.silu), ("qwen2", .silu), ("qwen3", .silu),
            ("olmo2", .silu), ("stablelm", .silu), ("phi3", .silu), ("neo-bert", .silu),
            ("gemma", .geluTanh), ("gemma3", .geluTanh), ("gemma4-assistant", .geluTanh),
            ("falcon", .geluTanh), ("phi2", .geluTanh), ("starcoder2", .geluTanh),
            ("codeshell", .geluTanh), ("grok", .geluTanh), ("gptneox", .geluTanh),
            ("starcoder", .geluTanh), ("bert", .geluTanh), ("modern-bert", .geluTanh)
        ])
    func `the feed-forward each family runs is the one llama_cpp runs`(
        family: String, activation: ActivationFunction
    ) throws {
        // The same shape of bug, one table over. Six of these were `silu` by
        // fall-through and llama.cpp runs them through `ggml_gelu`; two more
        // were the exact `erf` form where llama.cpp uses the tanh
        // approximation. SiLU and GeLU differ by about 0.05 at most over the
        // range activations occupy, so every one of those was fluent and wrong
        // rather than obviously broken.
        let metadata = try GGUFArchitecture.metadata(
            from: ModelMetadata([
                ("general.architecture", .string(family)),
                ("\(family).block_count", .integer(2)),
                ("\(family).embedding_length", .integer(64)),
                ("\(family).attention.head_count", .integer(4))
            ]))
        #expect(metadata.activation == activation, "\(family)")
    }

    @Test(arguments: ["arcee", "nemotron", "jais2", "gpt-oss"])
    func `a feed-forward this runtime cannot express is refused`(family: String) throws {
        // `arcee` is the live one: llama.cpp rotates it in pairs and runs it
        // through a squared ReLU, so nothing else about it would have been
        // refused and it would have loaded as an ordinary SwiGLU llama.
        #expect(outcome(of: family) == "feed-forward activation")
    }
}

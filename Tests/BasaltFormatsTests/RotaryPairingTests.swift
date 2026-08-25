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
@Suite("Rotary pairing by family")
struct RotaryPairingTests {
    private func pairing(of family: String) throws -> RotaryPairing {
        try GGUFArchitecture.metadata(
            from: ModelMetadata([
                ("general.architecture", .string(family)),
                ("\(family).block_count", .integer(2)),
                ("\(family).embedding_length", .integer(64)),
                ("\(family).attention.head_count", .integer(4)),
            ])
        ).ropePairing
    }

    @Test(
        arguments: [
            "gemma", "gemma2", "gemma3", "gemma3n", "gemma4", "gemma-embedding",
            "qwen", "qwen2", "qwen2moe", "qwen3", "qwen3moe",
            "phi2", "phi3", "phimoe", "falcon", "stablelm", "starcoder2", "gptneox",
            "olmo2", "olmoe", "nemotron", "exaone", "glm4", "dbrx", "grok",
        ])
    func `a family llama_cpp rotates by halves is not rotated in pairs`(family: String) throws {
        // Every one of these is in llama.cpp's `LLAMA_ROPE_TYPE_NEOX` list,
        // spelled with the `general.architecture` string `llama-arch.cpp` gives
        // it. A name that drifts out of that list here is a checkpoint that
        // loads, runs, and means something else.
        #expect(try pairing(of: family) == .halved, "\(family)")
    }

    @Test(
        arguments: [
            "llama", "llama4", "deci", "baichuan", "starcoder", "internlm2", "minicpm",
            "xverse", "command-r", "cohere2", "olmo", "arctic", "deepseek", "deepseek2",
            "chatglm", "granite", "granitemoe", "chameleon", "bailingmoe", "smollm3",
            "arcee", "ernie4_5", "mistral3",
        ])
    func `a family llama_cpp rotates in pairs keeps the interleaved layout`(
        family: String
    ) throws {
        // The other list, and it has to be checked too: a loader that answered
        // `halved` everywhere would break every model the engine already runs
        // correctly, in exactly the same invisible way.
        #expect(try pairing(of: family) == .interleaved, "\(family)")
    }

    @Test func `a family in neither list is rotated in pairs, which is an inference`() throws {
        // The one guess left in this file, named so that the next family to
        // arrive fluent-and-wrong is a known risk rather than a surprise. It is
        // the layout the loader has always assumed, so nothing that works today
        // changes.
        #expect(try pairing(of: "an-architecture-nobody-has-shipped") == .interleaved)
    }
}

import BasaltBackends
import BasaltCore
import BasaltFormats
import Foundation
import Testing

/// One real checkpoint per architecture, greedily decoded, against llama.cpp's
/// answer for the same identifiers.
///
/// **The gap this closes.** Every correctness comparison this project had was
/// six quantisations of `SmolLM2-135M-Instruct` plus one Gemma. That is
/// thorough along the *quantisation* axis and empty along the *architecture*
/// one, and the emptiness hid a real bug for the life of the project: the loader
/// answered "interleaved, always" for the rotary pairing, which is wrong for
/// every Gemma, Qwen, Phi, Falcon, StableLM, OLMo-2 and Starcoder2 checkpoint it
/// had ever read. It hid because the two pairings agree to first order in the
/// angle — exact at position zero, a rounding error at position one — so nothing
/// crashed and the text stayed fluent.
///
/// Fixing it replaced one wrong answer with a hand-written table, and a table
/// has the same failure mode: a transposition in it is exactly as invisible as
/// the bug it replaced. `RotaryPairingTests` pins the table against llama.cpp's
/// own lists name by name. This suite is the other half — proof that the entry
/// a real file resolves to actually reproduces that file, which a table check
/// cannot give.
///
/// **Identifiers in, identifiers out.** The prompt is fed as token identifiers
/// rather than as a string, the way ``GemmaCheckpointTests`` does, so no
/// tokeniser of Basalt's is anywhere in the comparison. TinyLlama is why that is
/// not a formality: `bench.py verify` reports it DIVERGES, and both reasons are
/// the tokeniser — Basalt's SentencePiece splits the prompt into 892 pieces
/// where llama.cpp splits it into 889, and Basalt's decoder drops the leading
/// space of the first generated piece where llama.cpp keeps it. Fed identifiers,
/// the same checkpoint returns all 24 of llama.cpp's identifiers exactly. A text
/// comparison would have left the interleaved branch resting on one 135M file
/// while reporting a divergence that is not about arithmetic at all.
///
/// See ``CheckpointReferences`` for where every array came from and what was
/// checked before it was written down, and ``CheckpointReferences/refused`` for
/// the files this runtime declines and the term that stops each one.
@Suite("Real checkpoints, one per architecture")
struct ArchitectureCheckpointTests {
    private func dispatcher() -> BackendDispatcher {
        // The reference backend alone, matching `GemmaCheckpointTests`. A
        // disagreement here is then unambiguously about the arithmetic this
        // package specifies rather than about which kernel happened to be
        // selected on this machine.
        let (sut, _) = BackendDispatcher.discovering([ReferenceBackend.self])
        return sut
    }

    @Test(arguments: CheckpointReferences.all)
    func `greedy decoding agrees with llama_cpp token for token`(
        checkpoint: CheckpointReferences.Checkpoint
    ) throws {
        let url = try ModelFixtures.require(
            ModelFixtures.directory.appendingPathComponent(checkpoint.file),
            "download it into /tmp/basalt-models; CheckpointReferences names the repository")
        let weights = try ModelLoader(formats: [GGUFFormat.self]).load(at: url)

        // Asserted before a token is generated, so that a failure below is
        // about the arithmetic rather than about what was read out of the
        // header. The pairing is the term this suite exists for: it is stated
        // nowhere in the file and is decided entirely by the family name.
        #expect(weights.architecture.architecture == checkpoint.family)
        #expect(weights.architecture.ropePairing == checkpoint.pairing)
        #expect(weights.architecture.activation == checkpoint.activation)

        let model = try LanguageModel(weights: weights, dispatcher: dispatcher())
        let cache = try InMemoryKeyValueCache(
            shape: try KeyValueCacheShape(
                architecture: weights.architecture,
                capacity: checkpoint.prompt.count + checkpoint.expected.count,
                budgetBytes: 1 << 30))

        var tokens = checkpoint.prompt
        var produced: [Int] = []
        for _ in 0 ..< checkpoint.expected.count {
            let logits = try model.logitsOfLastPosition(
                tokens: produced.isEmpty ? checkpoint.prompt : [tokens[tokens.count - 1]],
                positions: produced.isEmpty
                    ? Array(0 ..< checkpoint.prompt.count) : [tokens.count - 1],
                cache: cache)
            let next = SamplingPolicy.argmax(logits)
            produced.append(next)
            tokens.append(next)
        }
        // The count of agreeing tokens is reported rather than just "not
        // equal", because *where* two engines part company is the whole
        // diagnosis. A pairing mistake agrees for a few positions and then
        // drifts; a dropped term disagrees from the first.
        let agreed = zip(produced, checkpoint.expected).prefix { $0.0 == $0.1 }.count
        #expect(
            produced == checkpoint.expected,
            "\(checkpoint.file): agreed on \(agreed) of \(checkpoint.expected.count) tokens")
    }

    @Test(arguments: CheckpointReferences.refused)
    func `a family this runtime declines is declined, and says which term stops it`(
        refusal: CheckpointReferences.Refusal
    ) throws {
        // A refusal that fires is a result. The failure this guards against is
        // the opposite of the rest of the suite: a checkpoint that *starts*
        // being accepted because a gate was loosened to make something else
        // pass. OLMo-2 is post-normalised and ships no `attn_norm.weight`;
        // running it with that term absent is not an approximation of OLMo-2.
        let url = try ModelFixtures.require(
            ModelFixtures.directory.appendingPathComponent(refusal.file),
            "download it into /tmp/basalt-models; CheckpointReferences names the repository")
        // Driven as far as one forward pass, because that is where these two
        // actually stop. Neither is caught by `ArchitectureSupport`: the header
        // of a post-normalised OLMo-2 is an ordinary header and its missing
        // `attn_norm` is discovered when a block reaches for it, and a Q2_K
        // block is refused when its bytes are first dequantised. Asserting at
        // load would have recorded them as *accepted*.
        var raised: String?
        do {
            let weights = try ModelLoader(formats: [GGUFFormat.self]).load(at: url)
            let model = try LanguageModel(weights: weights, dispatcher: dispatcher())
            let cache = try InMemoryKeyValueCache(
                shape: try KeyValueCacheShape(
                    architecture: weights.architecture, capacity: 8, budgetBytes: 1 << 30))
            _ = try model.logitsOfLastPosition(tokens: [1], positions: [0], cache: cache)
        } catch {
            raised = "\(error)"
        }
        #expect(raised != nil, "\(refusal.file) was accepted")
        #expect(
            raised?.contains(refusal.because) == true,
            "\(refusal.file) was refused, but for \(raised ?? "") rather than \(refusal.because)")
    }

    @Test func `the table spans both pairings, so no single wrong answer satisfies it`() throws {
        // The suite's own control, and the reason it is a table rather than a
        // list of Qwens. A runtime that ignored `ropePairing` altogether — or
        // that answered `halved` everywhere, which is the same mistake the
        // other way round and would arrive by exactly the same reasoning that
        // produced "interleaved, always" — can satisfy at most one of these two
        // branches. Both being present is what makes a green run mean the term
        // is *applied*, not merely that some checkpoints happen to agree.
        //
        // Asserted rather than assumed, because coverage erodes by deletion:
        // dropping the last interleaved checkpoint would leave a suite that
        // still passes and no longer tests this.
        let pairings = Set(CheckpointReferences.all.map(\.pairing))
        #expect(pairings == [.interleaved, .halved])
        #expect(Set(CheckpointReferences.all.map(\.family)).count >= 3)
        #expect(CheckpointReferences.all.filter { $0.pairing == .halved }.count >= 2)
    }
}

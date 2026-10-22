import BasaltCore
import BasaltFormats
import Foundation
import Synchronization
import Testing

@testable import BasaltBackends

/// The gate: a real checkpoint, driven by token identifiers, generating.
///
/// Everything below is a property of the *whole* runtime — the embedding gather,
/// thirty blocks, the cache, the head, the sampler, the loop — and none of it
/// can be checked anywhere smaller. A block test proves arithmetic; this proves
/// that a prompt goes in and the right tokens come out, that two ways of feeding
/// the same prompt agree, and that the loop stops when it is told to.
///
/// The oracle backend is scalar and roughly two orders of magnitude below the
/// machine, so every generation here is deliberately short. Run with
/// `swift test -c release --no-parallel`.
@Suite("Generation")
struct GenerationTests {
    // MARK: - Fixtures

    private func dispatcher() -> BackendDispatcher {
        let (sut, _) = BackendDispatcher.discovering([ReferenceBackend.self, SMEBackend.self])
        return sut
    }

    private func weights(_ quantisation: String = "Q8_0") throws -> ModelWeights {
        try ModelLoader(formats: [GGUFFormat.self, MLXFormat.self])
            .load(at: try ModelFixtures.require(ModelFixtures.gguf(quantisation), "download"))
    }

    private func model(_ quantisation: String = "Q8_0") throws -> LanguageModel {
        try LanguageModel(weights: try weights(quantisation), dispatcher: dispatcher())
    }

    private func cache(for model: LanguageModel, capacity: Int = 64) throws
        -> InMemoryKeyValueCache
    {
        try InMemoryKeyValueCache(
            shape: try KeyValueCacheShape(
                architecture: model.architecture, capacity: capacity, budgetBytes: 1 << 30))
    }

    /// Identifiers that exist in the 49152-entry vocabulary and read as
    /// ordinary text rather than as control tokens.
    private let prompt = [504, 314, 1401, 322, 260, 1234]

    /// Collects a whole stream.
    private func collect(_ stream: TokenStream) async throws -> [Int] {
        var tokens: [Int] = []
        for try await token in stream { tokens.append(token) }
        return tokens
    }

    // MARK: - The head, and what ties it to the embeddings

    @Test func `SmolLM2 ties its head to its embeddings and says so`() throws {
        // The fixture has no `output.weight` at all, which is the only signal
        // llama.cpp gives for a tied model — it writes no metadata flag. A
        // runtime that required the flag would refuse this checkpoint, and one
        // that required the tensor would fail resolving it.
        let weights = try weights()
        #expect(!weights.contains("output.weight"))
        #expect(!weights.architecture.tiesWordEmbeddings, "the fixture is silent about tying")
        let sut = try model()
        #expect(sut.tiesWordEmbeddings)

        // And the tying is free: the embedding table is already `vocabulary`
        // rows of `embeddingDimension`, which is the layout the engine's GEMM
        // contracts over — so the transpose the tying implies is a reading of
        // the same bytes and not a repacking of 28.3M weights.
        let table = try weights.descriptor(of: "token_embd.weight")
        #expect(table.shape.leadingDimension == weights.architecture.embeddingDimension)
        #expect(table.shape.dimensions.last == weights.architecture.vocabularySize)
    }

    @Test func `Llama 3.2 is run with the frequency correction it declares`() throws {
        // The checkpoint says `rope_scaling: {rope_type: llama3, factor: 32,
        // low_freq_factor: 1, high_freq_factor: 4,
        // original_max_position_embeddings: 8192}`, and before this runtime read
        // it the model ran on the unstretched series — fluent, and with the
        // wrong sense of distance past 8192 positions and a subtly wrong one
        // before. It is also tied, and says so, unlike the GGUF fixture.
        let directory = try #require(ModelFixtures.mlxDirectory, "no MLX model in the HF cache")
        let weights = try ModelLoader(formats: [GGUFFormat.self, MLXFormat.self])
            .load(at: directory)
        #expect(weights.architecture.tiesWordEmbeddings)
        #expect(!weights.contains("lm_head.weight"))

        let sut = try LanguageModel(weights: weights, dispatcher: dispatcher())
        #expect(sut.tiesWordEmbeddings)
        #expect(
            sut.support.scaling
                == .llama3(
                    factor: 32, lowFrequencyFactor: 1, highFrequencyFactor: 4,
                    originalContextLength: 8192))

        // And the correction actually reached the frequency table: the fastest
        // component is untouched and the slowest is divided by the whole factor.
        let unscaled = RotaryScaling.none.inverseFrequencies(
            headDimension: weights.architecture.headDimension,
            theta: weights.architecture.ropeTheta)
        let scaled = sut.support.inverseFrequencies
        #expect(scaled.count == unscaled.count)
        #expect(scaled[0] == unscaled[0])
        let last = scaled.count - 1
        #expect(abs(scaled[last] - unscaled[last] / 32) < 1e-12)
    }

    @Test func `a logit row is the vocabulary wide and picks a real token`() throws {
        let sut = try model()
        let logits = try sut.logitsOfLastPosition(
            tokens: prompt, positions: Array(0 ..< prompt.count), cache: try cache(for: sut))
        #expect(logits.count == sut.architecture.vocabularySize)
        #expect(logits.allSatisfy { $0.isFinite })
        let chosen = SamplingPolicy.argmax(logits)
        #expect(chosen >= 0 && chosen < sut.architecture.vocabularySize)
        // A row that came out flat would mean the head never ran.
        let spread = (logits.max() ?? 0) - (logits.min() ?? 0)
        #expect(spread > 1, "the logit row is flat, so the output projection did nothing")
    }

    // MARK: - Prefill against decode

    @Test func `prefilling the prompt gives the same tokens as feeding it one at a time`()
        async throws
    {
        // The property the whole loop rests on. Chunked prefill exists so a long
        // prompt does not allocate one enormous batch; it is only legitimate if
        // the chunk boundary is invisible. A rotary embedding applied at the
        // wrong absolute position, a causal offset off by one, or a cache read
        // that starts at the wrong slot all break exactly this.
        let sut = try model()
        let options = GenerationOptions(maximumTokens: 6, prefillChunk: 256)
        let batched = try await collect(
            try sut.stream(prompt: prompt, options: options, cache: try cache(for: sut)))

        var single = options
        single.prefillChunk = 1
        let incremental = try await collect(
            try sut.stream(prompt: prompt, options: single, cache: try cache(for: sut)))

        var pair = options
        pair.prefillChunk = 2
        let paired = try await collect(
            try sut.stream(prompt: prompt, options: pair, cache: try cache(for: sut)))

        #expect(batched.count == 6)
        #expect(batched == incremental)
        #expect(batched == paired)
        // Non-vacuity: a generation that emitted the same token six times would
        // satisfy the comparison without exercising anything.
        #expect(Set(batched).count > 1, "the model repeated one token, so the comparison is weak")
    }

    @Test func `the stream agrees with the reference generation loop`() async throws {
        // A second, independent path to the same tokens. `generate` was written
        // to be obviously right rather than fast and shares nothing with the
        // stream but the sampler, so agreement is evidence rather than a
        // tautology.
        let sut = try model()
        let reference = try sut.generate(
            prompt: prompt, maximumTokens: 5, cache: try cache(for: sut), policy: .greedy)
        let streamed = try await collect(
            try sut.stream(
                prompt: prompt, options: GenerationOptions(maximumTokens: 5),
                cache: try cache(for: sut)))
        #expect(reference.tokens == streamed)
    }

    // MARK: - Determinism

    @Test func `the same seed gives the same sequence and a different seed does not`()
        async throws
    {
        let sut = try model()
        func run(seed: UInt64) async throws -> [Int] {
            try await collect(
                try sut.stream(
                    prompt: prompt,
                    options: GenerationOptions(
                        maximumTokens: 6,
                        policy: .configured(SamplingConfiguration(temperature: 1.4, topK: 40)),
                        seed: seed),
                    cache: try cache(for: sut)))
        }
        let first = try await run(seed: 11)
        let repeated = try await run(seed: 11)
        let other = try await run(seed: 12)
        #expect(first == repeated)
        // Not a guarantee of the sampler so much as of the fixture, but a seed
        // that changed nothing would make the check above vacuous.
        #expect(first != other)
    }

    // MARK: - Stopping

    @Test func `a stop token ends the generation as soon as it is emitted`() async throws {
        // The stop token cannot be guessed, so it is *observed*: run once
        // unconstrained, then ask for the third token it produced to be a stop.
        // The second run must be exactly three tokens long and end for that
        // reason.
        let sut = try model()
        let free = try await collect(
            try sut.stream(
                prompt: prompt, options: GenerationOptions(maximumTokens: 6),
                cache: try cache(for: sut)))
        #expect(free.count == 6)

        let stopped = try sut.stream(
            prompt: prompt,
            options: GenerationOptions(maximumTokens: 6, stopTokens: [free[2]]),
            cache: try cache(for: sut))
        let tokens = try await collect(stopped)
        #expect(tokens == Array(free.prefix(3)))
        #expect(stopped.outcome.reason == .stopToken(free[2]))
    }

    @Test func `a stop sequence ends the generation when the tail matches`() async throws {
        let sut = try model()
        let free = try await collect(
            try sut.stream(
                prompt: prompt, options: GenerationOptions(maximumTokens: 6),
                cache: try cache(for: sut)))
        let sequence = Array(free[1 ... 2])

        let stopped = try sut.stream(
            prompt: prompt,
            options: GenerationOptions(maximumTokens: 6, stopSequences: [sequence]),
            cache: try cache(for: sut))
        let tokens = try await collect(stopped)
        #expect(tokens == Array(free.prefix(3)))
        #expect(stopped.outcome.reason == .stopSequence(sequence))
    }

    @Test func `the budget is a hard ceiling and is reported as one`() async throws {
        let sut = try model()
        let stream = try sut.stream(
            prompt: prompt, options: GenerationOptions(maximumTokens: 3),
            cache: try cache(for: sut))
        let tokens = try await collect(stream)
        #expect(tokens.count == 3)
        #expect(stream.outcome.reason == .budgetReached)
    }

    // MARK: - Cancellation

    @Test func `cancelling stops within one token and says why`() async throws {
        // Promptness stated as a bound rather than as a stopwatch: the consumer
        // cancels its own task after the second token, and the third must never
        // be computed. A loop that checked cancellation only at the top of a
        // prefill, or only every few tokens, produces a third.
        let sut = try model()
        let stream = try sut.stream(
            prompt: prompt, options: GenerationOptions(maximumTokens: 40),
            cache: try cache(for: sut, capacity: 64))

        let task = Task { () -> [Int] in
            var tokens: [Int] = []
            var iterator = stream.makeAsyncIterator()
            while let token = try await iterator.next() {
                tokens.append(token)
                if tokens.count == 2 { unsafe withUnsafeCurrentTask { unsafe $0?.cancel() } }
            }
            return tokens
        }
        let tokens = try await task.value

        #expect(tokens.count == 2, "a token was produced after cancellation")
        #expect(stream.outcome.reason == .cancelled)
        #expect(stream.outcome.reason?.isComplete == false)
    }

    // MARK: - Constrained decoding

    /// The model's own vocabulary, as spellings.
    ///
    /// Taken from the checkpoint's header rather than from a tokenizer: this
    /// package works in identifiers and a constraint needs bytes, and the header
    /// already holds the mapping. The strings are used as their UTF-8, which is
    /// exact for the ASCII a JSON object is made of — every structural character
    /// and every digit — and leaves byte-level tokens spelling a non-ASCII
    /// marker simply unreachable, which is harmless here and honest.
    private func alphabet(_ weights: ModelWeights) throws -> TokenAlphabet {
        let tokens = try #require(
            weights.metadata["tokenizer.ggml.tokens"]?.stringArrayValue,
            "the fixture has no embedded vocabulary")
        var spellings: [Int: String] = [:]
        spellings.reserveCapacity(tokens.count)
        for (identifier, spelling) in tokens.enumerated() where !spelling.isEmpty {
            spellings[identifier] = spelling
        }
        return try TokenAlphabet(
            strings: spellings, vocabularySize: weights.architecture.vocabularySize)
    }

    @Test func `a constrained run emits only tokens the schema permits`() async throws {
        // The claim RPStudio's judge depends on. Not "usually valid JSON": every
        // token emitted must be one the automaton allowed at the step it was
        // emitted at, and the concatenation must be one object of the declared
        // shape with every value inside the bounds. A model that would rather
        // have written prose has no reachable path to it.
        let weights = try weights()
        let sut = try LanguageModel(weights: weights, dispatcher: dispatcher())
        let alphabet = try alphabet(weights)
        let schema = try JSONObjectSchema(
            integerProperties: ["pace", "voice"], bounds: 1 ... 20, whitespaceRun: 1)

        let stream = try sut.stream(
            prompt: prompt,
            options: GenerationOptions(maximumTokens: 48, policy: .greedy),
            cache: try cache(for: sut, capacity: 96),
            constraint: SchemaConstraint(schema: schema, alphabet: alphabet))
        let tokens = try await collect(stream)

        #expect(stream.outcome.reason == .constraintSatisfied)
        #expect(!tokens.isEmpty)

        // Replayed against a fresh automaton: every token was legal where it
        // landed, and the object closed exactly at the end.
        var replay = SchemaConstraint(schema: schema, alphabet: alphabet)
        for (step, token) in tokens.enumerated() {
            #expect(
                replay.allowedTokens().contains(token),
                "token \(token) at step \(step) was not permitted")
            try replay.advance(to: token)
        }
        #expect(replay.isComplete)

        // And it parses, with the shape and the bounds the schema asked for.
        let rendered = String(
            decoding: tokens.flatMap { alphabet.spelling(of: $0) }, as: UTF8.self)
        let decoded = try JSONDecoder()
            .decode(
                [String: Int].self, from: Data(rendered.utf8))
        #expect(decoded.keys.sorted() == ["pace", "voice"])
        #expect(decoded.values.allSatisfy { (1 ... 20).contains($0) })
    }

    @Test func `an unconstrained run of the same prompt is not the object`() async throws {
        // The control. If the model would have written the object anyway, the
        // test above proves nothing about the constraint.
        let weights = try weights()
        let sut = try LanguageModel(weights: weights, dispatcher: dispatcher())
        let alphabet = try alphabet(weights)
        let tokens = try await collect(
            try sut.stream(
                prompt: prompt, options: GenerationOptions(maximumTokens: 12),
                cache: try cache(for: sut)))
        let rendered = String(
            decoding: tokens.flatMap { alphabet.spelling(of: $0) }, as: UTF8.self)
        let parsed = try? JSONDecoder()
            .decode(
                [String: Int].self, from: Data(rendered.utf8))
        #expect(parsed == nil, "the model produced the object unprompted: \(rendered)")
    }

    // MARK: - Pooling

    @Test func `pooling scratch changes nothing but the allocator's workload`() async throws {
        // The only acceptable evidence for a memory optimisation: the same
        // tokens, and a number saying it did something.
        let sut = try model()
        let options = GenerationOptions(maximumTokens: 4)
        // Depth zero keeps nothing, so every borrow allocates — which is exactly
        // the behaviour pooling replaces.
        let unpooled = try await collect(
            try sut.stream(
                prompt: prompt, options: options, cache: try cache(for: sut),
                arena: ScratchArena(depth: 0)))

        let arena = ScratchArena()
        let pooled = try await collect(
            try sut.stream(
                prompt: prompt, options: options, cache: try cache(for: sut), arena: arena))
        #expect(unpooled == pooled)

        // The arena is drained when the stream concludes, so the statistics are
        // read from the counters rather than from what is left in it.
        let statistics = arena.statistics
        let rate = try #require(statistics.reuseRate)
        let borrows = statistics.reused + statistics.allocated
        let complaint = Comment(
            rawValue: "only \(Int(rate * 100)) per cent of \(borrows) borrows avoided an "
                + "allocation, so the pool is holding the wrong sizes")
        #expect(rate > 0.9, complaint)
    }
}

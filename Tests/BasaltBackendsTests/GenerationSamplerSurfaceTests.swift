import BasaltBackends
import BasaltCore
import Testing

/// The logit bias and the DRY penalty, through a real generation: the options reach the loop, in the right order, and a ban holds.
@Suite("Generation sampler surface")
struct GenerationSamplerSurfaceTests {
    private func generate(_ options: GenerationOptions) async throws -> [Int] {
        let weights = try HybridModelFixture(order: .tiled).model.build()
        let model = try LanguageModel(
            weights: weights, dispatcher: BackendDispatcher(backends: [ReferenceBackend()]))
        let shape = try KeyValueCacheShape(
            architecture: weights.architecture, capacity: 32, storage: .none(.float32), eviction: .slidingWindow,
            budgetBytes: 1 << 24)
        var tokens: [Int] = []
        for try await token in try model.stream(
            prompt: [3, 17, 5], options: options, cache: try InMemoryKeyValueCache(shape: shape))
        {
            tokens.append(token)
        }
        return tokens
    }

    @Test func `a banned token never appears, whatever the greedy choice would have been`() async throws {
        let free = try await generate(GenerationOptions(maximumTokens: 6))
        #expect(free.count == 6)
        let banned = try await generate(
            GenerationOptions(maximumTokens: 6, logitBias: LogitBias([free[0]: -.infinity])))
        #expect(banned.count == 6)
        #expect(!banned.contains(free[0]))
        #expect(banned[0] != free[0])
    }

    @Test func `a large positive bias forces its token under greedy choice`() async throws {
        let forced = try await generate(GenerationOptions(maximumTokens: 5, logitBias: LogitBias([7: 1000])))
        #expect(forced == [7, 7, 7, 7, 7])
    }

    @Test func `DRY breaks the loop a bias creates, only once a repeat is long enough`() async throws {
        let looping = LogitBias([7: 1000])
        let broken = try await generate(
            GenerationOptions(
                maximumTokens: 6, logitBias: looping,
                dry: DRYPenalty(multiplier: 5000, base: 2, allowedLength: 2)))
        // 7 7 is free (allowed length 2); the third 7 would extend a repeat of two, so it is penalised out.
        #expect(broken[0 ..< 3].allSatisfy { $0 == 7 })
        #expect(broken[3] != 7)
    }

    /// Found by differential fuzzing (the basalt-formal-report): a bias that bans every token used to be answered with token 0, a
    /// banned token, because the policies always return something. The ban must hold, so the generation refuses by name instead.
    @Test func `a bias that bans every token is refused, not answered with a banned token`() async throws {
        let everything = LogitBias(
            Dictionary(uniqueKeysWithValues: (0 ..< HybridModelFixture.vocabulary).map { ($0, -Float.infinity) }))
        await #expect(throws: EngineError.noTokenAllowed) {
            _ = try await generate(GenerationOptions(maximumTokens: 3, logitBias: everything))
        }
        // One token left is not an error: it is the only choice, and it is chosen.
        var allButOne = everything
        allButOne.biases[9] = 0
        let only = try await generate(GenerationOptions(maximumTokens: 3, logitBias: allButOne))
        #expect(only == [9, 9, 9])
    }

    /// Found in review: a banned token that is also in the prompt, under a repetition penalty below one (which the documentation
    /// permits), was revived by the penalty's own arithmetic (`-infinity * -1` is `+infinity`) and then chosen.
    @Test func `a banned prompt token stays banned under a negative repetition penalty`() async throws {
        let options = GenerationOptions(
            maximumTokens: 8, penalties: RepetitionPenalties(repetition: -1, window: 64),
            logitBias: LogitBias([17: -.infinity]))
        let tokens = try await generate(options)
        #expect(tokens.count == 8)
        #expect(!tokens.contains(17))
        // A token the model itself chooses first, banned the same way.
        let free = try await generate(
            GenerationOptions(maximumTokens: 8, penalties: RepetitionPenalties(repetition: -1)))
        let banned = try await generate(
            GenerationOptions(
                maximumTokens: 8, penalties: RepetitionPenalties(repetition: -1),
                logitBias: LogitBias([free[0]: -.infinity])))
        #expect(!banned.contains(free[0]))
    }

    @Test func `inactive options change nothing`() async throws {
        let plain = try await generate(GenerationOptions(maximumTokens: 6))
        let inert = try await generate(
            GenerationOptions(maximumTokens: 6, logitBias: LogitBias([:]), dry: DRYPenalty(multiplier: 0)))
        #expect(inert == plain)
    }
}

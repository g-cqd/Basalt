import Foundation
import BasaltCore
import BasaltFormats
import Testing

@testable import BasaltBackends

/// The measurements the claims rest on, taken like for like: same model, same
/// quantisation, same machine, same prompt, both sides counting the same things.
///
/// Nothing here asserts a speedup. Every test prints what it measured and gates
/// only on the properties that must hold whatever the numbers are — because the
/// honest result on this machine is not uniformly favourable and a suite that
/// asserted otherwise would be measuring its own expectations.
@Suite("Decode throughput", .serialized)
struct DecodeThroughputTests {
    // MARK: - Fixtures

    private func dispatcher() -> BackendDispatcher {
        let (sut, _) = BackendDispatcher.discovering([ReferenceBackend.self, SMEBackend.self])
        return sut
    }

    private func weights(_ quantisation: String) throws -> ModelWeights {
        try ModelLoader(formats: [GGUFFormat.self, MLXFormat.self])
            .load(at: try ModelFixtures.require(ModelFixtures.gguf(quantisation), "download"))
    }

    private func cache(
        for model: LanguageModel, capacity: Int = 160,
        storage: QuantisationScheme = .none(.float16)
    ) throws -> InMemoryKeyValueCache {
        try InMemoryKeyValueCache(
            shape: try KeyValueCacheShape(
                architecture: model.architecture, capacity: capacity, storage: storage,
                budgetBytes: 1 << 30))
    }

    /// Three prompts chosen to be different *kinds* of continuation, because
    /// the acceptance rate is a property of the text and reporting one number
    /// for "the acceptance rate" would be reporting one text.
    private static let prompts: [(name: String, tokens: [Int])] = [
        ("repetitive", [284, 284, 284, 284, 284, 284]),
        ("prose", [504, 314, 1401, 322, 260, 1234]),
        ("mixed", [51, 8421, 279, 1002, 45, 3011]),
    ]

    private static let generatedTokens = 24

    // MARK: - Calibration

    /// Times a target pass at one position and at several, and solves for the
    /// two terms the policy needs.
    ///
    /// Two points and a straight line, because that is exactly the shape of the
    /// model: a pass costs a fixed amount to read the weights plus a marginal
    /// amount per position scored. Which of the two dominates is the single
    /// fact that decides whether speculation can pay on a given backend.
    private func calibrate(
        _ model: LanguageModel, positions: Int = 6
    ) throws -> (fixed: Double, marginal: Double, step: Double) {
        func seconds(_ count: Int) throws -> Double {
            let store = try cache(for: model)
            _ = try model.forward(tokens: [1], positions: [0], cache: store)
            store.reset()
            let started = ContinuousClock.now
            _ = try model.forward(
                tokens: Array(repeating: 5, count: count), positions: Array(0..<count),
                cache: store)
            let elapsed = ContinuousClock.now - started
            return Double(elapsed.components.seconds)
                + Double(elapsed.components.attoseconds) * 1e-18
        }
        let one = try seconds(1)
        let many = try seconds(positions)
        let marginal = (many - one) / Double(positions - 1)
        return (fixed: one - marginal, marginal: marginal, step: one)
    }

    // MARK: - The headline

    @Test func `speculative against plain decode, measured on the same model and machine`()
        throws
    {
        let checkpoint = try weights("Q8_0")
        let draftCheckpoint = try weights("Q4_0")
        let target = try LanguageModel(weights: checkpoint, dispatcher: dispatcher())
        // The same weights at 4 bits — the pairing llama.cpp uses, and the only
        // one this checkpoint allows that drafts well. A prefix of the blocks is
        // four times cheaper and agrees under 1% of the time; see the acceptance
        // suite for both numbers.
        let draft = try LanguageModel(weights: draftCheckpoint, dispatcher: dispatcher())

        let targetCost = try calibrate(target)
        let draftCost = try calibrate(draft).step
        let targetBytes = checkpoint.totalTensorBytes
        let draftBytes = draftCheckpoint.totalTensorBytes
        print(
            """

            === Decode throughput: SmolLM2-135M, Apple M1, ReferenceBackend ===
            target Q8_0 pass: fixed \(round(targetCost.fixed))s + marginal \
            \(round(targetCost.marginal))s per position \
            (\(round(targetCost.marginal / targetCost.step * 100))% of a one-position step)
            draft Q4_0 pass: \(round(draftCost))s, \
            \(round(draftCost / targetCost.step))x a target step
            weights: target \(targetBytes) bytes, draft \(draftBytes) bytes \
            (\(round(Double(draftBytes) / Double(targetBytes)))x)
            """)

        let policy = DraftLengthPolicy(
            maximumDraftLength: 8,
            targetFixedCost: targetCost.fixed,
            targetMarginalCost: targetCost.marginal,
            draftCost: draftCost,
            acceptanceRate: 0.6)
        print(
            "policy at this cost ratio would draft \(policy.draftLength) "
                + "tokens at its starting estimate of 0.60 acceptance")

        for prompt in Self.prompts {
            let plain = try target.generate(
                prompt: prompt.tokens, maximumTokens: Self.generatedTokens,
                cache: try cache(for: target))

            // The adaptive policy, free to choose — including to choose zero.
            let adaptive = try SpeculativeDecoder(
                draft: draft, target: target, policy: .greedy, draftLength: policy)
            let speculative = try adaptive.generate(
                prompt: prompt.tokens, maximumTokens: Self.generatedTokens,
                draftCache: try cache(for: draft), targetCache: try cache(for: target))

            // And a forced draft length, so the acceptance rate of this model
            // pair on this text is visible even when the policy declines.
            let forced = try SpeculativeDecoder(
                draft: draft, target: target, policy: .greedy,
                draftLength: DraftLengthPolicy(
                    maximumDraftLength: 4, targetFixedCost: 1, targetMarginalCost: 0,
                    draftCost: 0, acceptanceRate: 0.99))
            let atFour = try forced.generate(
                prompt: prompt.tokens, maximumTokens: Self.generatedTokens,
                draftCache: try cache(for: draft), targetCache: try cache(for: target))

            // Every weight byte either model reads, which is the currency the
            // memory roof actually charges in. The draft's reads count: a draft
            // that is not much smaller than the target spends more bytes
            // proposing than the target saves verifying, and only this figure
            // shows it.
            let plainBytes = Double(plain.forwardCount * targetBytes)
            let forcedBytes = Double(
                atFour.counters.targetForwardCount * targetBytes
                    + atFour.counters.draftForwardCount * draftBytes)
            print(
                """

                --- prompt: \(prompt.name) ---
                plain          \(round(plain.tokensPerSecond)) tok/s, \
                \(plain.forwardCount) target passes, 1.00 tok/target pass
                adaptive k     \(round(speculative.tokensPerSecond)) tok/s, \
                \(speculative.counters.targetForwardCount) target passes, \
                \(round(speculative.tokensPerTargetForward)) tok/target pass, \
                proposed \(speculative.counters.proposedCount)
                forced k=4     \(round(atFour.tokensPerSecond)) tok/s, \
                \(atFour.counters.targetForwardCount) target passes + \
                \(atFour.counters.draftForwardCount) draft passes, \
                \(round(atFour.tokensPerTargetForward)) tok/target pass, \
                acceptance \(round(atFour.acceptanceRate ?? 0))
                weight MB per accepted token: plain \
                \(round(plainBytes / Double(plain.tokens.count) / 1e6)), \
                forced k=4 \(round(forcedBytes / Double(atFour.tokens.count) / 1e6)) \
                (target-only \(round(Double(atFour.counters.targetForwardCount * targetBytes)
                    / Double(atFour.tokens.count) / 1e6)))
                """)

            // The only assertions: exactness, which must hold whatever the
            // timings say, and that speculation never needs *more* passes over
            // the weights than plain decode needs.
            #expect(speculative.tokens == plain.tokens, "adaptive diverged on \(prompt.name)")
            #expect(atFour.tokens == plain.tokens, "forced k=4 diverged on \(prompt.name)")
            #expect(atFour.counters.targetForwardCount <= plain.forwardCount)
            #expect(atFour.tokensPerTargetForward >= 1)
        }
    }

    // MARK: - Acceptance rate, which is the machine-independent half

    @Test func `acceptance rate for the two draft pairings this checkpoint allows`() throws {
        // The acceptance rate is a property of the model pair and the text, not
        // of the backend — so it is the half of the speculation claim that
        // transfers to a machine with a faster backend, and it is worth
        // measuring on its own.
        //
        // Two pairings, because they are the two a single checkpoint admits and
        // they are wildly different:
        //
        // - **A prefix of the blocks.** Cheap — a quarter of a target step —
        //   and, on an untrained truncation, very nearly useless: the residual
        //   stream half way up the stack is not an answer.
        // - **The same weights at a lower bit rate.** This is what llama.cpp
        //   does, and the draft is the *same model*, so agreement should be
        //   high. It is only worth doing on a backend where fewer bits means
        //   proportionally less time, which the scalar oracle is not.
        let target = try LanguageModel(
            weights: try weights("Q8_0"), dispatcher: dispatcher())
        let prefix = try LanguageModel(
            weights: try weights("Q8_0"), dispatcher: dispatcher(), layerCount: 4)
        let lowerBitRate = try LanguageModel(
            weights: try weights("Q4_0"), dispatcher: dispatcher())

        let alwaysDraft = DraftLengthPolicy(
            maximumDraftLength: 4, targetFixedCost: 1, targetMarginalCost: 0,
            draftCost: 0, acceptanceRate: 0.99)

        // The bound each pairing is expected to fall on the right side of. It
        // is the finding, not a formality: a truncated stack is a hopeless
        // proposer and the same weights at a lower bit rate are a good one, and
        // the numbers are two orders of magnitude apart.
        let pairings:
            [(name: String, draft: LanguageModel, floor: Double, ceiling: Double)] = [
                ("first 4 of 30 blocks", prefix, 0, 0.2),
                ("Q4_0 of the same weights", lowerBitRate, 0.5, 1),
            ]

        print("\n=== Acceptance rate by draft pairing (greedy, k = 4 forced) ===")
        for (name, draft, floor, ceiling) in pairings {
            var accepted = 0
            var proposed = 0
            var tokensPerPass: [Double] = []
            for prompt in Self.prompts {
                let sut = try SpeculativeDecoder(
                    draft: draft, target: target, policy: .greedy, draftLength: alwaysDraft)
                let run = try sut.generate(
                    prompt: prompt.tokens, maximumTokens: 12,
                    draftCache: try cache(for: draft), targetCache: try cache(for: target))
                accepted += run.counters.acceptedCount
                proposed += run.counters.proposedCount
                tokensPerPass.append(run.tokensPerTargetForward)

                // Exactness holds whichever draft is used, which is the point:
                // a bad draft costs speed and never correctness.
                let plain = try target.generate(
                    prompt: prompt.tokens, maximumTokens: 12, cache: try cache(for: target))
                #expect(run.tokens == plain.tokens, "\(name) on \(prompt.name)")
            }
            let rate = Double(accepted) / Double(proposed)
            let perPass = tokensPerPass.reduce(0, +) / Double(tokensPerPass.count)
            print(
                "  \(name): acceptance \(round(rate)), "
                    + "\(round(perPass)) tokens per target pass")
            #expect(rate >= floor, "\(name) drafted worse than expected: \(rate)")
            #expect(rate <= ceiling, "\(name) drafted better than expected: \(rate)")
        }
    }

    // MARK: - What the same policy does on a backend that is on the roof

    @Test func `the policy's answer follows the backend, using this machine's own numbers`()
        throws
    {
        // Speculation's leverage is entirely in how flat a target pass is in k,
        // and that flatness is a property of the backend. The scalar oracle is
        // two orders of magnitude below this machine's arithmetic ceiling, so
        // its marginal cost per verified position is a large fraction of a whole
        // pass and the policy declines. The same model on a backend that is
        // actually on the memory roof has a nearly flat pass and the policy
        // drafts several tokens.
        //
        // The numbers below are this machine's *measured* calibration —
        // 61.6 GB/s and the AMX arithmetic rate already in the profile — put
        // through the same cost model. It is a projection from measurements, and
        // is labelled as one: no speculative decode was run at these costs.
        let checkpoint = try weights("Q8_0")
        let profile = try #require(CalibrationProfile.appleM1["cpu.amx"])
        let architecture = checkpoint.architecture

        // One pass over the model's weights, priced by the roofline.
        func pass(positions: Int) -> OperationDescriptor {
            OperationDescriptor(
                kind: positions == 1 ? .gemv : .gemm,
                rows: positions,
                columns: architecture.embeddingDimension,
                // The whole model's weights as one reduction, which is what a
                // pass reads.
                inner: checkpoint.totalTensorBytes * 32
                    / (architecture.embeddingDimension * 17),
                activationType: .float16, weightQuantisation: .q8_0)
        }
        let one = try #require(profile.estimatedSeconds(for: pass(positions: 1)))
        let eight = try #require(profile.estimatedSeconds(for: pass(positions: 8)))
        let marginal = (eight - one) / 7

        // Measured in the acceptance suite: the same weights at 4 bits drafting
        // for the 8-bit target, greedy, averaged over the three prompts.
        let measuredAcceptance = 0.5854
        // The one assumption, and it is stated: a 1.7B draft against an 8B
        // target is the pairing that fits beside its caches in 16 GiB, and a
        // draft costs in proportion to the weights it reads. This checkpoint
        // offers no such ratio — its only good draft is 64% of its target — so
        // this figure is imported, not measured.
        let draftSizeRatio = 1.7 / 8.0

        func projected(ratio: Double) -> DraftLengthPolicy {
            DraftLengthPolicy(
                maximumDraftLength: 8, targetFixedCost: one - marginal,
                targetMarginalCost: marginal, draftCost: one * ratio,
                acceptanceRate: measuredAcceptance)
        }
        func gain(_ policy: DraftLengthPolicy) -> Double {
            (policy.expectedTokens(forDraftLength: policy.draftLength)
                / policy.expectedSeconds(forDraftLength: policy.draftLength))
                / (1 / policy.expectedSeconds(forDraftLength: 0))
        }
        let onRoof = projected(ratio: draftSizeRatio)
        let sameCheckpoint = projected(ratio: 91_893_088 / 143_025_408)

        print(
            """

            === Projection: measured acceptance on this machine's measured roofline ===
            (cost model from CalibrationProfile.appleM1 cpu.amx; no decode was run at these costs)
            measured input:  acceptance \(measuredAcceptance) (Q4_0 drafting for Q8_0, greedy)
            measured input:  target pass \(round(one * 1000))ms at 1 position, marginal \
            \(round(marginal * 1000))ms per extra position \
            (\(round(marginal / one * 100))% of a pass)
            assumed input:   draft reads \(round(draftSizeRatio)) of the target's weights \
            (a 1.7B draft for an 8B target)

            at a 1.7/8 size ratio:  drafts \(onRoof.draftLength) tokens, \
            \(round(gain(onRoof)))x plain decode
            at this checkpoint's own 0.64 ratio: drafts \(sameCheckpoint.draftLength) tokens, \
            \(round(gain(sameCheckpoint)))x plain decode
            """)

        // The structural claims, which are what this test gates:
        //
        // - a pass priced by the roofline really is nearly flat in k, which is
        //   the physical basis of the whole technique;
        // - at a realistic size ratio the policy speculates and wins;
        // - at this checkpoint's own ratio it does not, which is why the
        //   wall-clock measurement above shows what it shows and is not a bug.
        #expect(marginal / one < 0.05, "the roofline pass is not flat in k after all")
        #expect(onRoof.draftLength > 0)
        #expect(gain(onRoof) > 1.25)
        #expect(gain(sameCheckpoint) <= gain(onRoof))
    }

    // MARK: - The int8 cache, on real generated text

    @Test func `int8 KV divergence measured on text the model actually generated`() throws {
        // The quality gate for the quantised cache, taken where it matters
        // rather than on synthetic activations. Two measurements, because they
        // answer different questions:
        //
        // - **Teacher-forced.** Both caches are fed the *same* token sequence,
        //   so the comparison isolates what quantising the cache does to the
        //   distribution rather than compounding a divergence. This is the
        //   number to quote.
        // - **Free-running.** Both generate independently, and the answer is how
        //   many tokens they agree on before parting. This is the number a user
        //   would notice.
        let checkpoint = try weights("Q8_0")
        let model = try LanguageModel(weights: checkpoint, dispatcher: dispatcher())
        let prompt = Self.prompts[1].tokens

        let exact = try model.generate(
            prompt: prompt, maximumTokens: Self.generatedTokens,
            cache: try cache(for: model))
        let quantised = try model.generate(
            prompt: prompt, maximumTokens: Self.generatedTokens,
            cache: try cache(for: model, storage: .q8_0))

        var agreed = 0
        while agreed < exact.tokens.count, agreed < quantised.tokens.count,
            exact.tokens[agreed] == quantised.tokens[agreed]
        {
            agreed += 1
        }

        // Teacher forcing: replay the fp16 run's own tokens through both caches
        // and compare the distributions position by position.
        let reference = try cache(for: model)
        let approximate = try cache(for: model, storage: .q8_0)
        let sequence = prompt + exact.tokens
        var totalVariation = 0.0
        var argmaxAgreements = 0
        var compared = 0
        for index in prompt.count..<sequence.count {
            let fed = index == prompt.count ? Array(sequence[0..<index]) : [sequence[index - 1]]
            let positions = index == prompt.count ? Array(0..<index) : [index - 1]
            let exactLogits = try model.logitsOfLastPosition(
                tokens: fed, positions: positions, cache: reference)
            let approximateLogits = try model.logitsOfLastPosition(
                tokens: fed, positions: positions, cache: approximate)
            let left = SamplingPolicy.temperature(1).distribution(from: exactLogits)
            let right = SamplingPolicy.temperature(1).distribution(from: approximateLogits)
            var distance = 0.0
            for token in 0..<left.count {
                distance += Swift.abs(Double(left[token]) - Double(right[token]))
            }
            totalVariation += distance / 2
            if SamplingPolicy.argmax(exactLogits) == SamplingPolicy.argmax(approximateLogits) {
                argmaxAgreements += 1
            }
            compared += 1
        }

        let fp16Shape = try KeyValueCacheShape(
            architecture: model.architecture, capacity: 160, budgetBytes: 1 << 30)
        let int8Shape = try KeyValueCacheShape(
            architecture: model.architecture, capacity: 160, storage: .q8_0,
            budgetBytes: 1 << 30)
        print(
            """

            === int8 KV cache quality, SmolLM2-135M Q8_0, greedy, \(Self.generatedTokens) tokens ===
            bytes per cached token: fp16 \(fp16Shape.bytesPerToken), \
            int8 \(int8Shape.bytesPerToken) \
            (\(round((1 - Double(int8Shape.bytesPerToken) / Double(fp16Shape.bytesPerToken))
                * 100))% less)
            free-running: agreed on \(agreed) of \(exact.tokens.count) tokens before diverging
            teacher-forced over \(compared) positions:
              mean total-variation distance \(round(totalVariation / Double(compared)))
              argmax agreed at \(argmaxAgreements) of \(compared) positions
            """)

        #expect(compared == Self.generatedTokens)
        // The gate: the distribution must stay close. Total variation is on
        // [0, 1] and this is the number to argue about, so it is printed above
        // whatever it is and only a loose bound is asserted.
        #expect(
            totalVariation / Double(compared) < 0.25,
            "int8 KV moved the distribution by \(totalVariation / Double(compared)) on average")
    }

    /// Four significant figures, without `String(format:)` — which is a C
    /// varargs bridge and unavailable under strict memory safety.
    private func round(_ value: Double) -> Double {
        (value * 10000).rounded() / 10000
    }
}

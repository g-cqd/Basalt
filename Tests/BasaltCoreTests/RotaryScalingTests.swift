import Testing

import func Foundation.logf
import func Foundation.powf

@testable import BasaltCore

/// RoPE scaling is the one hyperparameter whose absence is invisible. A model
/// stretched the wrong way still emits fluent text; it simply loses track of how
/// far apart two tokens are, which no shape check, no finiteness check and no
/// short-prompt comparison detects. So the tests here are about *exactness* of
/// the frequency series and about refusing the schemes the runtime cannot honour.
@Suite("Rotary scaling")
struct RotaryScalingTests {
    /// The unscaled series, written out independently of the implementation.
    private func baseline(headDimension: Int, theta: Float) -> [Float] {
        (0 ..< (headDimension / 2))
            .map {
                1 / powf(theta, Float(2 * $0) / Float(headDimension))
            }
    }

    @Test func `an unscaled model gets the series it was trained with`() {
        let sut = RotaryScaling.none.inverseFrequencies(headDimension: 64, theta: 10000)
        let expected = baseline(headDimension: 64, theta: 10000)
        #expect(sut == expected)
        #expect(sut.count == 32)
        // Largest first, and the last pair rotates roughly once per 2π·theta
        // positions — the property the whole series exists to have.
        #expect(sut[0] == 1)
        #expect(sut[31] < 1e-3)
    }

    @Test func `linear scaling divides every frequency by the same factor`() {
        let base = baseline(headDimension: 32, theta: 10000)
        let sut = RotaryScaling.linear(factor: 4)
            .inverseFrequencies(headDimension: 32, theta: 10000)
        for pair in 0 ..< base.count {
            #expect(sut[pair] == base[pair] / 4)
        }
    }

    @Test func `llama3 leaves the fast components alone and stretches the slow ones`() {
        // The property that distinguishes it from linear scaling, and the reason
        // a linear approximation is refused rather than substituted: the two
        // agree at one end of the series and differ by the whole factor at the
        // other.
        let scaling = RotaryScaling.llama3(
            factor: 32, lowFrequencyFactor: 1, highFrequencyFactor: 4,
            originalContextLength: 8192)
        let sut = scaling.inverseFrequencies(headDimension: 128, theta: 500_000)
        let base = baseline(headDimension: 128, theta: 500_000)

        // Fastest component: wavelength 2π, far inside the trained window.
        #expect(sut[0] == base[0])
        // Slowest component: wavelength 2π·theta^(126/128), far outside it.
        #expect(abs(sut[63] - base[63] / 32) < 1e-12)
        // And in between the ramp is monotone in the same direction as the
        // series, so nothing crosses over.
        for pair in 1 ..< sut.count {
            #expect(sut[pair] <= sut[pair - 1])
            #expect(sut[pair] <= base[pair])
            #expect(sut[pair] >= base[pair] / 32)
        }
        // Non-vacuity: the band actually contains components, or this test is
        // only checking the two endpoints.
        let interpolated = (0 ..< sut.count)
            .filter {
                sut[$0] != base[$0] && abs(sut[$0] - base[$0] / 32) > 1e-12
            }
        #expect(!interpolated.isEmpty, "no component fell in the smoothing band")
    }

    @Test func `the closed form agrees with the per-pair multipliers llama.cpp writes`() {
        // The cross-check that pins the *convention*. llama.cpp does not record
        // `rope_scaling` for a llama3 model: its converter evaluates the ramp
        // ahead of time and writes one multiplier per rotated pair into a
        // `rope_freqs.weight` tensor, which ggml then *divides* the frequency by.
        // Two independent routes to the same table, so a sign or a reciprocal
        // flipped in either one shows up here rather than as text that has lost
        // its sense of distance.
        let factor: Float = 32
        let low: Float = 1
        let high: Float = 4
        let trained: Float = 8192
        let headDimension = 128
        let theta: Float = 500_000

        let base = baseline(headDimension: headDimension, theta: theta)
        var multipliers = [Float](repeating: 1, count: base.count)
        for pair in 0 ..< base.count {
            let wavelength = 2 * Float.pi / base[pair]
            if wavelength < trained / high {
                multipliers[pair] = 1
            } else if wavelength > trained / low {
                multipliers[pair] = factor
            } else {
                let smooth = (trained / wavelength - low) / (high - low)
                multipliers[pair] = 1 / ((1 - smooth) / factor + smooth)
            }
        }

        let closedForm =
            RotaryScaling.llama3(
                factor: factor, lowFrequencyFactor: low, highFrequencyFactor: high,
                originalContextLength: Int(trained)
            )
            .inverseFrequencies(headDimension: headDimension, theta: theta)

        for pair in 0 ..< base.count {
            let viaMultiplier = base[pair] / multipliers[pair]
            #expect(
                abs(closedForm[pair] - viaMultiplier) <= 1e-6 * abs(viaMultiplier),
                "pair \(pair): closed form \(closedForm[pair]), multiplier route \(viaMultiplier)")
        }
    }

    // MARK: - YaRN

    @Test func `yarn leaves a fast enough component alone and stretches one that turns too slowly`() {
        // The convention, stated the way the paper states it rather than the
        // way the code computes it. A component is measured by how many turns
        // it completes inside the *trained* window: more than `beta_fast` and
        // it needs no stretching at all, fewer than `beta_slow` and it needs
        // the whole factor. Reading the two betas the other way round, or
        // dividing where the scheme multiplies, moves the boundary to the wrong
        // end of the series and produces a model whose sense of distance is
        // wrong in a way no shape check sees.
        let factor: Float = 4
        let trained = 32768
        let theta: Float = 1_000_000
        let headDimension = 128
        let sut =
            RotaryScaling.yarn(
                factor: factor, originalContextLength: trained, betaFast: 32, betaSlow: 1,
                attentionFactor: nil
            )
            .inverseFrequencies(headDimension: headDimension, theta: theta)
        let base = baseline(headDimension: headDimension, theta: theta)

        var untouched = 0
        var stretched = 0
        for pair in 0 ..< base.count {
            let rotations = Float(trained) / (2 * Float.pi / base[pair])
            if rotations > 32 {
                #expect(sut[pair] == base[pair], "pair \(pair) turns \(rotations) times and moved")
                untouched += 1
            } else if rotations < 1 {
                #expect(
                    sut[pair] == base[pair] / factor,
                    "pair \(pair) turns \(rotations) times and was not fully stretched")
                stretched += 1
            }
            // And nothing leaves the interval the two ends define.
            #expect(sut[pair] <= base[pair])
            #expect(sut[pair] >= base[pair] / factor)
        }
        #expect(untouched > 0, "no component was fast enough to be left alone")
        #expect(stretched > 0, "no component was slow enough to be fully stretched")
    }

    @Test func `the correction range is clamped against the head width, not the pair count`() {
        // A one-character difference with a visible consequence. The reference
        // clamps the upper correction index against `headDimension - 1`, which
        // at a small theta and a long trained window lands *past* the last pair
        // — so the slowest component is only partly interpolated and never
        // reaches the full factor. Clamping against the pair count instead
        // would push the ramp to 1 at the last pair and stretch it the whole
        // way, which is a different table and a different model.
        let factor: Float = 4
        let trained = 131_072
        let theta: Float = 10_000
        let headDimension = 128
        let sut =
            RotaryScaling.yarn(
                factor: factor, originalContextLength: trained, betaFast: 32, betaSlow: 1,
                attentionFactor: nil
            )
            .inverseFrequencies(headDimension: headDimension, theta: theta)
        let base = baseline(headDimension: headDimension, theta: theta)

        func correction(_ rotations: Float) -> Float {
            Float(headDimension) * logf(Float(trained) / (rotations * 2 * .pi)) / (2 * logf(theta))
        }
        let low = correction(32).rounded(.down)
        let high = correction(1).rounded(.up)
        #expect(low == 45)
        #expect(high == 70, "the band should run past the last pair at this theta")

        let last = base.count - 1
        let ramp = (Float(last) - low) / (high - low)
        let expected = ramp * base[last] / factor + (1 - ramp) * base[last]
        #expect(abs(sut[last] - expected) <= 1e-6 * expected)
        #expect(
            abs(sut[last] - base[last] / factor) > 1e-6 * base[last] / factor,
            "the slowest pair was stretched the whole way, so the clamp used the pair count")
    }

    @Test func `yarn's temperature is the paper's, and reaches the logits squared`() {
        // The paper writes `softmax(qᵀk / (t·sqrt(d)))` with
        // `sqrt(1/t) = 0.1·ln(s) + 1`, and every reference implementation
        // applies it by scaling cos and sin — which multiplies the query and
        // the key by that root *each*, so the logits carry `1/t`. Carrying the
        // root instead would leave a stretched model's attention uniformly
        // flatter than it was trained to be, which reads as vagueness rather
        // than as a bug.
        for factor: Float in [2, 4, 8, 32] {
            let root = 0.1 * logf(factor) + 1
            let sut = RotaryScaling.yarn(
                factor: factor, originalContextLength: 4096, betaFast: 32, betaSlow: 1,
                attentionFactor: nil)
            #expect(abs(sut.attentionScale - root * root) <= 1e-6 * root * root)
            #expect(
                abs(sut.attentionScale - root) > 1e-3,
                "the root and its square agree, so this factor proves nothing")
        }
        // The paper's own worked example, s = 8.
        let eight = RotaryScaling.yarn(
            factor: 8, originalContextLength: 4096, betaFast: 32, betaSlow: 1,
            attentionFactor: nil)
        #expect(abs(eight.attentionScale.squareRoot() - 1.2079) < 1e-3)
        // Nothing else has a temperature, and a scheme that grew one silently
        // would flatten every model this runtime already runs.
        #expect(RotaryScaling.none.attentionScale == 1)
        #expect(RotaryScaling.linear(factor: 4).attentionScale == 1)
        #expect(
            RotaryScaling.llama3(
                factor: 32, lowFrequencyFactor: 1, highFrequencyFactor: 4,
                originalContextLength: 8192
            )
            .attentionScale == 1)
    }

    @Test func `the factor the case carries is the whole root, and reaches the logits squared`() {
        // By the time it is in the case it *is* `sqrt(1/t)`, whichever
        // convention the header used to state it. Squaring is all this does.
        let sut = RotaryScaling.yarn(
            factor: 8, originalContextLength: 4096, betaFast: 32, betaSlow: 1,
            attentionFactor: 1.5)
        #expect(sut.attentionScale == 2.25)
    }

    @Test func `GGUF's attention factor multiplies the paper's fit and Hugging Face's replaces it`()
        throws
    {
        // The two conventions are one word apart in the key and not the same
        // number. Hugging Face's `_compute_yarn_parameters` reads
        // `attention_factor` out of `rope_scaling` and *only* computes
        // `0.1·ln(s) + 1` when it is absent. llama.cpp's `rope_yarn` takes
        // `attn_factor` as `mscale` and does `mscale *= 1.0f + 0.1f *
        // logf(1.0f / freq_scale)` before scaling cos and sin by it.
        //
        // Which matters because llama.cpp's own default for that key is 1.0. A
        // GGUF that states it and a runtime that read it the Hugging Face way
        // would set `sqrt(1/t)` to one — dropping YaRN's temperature entirely
        // on a checkpoint it had just read successfully, and flattening every
        // attention distribution the model produces. Nothing about the value
        // says which convention it belongs to; only the key does.
        let fit = 0.1 * logf(4) + 1

        let gguf = try RotaryScaling(
            metadata: ModelMetadata([
                ("llama.rope.scaling.type", .string("yarn")),
                ("llama.rope.scaling.factor", .float(4)),
                ("llama.rope.scaling.original_context_length", .integer(8192)),
                ("llama.rope.scaling.attn_factor", .float(1))
            ]), family: "llama")
        #expect(
            abs(gguf.attentionScale - fit * fit) <= 1e-5 * fit * fit,
            "a GGUF stating llama.cpp's default lost the paper's fit: \(gguf.attentionScale)")

        let scaled = try RotaryScaling(
            metadata: ModelMetadata([
                ("llama.rope.scaling.type", .string("yarn")),
                ("llama.rope.scaling.factor", .float(4)),
                ("llama.rope.scaling.original_context_length", .integer(8192)),
                ("llama.rope.scaling.attn_factor", .float(0.8))
            ]), family: "llama")
        let expected = 0.8 * fit
        #expect(abs(scaled.attentionScale - expected * expected) <= 1e-5 * expected * expected)

        // And the other convention, where the same 1.0 means the opposite.
        let huggingFace = try RotaryScaling(
            metadata: ModelMetadata([
                ("rope_scaling.rope_type", .string("yarn")),
                ("rope_scaling.factor", .float(4)),
                ("rope_scaling.original_max_position_embeddings", .integer(8192)),
                ("rope_scaling.attention_factor", .float(1))
            ]), family: "llama")
        #expect(huggingFace.attentionScale == 1)
    }

    // MARK: - Reading it off a checkpoint

    @Test func `a file that says nothing is unscaled`() throws {
        let sut = try RotaryScaling(metadata: ModelMetadata(), family: "llama")
        #expect(sut == .none)
    }

    @Test func `the Hugging Face llama3 object is read field by field`() throws {
        // Exactly what Llama-3.2's config.json holds.
        let metadata = ModelMetadata([
            ("rope_scaling.rope_type", .string("llama3")),
            ("rope_scaling.factor", .float(32)),
            ("rope_scaling.high_freq_factor", .float(4)),
            ("rope_scaling.low_freq_factor", .float(1)),
            ("rope_scaling.original_max_position_embeddings", .integer(8192))
        ])
        let sut = try RotaryScaling(metadata: metadata, family: "llama")
        #expect(
            sut
                == .llama3(
                    factor: 32, lowFrequencyFactor: 1, highFrequencyFactor: 4,
                    originalContextLength: 8192))
    }

    @Test func `GGUF's namespaced linear factor is read under the family prefix`() throws {
        let metadata = ModelMetadata([
            ("llama.rope.scaling.type", .string("linear")),
            ("llama.rope.scaling.factor", .float(8))
        ])
        #expect(try RotaryScaling(metadata: metadata, family: "llama") == .linear(factor: 8))
    }

    @Test(arguments: ["longrope", "dynamic", "su"])
    func `a scheme the forward pass cannot express is refused by name`(scheme: String) throws {
        let metadata = ModelMetadata([
            ("llama.rope.scaling.type", .string(scheme)),
            ("llama.rope.scaling.factor", .float(4))
        ])
        #expect(throws: EngineError.self) {
            try RotaryScaling(metadata: metadata, family: "llama")
        }
        do {
            _ = try RotaryScaling(metadata: metadata, family: "llama")
            Issue.record("\(scheme) was accepted")
        } catch {
            guard case .unsupportedArchitecture(let feature, _) = error else {
                Issue.record("wrong error \(error)")
                return
            }
            #expect(feature.contains(scheme), "the refusal did not name \(scheme)")
        }
    }

    @Test func `the Hugging Face yarn object is read field by field`() throws {
        let metadata = ModelMetadata([
            ("rope_scaling.rope_type", .string("yarn")),
            ("rope_scaling.factor", .float(4)),
            ("rope_scaling.original_max_position_embeddings", .integer(32768)),
            ("rope_scaling.beta_fast", .float(16)),
            ("rope_scaling.beta_slow", .float(2)),
            ("rope_scaling.attention_factor", .float(1.25))
        ])
        #expect(
            try RotaryScaling(metadata: metadata, family: "qwen2")
                == .yarn(
                    factor: 4, originalContextLength: 32768, betaFast: 16, betaSlow: 2,
                    attentionFactor: 1.25))
    }

    @Test func `GGUF's namespaced yarn keys are read, and the betas default to the paper's`()
        throws
    {
        // `beta_fast` and `beta_slow` are the one pair of parameters in this
        // file it is *correct* to default: 32 and 1 are stated in the paper and
        // applied by every reference implementation when a config omits them.
        // The trained context length has no such default, so its absence is a
        // refusal rather than a guess.
        let metadata = ModelMetadata([
            ("llama.rope.scaling.type", .string("yarn")),
            ("llama.rope.scaling.factor", .float(2)),
            ("llama.rope.scaling.original_context_length", .integer(8192))
        ])
        #expect(
            try RotaryScaling(metadata: metadata, family: "llama")
                == .yarn(
                    factor: 2, originalContextLength: 8192, betaFast: 32, betaSlow: 1,
                    attentionFactor: nil))
    }

    @Test func `yarn without the window it was trained on is refused rather than assumed`() throws {
        let metadata = ModelMetadata([
            ("rope_scaling.rope_type", .string("yarn")), ("rope_scaling.factor", .float(4))
        ])
        do {
            _ = try RotaryScaling(metadata: metadata, family: "llama")
            Issue.record("yarn without a trained context length was accepted")
        } catch {
            guard case .unsupportedArchitecture(let feature, _) = error else {
                Issue.record("wrong error \(error)")
                return
            }
            #expect(feature == "yarn RoPE scaling")
        }
    }

    @Test func `llama3 with a field missing is refused rather than defaulted`() throws {
        // The dangerous case: enough of the object survives to look readable.
        // Defaulting `low_freq_factor` to 1 would produce a plausible table and
        // a model that has quietly lost its sense of distance.
        let metadata = ModelMetadata([
            ("rope_scaling.rope_type", .string("llama3")),
            ("rope_scaling.factor", .float(32))
        ])
        #expect(throws: EngineError.self) {
            try RotaryScaling(metadata: metadata, family: "llama")
        }
    }

    @Test func `an object flattened past recognition is refused, not guessed`() throws {
        // A loader that collapses `rope_scaling` to its values loses the key
        // names. The numbers are all still there and all of them are plausible
        // as any field, so the only safe reading is none.
        let metadata = ModelMetadata([
            ("rope_scaling", .array([.float(32), .float(4), .float(1), .integer(8192)]))
        ])
        #expect(throws: EngineError.self) {
            try RotaryScaling(metadata: metadata, family: "llama")
        }
    }
}

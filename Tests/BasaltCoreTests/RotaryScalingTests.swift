import Testing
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
        (0..<(headDimension / 2)).map {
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
        for pair in 0..<base.count {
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
        for pair in 1..<sut.count {
            #expect(sut[pair] <= sut[pair - 1])
            #expect(sut[pair] <= base[pair])
            #expect(sut[pair] >= base[pair] / 32)
        }
        // Non-vacuity: the band actually contains components, or this test is
        // only checking the two endpoints.
        let interpolated = (0..<sut.count).filter {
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
        for pair in 0..<base.count {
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

        let closedForm = RotaryScaling.llama3(
            factor: factor, lowFrequencyFactor: low, highFrequencyFactor: high,
            originalContextLength: Int(trained)
        ).inverseFrequencies(headDimension: headDimension, theta: theta)

        for pair in 0..<base.count {
            let viaMultiplier = base[pair] / multipliers[pair]
            #expect(
                abs(closedForm[pair] - viaMultiplier) <= 1e-6 * abs(viaMultiplier),
                "pair \(pair): closed form \(closedForm[pair]), multiplier route \(viaMultiplier)")
        }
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
            ("rope_scaling.original_max_position_embeddings", .integer(8192)),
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
            ("llama.rope.scaling.factor", .float(8)),
        ])
        #expect(try RotaryScaling(metadata: metadata, family: "llama") == .linear(factor: 8))
    }

    @Test(arguments: ["yarn", "longrope", "dynamic", "su"])
    func `a scheme the forward pass cannot express is refused by name`(scheme: String) throws {
        let metadata = ModelMetadata([
            ("llama.rope.scaling.type", .string(scheme)),
            ("llama.rope.scaling.factor", .float(4)),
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

    @Test func `llama3 with a field missing is refused rather than defaulted`() throws {
        // The dangerous case: enough of the object survives to look readable.
        // Defaulting `low_freq_factor` to 1 would produce a plausible table and
        // a model that has quietly lost its sense of distance.
        let metadata = ModelMetadata([
            ("rope_scaling.rope_type", .string("llama3")),
            ("rope_scaling.factor", .float(32)),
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

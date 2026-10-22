import func Foundation.logf
import func Foundation.powf

/// How a checkpoint stretches RoPE's frequency series past its trained context. A closed enum with named parameters, chosen once at load and never inferred: every scheme multiplies the same series by something, so they look alike in a diff but a model run with the wrong one produces fluent text whose sense of distance is silently wrong, undetectable by norms or perplexity spot-checks. Dynamic/NTK and LongRoPE are deliberately absent — each needs a term this runtime doesn't have, and are refused by name rather than approximated by ``linear(factor:)``.
public enum RotaryScaling: Sendable, Hashable {
    /// The frequencies the model was trained with, untouched.
    case none

    /// Every frequency divided by `factor` — position interpolation.
    case linear(factor: Float)

    /// Llama 3: high frequencies untouched, low frequencies divided by `factor`, ramped between. The boundary is in *wavelengths*, not dimension indices, making it independent of head width.
    case llama3(
        factor: Float,
        lowFrequencyFactor: Float,
        highFrequencyFactor: Float,
        originalContextLength: Int)

    /// YaRN's NTK-by-parts interpolation plus its attention temperature. `betaFast`/`betaSlow` are rotation counts, not dimension indices: `betaFast` is how many turns a component may complete in the trained window before needing no stretching, `betaSlow` how few before needing the whole factor. `attentionFactor` is `sqrt(1/t)` in whichever convention the header used — see ``attentionRoot(metadata:key:factor:)``; `nil` means the paper's own fit.
    case yarn(
        factor: Float,
        originalContextLength: Int,
        betaFast: Float,
        betaSlow: Float,
        attentionFactor: Float?)

    /// `1 / theta^(2i/headDimension)`, scaled by this scheme, returned as a table rather than recomputed per token since `powf` is the single most expensive scalar in the block and depends on nothing that changes during a generation.
    public func inverseFrequencies(headDimension: Int, theta: Float) -> [Float] {
        let half = headDimension / 2
        guard half > 0, headDimension > 0, theta > 0 else { return [] }
        var frequencies = [Float](repeating: 0, count: half)
        for pair in 0 ..< half {
            frequencies[pair] = 1 / powf(theta, Float(2 * pair) / Float(headDimension))
        }
        switch self {
            case .none:
                return frequencies
            case .linear(let factor):
                guard factor > 0 else { return frequencies }
                for pair in 0 ..< half { frequencies[pair] /= factor }
                return frequencies
            case .llama3(let factor, let low, let high, let originalContextLength):
                guard factor > 0, high > low, originalContextLength > 0 else { return frequencies }
                let trained = Float(originalContextLength)
                let longest = trained / low
                let shortest = trained / high
                for pair in 0 ..< half {
                    let wavelength = 2 * Float.pi / frequencies[pair]
                    if wavelength < shortest {
                        continue
                    }
                    if wavelength > longest {
                        frequencies[pair] /= factor
                        continue
                    }
                    // Between the two: interpolate "unscaled" to "fully scaled" by how far through the band this component sits.
                    let ramp = (trained / wavelength - low) / (high - low)
                    frequencies[pair] =
                        (1 - ramp) * frequencies[pair] / factor + ramp * frequencies[pair]
                }
                return frequencies
            case .yarn(let factor, let trained, let betaFast, let betaSlow, _):
                guard factor > 1, trained > 0, betaFast > betaSlow, betaSlow > 0, theta > 1 else {
                    return frequencies
                }
                // Which pair index has the wavelength completing `rotations` turns inside the trained window; `headDimension` is the full head width since the count enters the series as `theta^(2i/d)`.
                func correctionIndex(_ rotations: Float) -> Float {
                    Float(headDimension) * logf(Float(trained) / (rotations * 2 * .pi))
                        / (2 * logf(theta))
                }
                // Clamped against the full head width, not the pair count, matching the reference — load-bearing at small theta, where it leaves the slowest components short of full interpolation.
                let low = Swift.max(correctionIndex(betaFast).rounded(.down), 0)
                var high = Swift.min(correctionIndex(betaSlow).rounded(.up), Float(headDimension) - 1)
                // The reference's singularity guard, spelled the same way so a degenerate header produces the same table here as there.
                if low == high { high += 0.001 }
                for pair in 0 ..< half {
                    let ramp = Swift.min(Swift.max((Float(pair) - low) / (high - low), 0), 1)
                    // Zero (fast end) leaves the component exactly as trained; one (slow end) divides by the whole factor, as linear scaling does to every component.
                    frequencies[pair] =
                        ramp * frequencies[pair] / factor + (1 - ramp) * frequencies[pair]
                }
                return frequencies
        }
    }

    /// What this scheme multiplies the attention logits by (1 for every scheme but YaRN). **The square is not a typo**: the paper's `sqrt(1/t) = 0.1·ln(s) + 1` is applied by every reference by scaling cos and sin, which multiplies query and key by `sqrt(1/t)` each — so `1/t` reaches the logits, and folding it into the softmax's scale here needs the square to match.
    public var attentionScale: Float {
        guard case .yarn(let factor, _, _, _, let stated) = self else { return 1 }
        // A stated root wins outright: by the time it reaches this case it already IS sqrt(1/t), resolved from whichever header convention by ``attentionRoot(metadata:key:factor:)``.
        let root = stated ?? (factor > 1 ? 0.1 * logf(factor) + 1 : 1)
        return root * root
    }
}

extension RotaryScaling {
    /// Nothing here falls back to ``none``: a model that asked to be stretched and was not is precisely the silent failure this type exists to prevent.
    public init(metadata: ModelMetadata, family: String) throws(EngineError) {
        func key(_ suffix: String) -> String { "\(family).\(suffix)" }
        let declared =
            metadata.first(of: [
                key("rope.scaling.type"), "rope_scaling.rope_type", "rope_scaling.type"
            ])?
            .stringValue

        // A `rope_scaling` object whose keys didn't survive the loader's flattening arrives as a bare array with an unreadable type; guessing the scheme from its numbers would be exactly the plausible-garbage failure this refuses instead.
        if declared == nil, let opaque = metadata["rope_scaling"], opaque.stringValue == nil,
            opaque.arrayValue != nil
        {
            throw EngineError.unsupportedArchitecture(
                feature: "RoPE scaling",
                detail:
                    "`rope_scaling` is present but its fields did not survive as metadata keys, "
                    + "so the scheme cannot be read. Supply RotaryScaling explicitly.")
        }

        let factor = metadata.first(of: [key("rope.scaling.factor"), "rope_scaling.factor"])?
            .floatValue
        switch declared?.lowercased() {
            case nil, "none", "default":
                // `default` is what recent `transformers` writes for an unstretched model (spelled neither `none` nor absent); llama.cpp separately writes a bare linear factor under an older key with no type.
                if let linear = metadata[key("rope.scale_linear")]?.floatValue, linear > 0,
                    linear != 1
                {
                    self = .linear(factor: linear)
                } else if let factor, factor > 0, factor != 1 {
                    self = .linear(factor: factor)
                } else {
                    self = .none
                }
            case "linear":
                guard let factor, factor > 0 else {
                    throw EngineError.unsupportedArchitecture(
                        feature: "linear RoPE scaling",
                        detail: "\(key("rope.scaling.factor")) is absent or not positive")
                }
                self = .linear(factor: factor)
            case "llama3":
                self = try Self.llama3(metadata: metadata, family: family, factor: factor)
            case "yarn":
                self = try Self.yarn(metadata: metadata, family: family, factor: factor)
            case let other? where Self.unimplementedSchemes.contains(other):
                throw EngineError.unsupportedArchitecture(
                    feature: "\(other) RoPE scaling",
                    detail:
                        "this runtime implements none, linear, llama3 and yarn. \(other) needs a term "
                        + "the forward pass does not have — a factor recomputed per sequence length, "
                        + "a table chosen by prompt length, or a position stream per section of the "
                        + "head — and approximating it with linear scaling would change what the "
                        + "model means rather than how fast it runs")
            case let other?:
                // Refused under the generic wording rather than one built from the string, so every feature this file can name is a member of a finite, advertised set.
                throw EngineError.unsupportedArchitecture(
                    feature: "RoPE scaling",
                    detail:
                        "the checkpoint declares a `\(other)` scheme, which this runtime does not "
                        + "recognise. It implements none, linear, llama3 and yarn; supply "
                        + "RotaryScaling explicitly if \(other) is one of them under another name")
        }
    }

    /// `sqrt(1/t)`, or `nil` for the paper's own fit. **The two header conventions are not the same number and only the key distinguishes them:** Hugging Face's `attention_factor` *replaces* the fit; llama.cpp's `attn_factor` *multiplies* it as `mscale`. A GGUF's `attn_factor = 1.0` (llama.cpp's own default, meaning "use the paper's fit") read the Hugging Face way would silently set the temperature to 1, dropping YaRN's term on a checkpoint that read successfully.
    private static func attentionRoot(
        metadata: ModelMetadata, key: (String) -> String, factor: Float
    ) -> Float? {
        if let stated = metadata["rope_scaling.attention_factor"]?.floatValue { return stated }
        guard
            let stated = metadata.first(of: [
                key("rope.scaling.attn_factor"), key("rope.scaling.yarn_attn_factor")
            ])?
            .floatValue
        else { return nil }
        return stated * (factor > 1 ? 0.1 * logf(factor) + 1 : 1)
    }

    /// `su` is Phi-3's spelling of `longrope`; `mrope` rotates sections of a head by different position streams.
    public static let unimplementedSchemes = ["longrope", "su", "dynamic", "mrope"]

    /// Includes implemented schemes too: a llama3 object missing `low_freq_factor`, or a yarn object missing its trained window, is refused rather than defaulted to a plausible table that has quietly lost its sense of distance.
    public static let refusableFeatures: [String] =
        ["RoPE scaling", "linear RoPE scaling", "llama3 RoPE scaling", "yarn RoPE scaling"]
        + unimplementedSchemes.map { "\($0) RoPE scaling" }
}

extension RotaryScaling {
    /// Llama 3's band-limited stretch, which has no published defaults for its frequency factors.
    private static func llama3(
        metadata: ModelMetadata, family: String, factor: Float?
    ) throws(EngineError) -> RotaryScaling {
        func key(_ suffix: String) -> String { "\(family).\(suffix)" }
        guard let factor, factor > 0 else {
            throw EngineError.unsupportedArchitecture(
                feature: "llama3 RoPE scaling", detail: "no positive scaling factor")
        }
        let low = metadata["rope_scaling.low_freq_factor"]?.floatValue
        let high = metadata["rope_scaling.high_freq_factor"]?.floatValue
        let trained = metadata.first(of: [
            "rope_scaling.original_max_position_embeddings",
            key("rope.scaling.original_context_length")
        ])?
        .intValue
        guard let low, let high, let trained, high > low, low > 0, trained > 0 else {
            let read = "low \(String(describing: low)), high \(String(describing: high))"
            throw EngineError.unsupportedArchitecture(
                feature: "llama3 RoPE scaling",
                detail:
                    "needs low_freq_factor, high_freq_factor and "
                    + "original_max_position_embeddings with high > low > 0; read "
                    + read + ", trained context \(String(describing: trained))")
        }
        return .llama3(
            factor: factor, lowFrequencyFactor: low, highFrequencyFactor: high,
            originalContextLength: trained)
    }

    /// YaRN's ramp, whose beta defaults are published and applied by every reference.
    private static func yarn(
        metadata: ModelMetadata, family: String, factor: Float?
    ) throws(EngineError) -> RotaryScaling {
        func key(_ suffix: String) -> String { "\(family).\(suffix)" }
        guard let factor, factor > 0 else {
            throw EngineError.unsupportedArchitecture(
                feature: "yarn RoPE scaling", detail: "no positive scaling factor")
        }
        let trained = metadata.first(of: [
            "rope_scaling.original_max_position_embeddings",
            key("rope.scaling.original_context_length")
        ])?
        .intValue
        guard let trained, trained > 0 else {
            throw EngineError.unsupportedArchitecture(
                feature: "yarn RoPE scaling",
                detail:
                    "needs original_max_position_embeddings: the ramp is expressed in "
                    + "rotations inside the *trained* window, and there is no honest default "
                    + "for how long that window was")
        }
        // Unlike llama3's low/high frequency factors, these have published defaults (32, 1) every reference applies when omitted — defaulting here is reading the spec, not guessing.
        let betaFast =
            metadata.first(of: [
                "rope_scaling.beta_fast", key("rope.scaling.yarn_beta_fast")
            ])?
            .floatValue ?? 32
        let betaSlow =
            metadata.first(of: [
                "rope_scaling.beta_slow", key("rope.scaling.yarn_beta_slow")
            ])?
            .floatValue ?? 1
        guard betaFast > betaSlow, betaSlow > 0 else {
            throw EngineError.unsupportedArchitecture(
                feature: "yarn RoPE scaling",
                detail:
                    "beta_fast \(betaFast) and beta_slow \(betaSlow) do not bracket a band; "
                    + "the ramp needs beta_fast > beta_slow > 0")
        }
        return .yarn(
            factor: factor, originalContextLength: trained, betaFast: betaFast,
            betaSlow: betaSlow,
            attentionFactor: Self.attentionRoot(
                metadata: metadata, key: key, factor: factor))
    }
}

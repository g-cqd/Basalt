import func Foundation.logf
import func Foundation.powf

/// How a checkpoint stretches RoPE's frequency series to reach past the context
/// it was trained on.
///
/// **Why this is a type and not a float.** Every scheme here multiplies the same
/// inverse-frequency series by something, so they all look alike in a diff and
/// none of them look alike in the output. Linear scaling divides every frequency
/// by the same factor; llama3 divides only the *low* frequencies, leaves the high
/// ones alone, and interpolates in between. A model trained with one and run with
/// the other produces fluent text whose sense of distance is wrong — long-range
/// references drift — which no norm, no perplexity spot-check, and no logit
/// comparison against a short prompt will catch. So the scheme is a closed enum
/// with named parameters, chosen once at load and never inferred.
///
/// **What is deliberately absent.** Dynamic/NTK and LongRoPE are real and are
/// not here. Each needs a term this runtime does not have — a factor recomputed
/// per sequence length, or a per-dimension table selected by how long the prompt
/// is — and each is refused by name in ``init(metadata:family:)`` rather than
/// approximated by ``linear(factor:)``, which is what "close enough" would mean
/// here.
public enum RotaryScaling: Sendable, Hashable {
    /// The frequencies the model was trained with, untouched.
    case none

    /// Every frequency divided by `factor`, which is the same as dividing every
    /// position by it. Position interpolation, the original long-context trick.
    case linear(factor: Float)

    /// Llama 3's frequency correction: high frequencies untouched, low
    /// frequencies divided by `factor`, and a smooth ramp between them.
    ///
    /// The boundary is expressed in *wavelengths* rather than in dimension
    /// indices, which is what makes it independent of the head width: a
    /// component whose wavelength is shorter than
    /// `originalContextLength / highFrequencyFactor` already completes a turn
    /// inside the trained window and needs no stretching, and one longer than
    /// `originalContextLength / lowFrequencyFactor` never completes one and
    /// needs all of it.
    case llama3(
        factor: Float,
        lowFrequencyFactor: Float,
        highFrequencyFactor: Float,
        originalContextLength: Int)

    /// YaRN's NTK-by-parts interpolation, plus the attention temperature that
    /// comes with it.
    ///
    /// **Why this one fits and dynamic/LongRoPE do not.** The ramp is a closed
    /// form over the pair index, evaluated once at load, so it is a *different
    /// frequency series and nothing else* — which is exactly what
    /// ``RotaryRequest/inverseFrequencies`` was designed to carry. The one term
    /// it needs beyond the table is the temperature, and that is a single
    /// multiplier on the attention logits, which the softmax's own scale
    /// already expresses. Nothing in the kernel learns YaRN's name.
    ///
    /// The boundaries are expressed as *rotation counts* rather than as
    /// dimension indices: `betaFast` is how many turns a component may complete
    /// inside the trained window and still need no stretching at all, and
    /// `betaSlow` is how few it may complete before it needs the whole factor.
    ///
    /// - Parameters:
    ///   - betaFast: 32 in the paper, and the default when a header omits it.
    ///   - betaSlow: 1 in the paper. Note it is the *smaller* rotation count and
    ///     therefore produces the *larger* pair index, because the count falls
    ///     as the wavelength grows.
    ///   - attentionFactor: `sqrt(1/t)` — the whole of it, whichever convention
    ///     the header used to state it. `nil` means the paper's own fit,
    ///     `0.1 · ln(factor) + 1`. See ``attentionRoot(metadata:key:factor:)``
    ///     for why "whichever convention" is load-bearing.
    case yarn(
        factor: Float,
        originalContextLength: Int,
        betaFast: Float,
        betaSlow: Float,
        attentionFactor: Float?)

    /// The inverse frequencies one head rotates by, one per rotated pair.
    ///
    /// The series is `1 / theta^(2i/headDimension)` for `i` in `0 ..< d/2`,
    /// scaled by whichever scheme this is. Returned as a table rather than
    /// recomputed per pair per token because the recomputation is a `powf` — the
    /// single most expensive scalar in the block — and it depends on nothing that
    /// changes during a generation.
    ///
    /// - Parameters:
    ///   - headDimension: width of one head. Odd widths give a table for the
    ///     pairs that exist and drop the unpaired element, matching what the
    ///     rotation itself does.
    ///   - theta: base of the geometric series, `rope_theta`.
    /// - Returns: `headDimension / 2` values, largest first.
    /// - Complexity: O(*headDimension*), once per model rather than once per
    ///   token.
    public func inverseFrequencies(headDimension: Int, theta: Float) -> [Float] {
        let half = headDimension / 2
        guard half > 0, headDimension > 0, theta > 0 else { return [] }
        var frequencies = [Float](repeating: 0, count: half)
        for pair in 0..<half {
            frequencies[pair] = 1 / powf(theta, Float(2 * pair) / Float(headDimension))
        }
        switch self {
        case .none:
            return frequencies
        case .linear(let factor):
            guard factor > 0 else { return frequencies }
            for pair in 0..<half { frequencies[pair] /= factor }
            return frequencies
        case .llama3(let factor, let low, let high, let originalContextLength):
            guard factor > 0, high > low, originalContextLength > 0 else { return frequencies }
            let trained = Float(originalContextLength)
            let longest = trained / low
            let shortest = trained / high
            for pair in 0..<half {
                let wavelength = 2 * Float.pi / frequencies[pair]
                if wavelength < shortest {
                    // Completes a full turn well inside the trained window:
                    // nothing to stretch.
                    continue
                }
                if wavelength > longest {
                    frequencies[pair] /= factor
                    continue
                }
                // Between the two: interpolate between "unscaled" and "fully
                // scaled" by how far through the band this component sits.
                let ramp = (trained / wavelength - low) / (high - low)
                frequencies[pair] =
                    (1 - ramp) * frequencies[pair] / factor + ramp * frequencies[pair]
            }
            return frequencies
        case .yarn(let factor, let trained, let betaFast, let betaSlow, _):
            guard factor > 1, trained > 0, betaFast > betaSlow, betaSlow > 0, theta > 1 else {
                return frequencies
            }
            // The published inverse of the rotation count: which pair index has
            // the wavelength that completes `rotations` turns inside the
            // trained window. `headDimension` is the *full* head width here,
            // because the count enters the frequency series as `theta^(2i/d)`.
            func correctionIndex(_ rotations: Float) -> Float {
                Float(headDimension) * logf(Float(trained) / (rotations * 2 * .pi))
                    / (2 * logf(theta))
            }
            // Floored and ceiled, and clamped against the full head width
            // rather than against the number of pairs — both are what the
            // reference implementation does, and the second is load-bearing at
            // small theta, where it leaves the slowest components short of full
            // interpolation.
            let low = Swift.max(correctionIndex(betaFast).rounded(.down), 0)
            var high = Swift.min(correctionIndex(betaSlow).rounded(.up), Float(headDimension) - 1)
            // The singularity guard the reference carries, spelled the same way
            // so a degenerate header produces the same table here as there.
            if low == high { high += 0.001 }
            for pair in 0..<half {
                let ramp = Swift.min(Swift.max((Float(pair) - low) / (high - low), 0), 1)
                // At the fast end the ramp is zero and the component is
                // extrapolated — left exactly as trained. At the slow end it is
                // one and the component is interpolated — divided by the whole
                // factor, which is what linear scaling does to every component.
                frequencies[pair] =
                    ramp * frequencies[pair] / factor + (1 - ramp) * frequencies[pair]
            }
            return frequencies
        }
    }

    /// What this scheme multiplies the attention logits by, before the softmax.
    ///
    /// `1` for every scheme but YaRN, which raises the temperature so that a
    /// stretched model's attention stays as sharp as it was trained to be.
    ///
    /// **The square is not a typo.** The paper states the temperature as
    /// `softmax(qᵀk / (t·sqrt(d)))` with `sqrt(1/t) = 0.1·ln(s) + 1`, and every
    /// reference implementation applies it by scaling *cos and sin* — which
    /// multiplies the query and the key by `sqrt(1/t)` each, so what reaches the
    /// logits is `1/t`, the square. Folding it into the softmax's scale instead
    /// is the same arithmetic in one multiplication rather than two rotations'
    /// worth, and it is the only form in which the frequency table stays a pure
    /// frequency table.
    public var attentionScale: Float {
        guard case .yarn(let factor, _, _, _, let stated) = self else { return 1 }
        // A stated root wins outright, because by the time it reaches this case
        // it *is* `sqrt(1/t)`: whichever of the two conventions the header used
        // was resolved when the scheme was read, in
        // ``attentionRoot(metadata:key:factor:)``. DeepSeek's `mscale` pair
        // resolves to one of these and its value is not the paper's fit.
        let root = stated ?? (factor > 1 ? 0.1 * logf(factor) + 1 : 1)
        return root * root
    }
}

extension RotaryScaling {
    /// Reads the scaling a checkpoint declares, in either format's vocabulary.
    ///
    /// GGUF namespaces the keys under the architecture family
    /// (`llama.rope.scaling.type`); Hugging Face and MLX put a `rope_scaling`
    /// object in `config.json`. Both are looked up, because resolving by
    /// presence rather than by ``ModelWeights/format`` is what the rest of this
    /// runtime does and a converter that mixes the two then still loads.
    ///
    /// - Parameters:
    ///   - metadata: the checkpoint's whole header.
    ///   - family: `general.architecture`, which prefixes every GGUF key.
    /// - Throws: ``EngineError/unsupportedArchitecture(feature:detail:)`` for a
    ///   scheme this runtime does not implement, or for one it implements whose
    ///   parameters are missing or nonsensical. Nothing here falls back to
    ///   ``none``: a model that asked to be stretched and was not is precisely
    ///   the silent failure this type exists to prevent.
    /// - Complexity: O(1) — a fixed number of dictionary lookups.
    public init(metadata: ModelMetadata, family: String) throws(EngineError) {
        func key(_ suffix: String) -> String { "\(family).\(suffix)" }
        let declared =
            metadata.first(of: [
                key("rope.scaling.type"), "rope_scaling.rope_type", "rope_scaling.type",
            ])?.stringValue

        // A `rope_scaling` object whose keys did not survive the loader's
        // flattening arrives as a bare array. Its *type* is unreadable, so the
        // only honest answer is to refuse: guessing the scheme from the numbers
        // it happens to contain is exactly the plausible-garbage failure.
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
            // `default` is what a recent `transformers` writes into
            // `rope_scaling.rope_type` for a model that is *not* stretched, and
            // it is spelled neither `none` nor absent. Refusing it as an unknown
            // scheme — which is what happened before — rejects a checkpoint this
            // runtime runs exactly right, which is the other half of getting a
            // gate like this correct.
            //
            // llama.cpp also writes a bare linear factor under an older key, and
            // a file with that and no type is a linearly scaled model.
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
            guard let factor, factor > 0 else {
                throw EngineError.unsupportedArchitecture(
                    feature: "llama3 RoPE scaling", detail: "no positive scaling factor")
            }
            let low = metadata["rope_scaling.low_freq_factor"]?.floatValue
            let high = metadata["rope_scaling.high_freq_factor"]?.floatValue
            let trained = metadata.first(of: [
                "rope_scaling.original_max_position_embeddings",
                key("rope.scaling.original_context_length"),
            ])?.intValue
            guard let low, let high, let trained, high > low, low > 0, trained > 0 else {
                let read = "low \(String(describing: low)), high \(String(describing: high))"
                throw EngineError.unsupportedArchitecture(
                    feature: "llama3 RoPE scaling",
                    detail:
                        "needs low_freq_factor, high_freq_factor and "
                        + "original_max_position_embeddings with high > low > 0; read "
                        + read + ", trained context \(String(describing: trained))")
            }
            self = .llama3(
                factor: factor, lowFrequencyFactor: low, highFrequencyFactor: high,
                originalContextLength: trained)
        case "yarn":
            guard let factor, factor > 0 else {
                throw EngineError.unsupportedArchitecture(
                    feature: "yarn RoPE scaling", detail: "no positive scaling factor")
            }
            let trained = metadata.first(of: [
                "rope_scaling.original_max_position_embeddings",
                key("rope.scaling.original_context_length"),
            ])?.intValue
            guard let trained, trained > 0 else {
                throw EngineError.unsupportedArchitecture(
                    feature: "yarn RoPE scaling",
                    detail:
                        "needs original_max_position_embeddings: the ramp is expressed in "
                        + "rotations inside the *trained* window, and there is no honest default "
                        + "for how long that window was")
            }
            // Unlike llama3's low and high frequency factors, these two have
            // published defaults — 32 and 1 — that every reference
            // implementation applies when a config omits them. Defaulting here
            // is therefore reading the specification, not guessing.
            let betaFast = metadata.first(of: [
                "rope_scaling.beta_fast", key("rope.scaling.yarn_beta_fast"),
            ])?.floatValue ?? 32
            let betaSlow = metadata.first(of: [
                "rope_scaling.beta_slow", key("rope.scaling.yarn_beta_slow"),
            ])?.floatValue ?? 1
            guard betaFast > betaSlow, betaSlow > 0 else {
                throw EngineError.unsupportedArchitecture(
                    feature: "yarn RoPE scaling",
                    detail:
                        "beta_fast \(betaFast) and beta_slow \(betaSlow) do not bracket a band; "
                        + "the ramp needs beta_fast > beta_slow > 0")
            }
            self = .yarn(
                factor: factor, originalContextLength: trained, betaFast: betaFast,
                betaSlow: betaSlow,
                attentionFactor: Self.attentionRoot(
                    metadata: metadata, key: key, factor: factor))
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
            // Refused under the generic wording rather than under one built from
            // the string, so that every feature this file can name is a member
            // of a finite, advertised set. A refusal nobody can enumerate is a
            // refusal nobody can be warned about.
            throw EngineError.unsupportedArchitecture(
                feature: "RoPE scaling",
                detail:
                    "the checkpoint declares a `\(other)` scheme, which this runtime does not "
                    + "recognise. It implements none, linear, llama3 and yarn; supply "
                    + "RotaryScaling explicitly if \(other) is one of them under another name")
        }
    }

    /// `sqrt(1/t)` as the header states it, or `nil` for the paper's own fit.
    ///
    /// **The two conventions are not the same number and the key says which one
    /// this is.** Hugging Face writes `attention_factor` and its reference
    /// *replaces* the fit with it — `attention_factor` is read out of
    /// `rope_scaling` and only computed as `0.1·ln(s) + 1` when absent. llama.cpp
    /// writes `attn_factor` and *multiplies*: `rope_yarn` receives it as
    /// `mscale` and does `mscale *= 1.0f + 0.1f * logf(1.0f / freq_scale)`
    /// before scaling cos and sin by it.
    ///
    /// So a GGUF stating llama.cpp's own default of `1.0` means "use the
    /// paper's fit", and reading it the Hugging Face way would set the
    /// temperature to 1 — dropping YaRN's term entirely on a checkpoint that
    /// had just been read successfully, which is the exact shape of failure
    /// this area is organised against. Nothing about the *value* distinguishes
    /// the two cases; only the key does.
    ///
    /// - Complexity: O(1).
    private static func attentionRoot(
        metadata: ModelMetadata, key: (String) -> String, factor: Float
    ) -> Float? {
        if let stated = metadata["rope_scaling.attention_factor"]?.floatValue { return stated }
        guard
            let stated = metadata.first(of: [
                key("rope.scaling.attn_factor"), key("rope.scaling.yarn_attn_factor"),
            ])?.floatValue
        else { return nil }
        return stated * (factor > 1 ? 0.1 * logf(factor) + 1 : 1)
    }

    /// The long-context schemes this runtime knows exist and does not implement.
    ///
    /// Named rather than inferred, so that ``refusableFeatures`` is a constant
    /// a caller can show a user instead of a set discovered one refused
    /// checkpoint at a time. Anything outside this list is still refused, under
    /// the generic ``refusableFeatures`` entry `RoPE scaling`.
    ///
    /// `su` is Phi-3's spelling of `longrope`; `mrope` is the multimodal variant
    /// that rotates sections of a head by different position streams.
    public static let unimplementedSchemes = ["longrope", "su", "dynamic", "mrope"]

    /// Every wording ``init(metadata:family:)`` can refuse with.
    ///
    /// Includes the schemes this runtime *does* implement, because a
    /// declaration whose parameters are missing or nonsensical is refused too:
    /// a llama3 object that lost `low_freq_factor` and a yarn object that lost
    /// the window it was trained on are both models this runtime could run and
    /// cannot read, and defaulting either one would produce a plausible table
    /// and a model that has quietly lost its sense of distance.
    public static let refusableFeatures: [String] =
        ["RoPE scaling", "linear RoPE scaling", "llama3 RoPE scaling", "yarn RoPE scaling"]
        + unimplementedSchemes.map { "\($0) RoPE scaling" }
}

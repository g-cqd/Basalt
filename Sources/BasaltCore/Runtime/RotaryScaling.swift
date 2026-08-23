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
/// **What is deliberately absent.** YaRN, dynamic/NTK, and LongRoPE are real and
/// are not here. Each needs a term this runtime does not have — an attention
/// temperature that scales the softmax, a factor recomputed per sequence length,
/// or a per-dimension table selected by how long the prompt is — and each is
/// refused by name in ``init(metadata:family:)`` rather than approximated by
/// ``linear(factor:)``, which is what "close enough" would mean here.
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
        }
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
        case nil, "none":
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
        case let other?:
            throw EngineError.unsupportedArchitecture(
                feature: "\(other) RoPE scaling",
                detail:
                    "this runtime implements none, linear and llama3. \(other) needs a term the "
                    + "forward pass does not have — an attention temperature, a factor "
                    + "recomputed per sequence length, or a table chosen by prompt length — and "
                    + "approximating it with linear scaling would change what the model means "
                    + "rather than how fast it runs")
        }
    }
}

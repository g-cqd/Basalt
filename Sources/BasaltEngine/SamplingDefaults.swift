/// Default sampling cutoffs applied when `temperature > 0` and the caller omits `topK`,
/// `topP`, or `minP` (matching llama.cpp / LM Studio conventions so creative temperatures such as
/// `1.4` stay coherent on large-vocabulary models like Gemma 4).
///
/// Any explicitly supplied value on a request overrides the corresponding default. Setting a cutoff
/// to `0` (for `topK`) or `1.0` (for `topP`) or `0.0` (for `minP`) disables that filter.
public struct SamplingDefaults: Sendable, Equatable {
    public let topK: Int?
    public let topP: Float?
    public let minP: Float?
    public let repetitionPenalty: Float

    /// Standard llama.cpp / LM Studio creative-sampling defaults: `topK = 40`, `topP = 0.95`,
    /// `minP = 0.05`, `repetitionPenalty = 1.0`.
    public static let standard = SamplingDefaults(
        topK: 40, topP: 0.95, minP: 0.05, repetitionPenalty: 1.0)

    /// Disables default cutoffs (full-vocabulary sampling when request fields are omitted).
    public static let unrestricted = SamplingDefaults(
        topK: nil, topP: nil, minP: nil, repetitionPenalty: 1.0)

    public init(
        topK: Int? = 40,
        topP: Float? = 0.95,
        minP: Float? = 0.05,
        repetitionPenalty: Float = 1.0
    ) {
        self.topK = topK.flatMap { $0 > 0 ? $0 : nil }
        self.topP = topP.flatMap { $0 > 0 && $0 < 1.0 ? $0 : nil }
        self.minP = minP.flatMap { $0 > 0 && $0 < 1.0 ? $0 : nil }
        self.repetitionPenalty = repetitionPenalty
    }

    /// Returns architecture-recommended sampling defaults (e.g. Gemma 2/3/4 recommends `topK = 64`,
    /// `topP = 0.95`, `minP = 0.05`), falling back to `.standard`.
    public static func recommended(forArchitecture architecture: String) -> SamplingDefaults {
        let lower = architecture.lowercased()
        if lower.hasPrefix("gemma") {
            return SamplingDefaults(topK: 64, topP: 0.95, minP: 0.05, repetitionPenalty: 1.0)
        }
        if lower.hasPrefix("qwen3") {
            return SamplingDefaults(topK: 20, topP: 0.95, minP: 0.05, repetitionPenalty: 1.0)
        }
        return .standard
    }

    /// Resolves effective sampling parameters for a request: explicit request fields override
    /// defaults; passing `topK == 0`, `topP >= 1.0`, or `minP <= 0` disables that filter.
    public func resolve(
        topK requestedTopK: Int?,
        topP requestedTopP: Float?,
        minP requestedMinP: Float?
    ) -> (topK: Int?, topP: Float?, minP: Float?) {
        let k: Int? =
            if let explicit = requestedTopK {
                explicit > 0 ? explicit : nil
            } else {
                topK
            }
        let p: Float? =
            if let explicit = requestedTopP {
                (explicit > 0 && explicit < 1.0) ? explicit : nil
            } else {
                topP
            }
        let m: Float? =
            if let explicit = requestedMinP {
                (explicit > 0 && explicit < 1.0) ? explicit : nil
            } else {
                minP
            }
        return (k, p, m)
    }
}

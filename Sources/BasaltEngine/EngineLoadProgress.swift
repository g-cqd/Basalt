import BasaltCore

/// Lifecycle phases reported during `BasaltEngineSession` initialization so embedding apps
/// can render accurate loading progress instead of an indeterminate spinner.
public enum EngineLoadPhase: Sendable, Equatable, CustomStringConvertible {
    /// Memory-mapping weights and validating tensor headers.
    case mappingWeights
    /// Reading every weight into memory and locking it there (`lockWeights`).
    case lockingWeights
    /// Loading embedded GGUF vocabulary or sidecar `tokenizer.json`.
    case loadingTokenizer
    /// Probing Apple Silicon compute fabrics (Metal, AMX, Accelerate, ANE).
    case probingBackends
    /// Instantiating transformer layers, embedding model, and optional ANE compilation.
    case buildingModel
    /// Precompiling the Metal decode graph (`preparingDecode`).
    case compilingDecode
    /// Precompiling chunked Metal prefill widths (`preparingPrefill`).
    case compilingPrefill
    /// Loading optional draft, DFlash, or vision projector (`mmproj`) weights.
    case loadingAuxiliary(String)
    /// Session is ready for generation and embedding requests.
    case ready

    /// Suggested normalized progress value in `0.0 ... 1.0` for progress bars.
    public var fractionCompleted: Double {
        switch self {
            case .mappingWeights: 0.10
            case .lockingWeights: 0.15
            case .loadingTokenizer: 0.20
            case .probingBackends: 0.25
            case .buildingModel: 0.40
            case .compilingDecode: 0.70
            case .compilingPrefill: 0.90
            case .loadingAuxiliary: 0.95
            case .ready: 1.00
        }
    }

    public var description: String {
        switch self {
            case .mappingWeights: "Mapping model weights"
            case .lockingWeights: "Locking model weights in memory"
            case .loadingTokenizer: "Loading tokenizer"
            case .probingBackends: "Probing Apple Silicon backends"
            case .buildingModel: "Building transformer layers"
            case .compilingDecode: "Compiling Metal decode graph"
            case .compilingPrefill: "Compiling Metal prefill widths"
            case .loadingAuxiliary(let name): "Loading \(name)"
            case .ready: "Ready"
        }
    }
}

extension BasaltEngineSession {
    /// Locks the weights when asked, before any backend reads one: the kernel checks a lock's whole size against the
    /// wire limit up front, so a lock taken after the GPU has wired the pages would be refused for counting them twice.
    /// Returns the bytes locked, or 0.
    static func lockIfAsked(
        _ weights: ModelWeights, _ lockWeights: Bool, progress: (@Sendable (EngineLoadPhase) -> Void)?
    ) throws(EngineError) -> Int {
        guard lockWeights else { return 0 }
        progress?(.lockingWeights)
        return try weights.lockResident()
    }
}

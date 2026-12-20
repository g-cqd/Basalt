public import Foundation

#if canImport(Darwin)
    import Darwin
#elseif canImport(Glibc)
    import Glibc
#elseif canImport(Musl)
    import Musl
#endif

public enum EngineError: Error, LocalizedError, Sendable, Hashable {
    case misalignedTensor(elements: Int, blockSize: Int)

    case invalidShape(dimensions: [Int])

    case shapeMismatch(expected: [Int], actual: [Int])

    case unrecognisedFormat(path: String)

    case unsupportedVersion(found: UInt64, supported: ClosedRange<UInt64>)

    case truncatedFile(path: String, needed: Int, available: Int)

    case malformedField(String)

    case missingMetadata(key: String)

    case metadataTypeMismatch(key: String, expected: String)

    case unsupportedQuantisation(String)

    case unreadableFile(path: String, errno: Int32)

    case missingTensor(name: String)

    /// Distinct from `malformedField`: the file is valid, but running it here would silently drop an arithmetic term and produce fluent-but-wrong output no downstream check would catch.
    case unsupportedArchitecture(feature: String, detail: String)

    case noBackendAvailable(operation: String)

    case unsupportedOperation(backend: String, operation: String)

    /// On this machine the Metal single-allocation ceiling (8.888 GiB) is below the 13.00 GiB working set, so a large weight matrix hits this before it exhausts memory.
    case allocationTooLarge(requested: Int, limit: Int)

    case invalidCalibration(String)

    /// Distinct from `allocationTooLarge`: this is about ring positions at run time, after the cache already refused to reallocate, not bytes at construction.
    case cacheCapacityExceeded(requested: Int, capacity: Int)

    /// A new generation starts at position zero. Reset the cache before reusing it for another sequence.
    case cacheNotEmpty

    /// A forward failed after sequence state could change. Reset before further inference.
    case cacheStateInvalid

    /// Every token's logit is `-infinity` once the bias, the penalties and the constraint have been applied, so there is nothing to choose and a ban cannot hold. A sampler would otherwise answer with token 0.
    case noTokenAllowed

    /// The kernel refused to wire a model file (`mlock`), usually because the machine's user wire limit cannot take
    /// it on top of what is already wired. `wiredBytes` and `wireLimitBytes` are as read when it refused, if readable.
    case cannotLockMemory(path: String, bytes: Int, errno: Int32, wiredBytes: Int?, wireLimitBytes: Int?)

    public var errorDescription: String? {
        switch self {
            case .misalignedTensor(let elements, let blockSize):
                "Tensor element count (\(elements)) is not aligned to block size \(blockSize)."
            case .invalidShape(let dimensions):
                "Invalid tensor shape \(dimensions)."
            case .shapeMismatch(let expected, let actual):
                "Tensor shape mismatch: expected \(expected), got \(actual)."
            case .unrecognisedFormat(let path):
                "Unrecognised model file format at '\(URL(fileURLWithPath: path).lastPathComponent)'."
            case .unsupportedVersion(let found, let supported):
                "Unsupported model format version \(found) (supported: \(supported.lowerBound)–\(supported.upperBound))."
            case .truncatedFile(let path, let needed, let available):
                "Model file '\(URL(fileURLWithPath: path).lastPathComponent)' is truncated (needed \(needed) bytes, file has \(available))."
            case .malformedField(let detail):
                "Malformed model metadata or input: \(detail)."
            case .missingMetadata(let key):
                "Required model metadata key '\(key)' is missing."
            case .metadataTypeMismatch(let key, let expected):
                "Model metadata key '\(key)' does not have expected type \(expected)."
            case .unsupportedQuantisation(let name):
                "Quantisation format '\(name)' is not supported."
            case .unreadableFile(let path, let code):
                "Could not read file '\(URL(fileURLWithPath: path).lastPathComponent)' (POSIX errno \(code))."
            case .missingTensor(let name):
                "Required tensor or model '\(name)' was not found."
            case .unsupportedArchitecture(let feature, let detail):
                "Unsupported model architecture feature '\(feature)': \(detail)."
            case .noBackendAvailable(let operation):
                "No compute backend is available to run '\(operation)'."
            case .unsupportedOperation(let backend, let operation):
                "Backend '\(backend)' cannot run '\(operation)'."
            case .allocationTooLarge(let requested, let limit):
                "Requested GPU allocation (\(requested) bytes) exceeds device limit (\(limit) bytes)."
            case .invalidCalibration(let detail):
                "Invalid backend calibration profile: \(detail)."
            case .cacheCapacityExceeded(let requested, let capacity):
                "Prompt length (\(requested) tokens) exceeds context capacity (\(capacity) tokens)."
            case .cacheNotEmpty:
                "KV cache must be reset before starting a new sequence."
            case .cacheStateInvalid:
                "KV cache state became invalid after an error; reset before continuing."
            case .noTokenAllowed:
                "Sampling constraints left no valid token to generate."
            case .cannotLockMemory(let path, let bytes, let code, let wired, let limit):
                Self.lockFailure(path: path, bytes: bytes, code: code, wired: wired, limit: limit)
        }
    }

    private static func lockFailure(path: String, bytes: Int, code: Int32, wired: Int?, limit: Int?) -> String {
        let name = URL(fileURLWithPath: path).lastPathComponent
        // A fixed locale: a diagnostic reads the same on every machine.
        let gigabytes = { (value: Int) in
            (Double(value) / 1e9)
                .formatted(
                    .number.precision(.fractionLength(2)).locale(Locale(identifier: "en_US_POSIX")))
        }
        let reason = unsafe String(cString: strerror(code))
        var text = "Could not lock '\(name)' (\(gigabytes(bytes)) GB) in memory: \(reason)."
        if let wired, let limit {
            text +=
                " \(gigabytes(wired)) GB is already wired against a limit of \(gigabytes(limit)) GB"
                + " (vm.user_wire_limit); free memory or run without locking."
        }
        return text
    }
}

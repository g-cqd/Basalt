public enum EngineError: Error, Sendable, Hashable {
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
}

/// Every way the engine can refuse, in one typed error.
///
/// One error type across loading, dispatch, and compute is a deliberate
/// simplification: a caller driving a generation loop cannot usefully react
/// differently to "this file is truncated" and "no backend supports fp16", and
/// splitting them would force `throws(any Error)` at every seam where the two
/// meet. Typed throws is only worth having if the type stays nameable.
public enum EngineError: Error, Sendable, Hashable {
    // MARK: Tensor and shape

    /// A tensor's element count is not a whole number of quantisation blocks.
    case misalignedTensor(elements: Int, blockSize: Int)

    /// A shape's dimensions multiply out to something that cannot be indexed,
    /// or a dimension is negative.
    case invalidShape(dimensions: [Int])

    /// Two operands that must agree on a dimension do not.
    case shapeMismatch(expected: [Int], actual: [Int])

    // MARK: Model files

    /// The file does not begin with the magic this loader expects.
    case unrecognisedFormat(path: String)

    /// The file is recognisably the right format but a version this loader
    /// does not implement.
    case unsupportedVersion(found: UInt64, supported: ClosedRange<UInt64>)

    /// The file ends inside a structure the parser was reading. Carries the
    /// offset so a truncated download is distinguishable from a malformed one.
    case truncatedFile(path: String, needed: Int, available: Int)

    /// A field held a value outside what the format permits — an unknown type
    /// tag, a negative length, an offset past the end.
    case malformedField(String)

    /// A key the runtime needs to build a transformer is absent.
    case missingMetadata(key: String)

    /// A key is present but holds a different type than the runtime needs.
    case metadataTypeMismatch(key: String, expected: String)

    /// The file uses a quantisation this build does not implement.
    case unsupportedQuantisation(String)

    /// The file could not be opened or mapped.
    case unreadableFile(path: String, errno: Int32)

    /// The named tensor is not in this model.
    case missingTensor(name: String)

    /// The checkpoint needs an architectural feature this runtime does not
    /// implement.
    ///
    /// **Why this is its own case rather than a `malformedField`.** Nothing is
    /// wrong with the file: it is a perfectly good Gemma, or a Qwen2 with
    /// attention biases, and some other engine runs it. What is wrong is that
    /// running it *here* would mean silently dropping a term from the
    /// arithmetic, and a transformer missing one term does not crash or produce
    /// noise — it produces fluent text that means something slightly different.
    /// That failure is invisible to every downstream check, so the only safe
    /// place to catch it is at load, by name.
    ///
    /// - Parameters:
    ///   - feature: what the checkpoint wants, in the runtime's own vocabulary
    ///     — `sliding-window attention`, `QK normalisation`, `attention bias`.
    ///   - detail: the evidence, so the refusal can be checked without a
    ///     debugger: the metadata key that said so, or the tensor whose presence
    ///     gave it away.
    case unsupportedArchitecture(feature: String, detail: String)

    // MARK: Dispatch and compute

    /// No registered backend accepted the operation. Carries the description so
    /// the gap is legible without a debugger.
    case noBackendAvailable(operation: String)

    /// A backend was asked for an operation it declared it does not support,
    /// which means a dispatcher and a capability disagreed.
    case unsupportedOperation(backend: String, operation: String)

    /// The operation needs more memory than the chosen backend can allocate at
    /// once. On this machine the Metal single-allocation ceiling is 8.888 GiB
    /// against a 13.00 GiB working set, so a large weight matrix hits this
    /// before it exhausts memory and must be split.
    case allocationTooLarge(requested: Int, limit: Int)

    /// A calibration file could not be read or does not match the schema.
    case invalidCalibration(String)

    // MARK: Cache

    /// A key/value cache was asked to hold more positions than it was built
    /// for, and its eviction policy does not permit dropping any.
    ///
    /// Both numbers are carried because the fix is always one of them: shorten
    /// the step, raise the capacity, or choose a rolling window. Distinct from
    /// ``allocationTooLarge(requested:limit:)``, which is about bytes at
    /// construction; this is about positions at run time, and the cache has
    /// already refused to reallocate.
    case cacheCapacityExceeded(requested: Int, capacity: Int)
}

import BasaltCore

/// A tensor shape the accelerator's compiler will accept, and the MIL spelling
/// of it.
///
/// The set is small and was found by sweeping rank and extent with an identity
/// body, so that only the signature was under test. Two things make this type
/// worth having rather than validating inline:
///
/// - **`[1, C, S, 1]` compiles and then fails at evaluate.** A backend that
///   checks only compilation ships it and discovers the problem inside a token.
///   It is rejected here, at lowering time, with a message that says which of
///   the two it is.
/// - MIL prints shapes outermost-first while ``TensorShape`` stores them
///   innermost-first, so every shape in this package crosses one reversal. Doing
///   it in one place means it is either right everywhere or wrong everywhere,
///   and there is a test for it.
public enum ANETensorLayout: Sendable, Hashable {
    /// `[1, C, 1, S]` — the layout a transformer activation wants, and the only
    /// rank-4 form that survives evaluate. `C` is the model width and `S` the
    /// token count, so a decode step is `S == 1`.
    ///
    /// The 9534 GFLOP/s measurement is a 1x1 convolution over this layout.
    case channelSequence(channels: Int, sequence: Int)

    /// `[1, H, W]`.
    case batchedMatrix(rows: Int, columns: Int)

    /// `[M, N]`, which subsumes `[1, N]`. The layout `matmul` takes.
    case matrix(rows: Int, columns: Int)

    /// `[N]`.
    case vector(count: Int)

    /// Extents as MIL prints them, outermost first.
    public var milDimensions: [Int] {
        switch self {
        case .channelSequence(let channels, let sequence): [1, channels, 1, sequence]
        case .batchedMatrix(let rows, let columns): [1, rows, columns]
        case .matrix(let rows, let columns): [rows, columns]
        case .vector(let count): [count]
        }
    }

    /// The MIL type spelling, e.g. `tensor<fp16, [1, 64, 1, 32]>`.
    public var milType: String {
        "tensor<fp16, \(Self.milShape(milDimensions))>"
    }

    /// The channel axis extent, for the layouts that have one.
    ///
    /// Used to decide the declared shape of a per-channel constant, which must
    /// be `[1, C, 1, 1]` and not the `[C]` its rank would suggest.
    public var channelCount: Int? {
        if case .channelSequence(let channels, _) = self { channels } else { nil }
    }

    /// Total elements, which is also the fp16 byte count halved.
    public var elementCount: Int {
        milDimensions.reduce(1, *)
    }

    // MARK: - Surface geometry

    /// Extent of the innermost axis — the one that gets padded.
    public var rowElementCount: Int { milDimensions.last ?? 1 }

    /// Number of rows, i.e. every other axis multiplied out.
    public var rowCount: Int { elementCount / max(rowElementCount, 1) }

    /// Bytes one row of real data occupies.
    public var rowByteCount: Int { rowElementCount * 2 }

    /// Bytes between the starts of two consecutive rows in an IOSurface.
    ///
    /// **This is not `rowByteCount`.** The hardware pads the innermost axis to
    /// ``ANEGraphConstraints/surfaceRowAlignmentBytes``, and a caller that
    /// assumes a dense layout gets either a cancelled request or silently wrong
    /// numbers. See that property for why it went unnoticed for so long.
    public var rowStrideByteCount: Int {
        let alignment = ANEGraphConstraints.surfaceRowAlignmentBytes
        return (rowByteCount + alignment - 1) / alignment * alignment
    }

    /// Bytes an IOSurface for this tensor must be allocated with.
    public var surfaceByteCount: Int { rowCount * rowStrideByteCount }

    /// Whether the padded layout and the dense one coincide.
    ///
    /// True exactly when the innermost extent is a multiple of 32 fp16 elements
    /// — which every shape in the original measurements happened to be.
    public var isDenselyPacked: Bool { rowByteCount == rowStrideByteCount }

    /// Renders a dimension list the way MIL spells it.
    static func milShape(_ dimensions: [Int]) -> String {
        "[" + dimensions.map(String.init).joined(separator: ", ") + "]"
    }

    /// Classifies a shape, or refuses it with the reason.
    ///
    /// - Parameters:
    ///   - shape: extents innermost-first, this package's convention.
    ///   - value: the name to put in a refusal, so the message names the edge
    ///     rather than a rank.
    /// - Throws: ``EngineError/unsupportedOperation(backend:operation:)``. That
    ///   one case for every refusal is deliberate: ``GraphBackend/compile(_:)``
    ///   documents it as "split here", so a shape this backend cannot take
    ///   becomes a partition decision rather than a failed load.
    /// - Complexity: O(*rank*).
    public static func classify(
        _ shape: TensorShape, of value: String
    ) throws(EngineError) -> ANETensorLayout {
        // MIL prints outermost-first; TensorShape stores innermost-first.
        try classify(milDimensions: shape.reversed, of: value)
    }

    /// Classifies extents already in MIL order, outermost first.
    ///
    /// The form a reduction needs: replacing one extent with 1 produces MIL
    /// dimensions directly, and re-classifying them proves the result is still
    /// a shape this hardware accepts before it is emitted.
    ///
    /// - Complexity: O(*rank*).
    public static func classify(
        milDimensions dimensions: [Int], of value: String
    ) throws(EngineError) -> ANETensorLayout {
        guard dimensions.allSatisfy({ $0 > 0 }) else {
            throw refusal("\(value): shape \(milShape(dimensions)) has a zero or negative extent")
        }
        switch dimensions.count {
        case 1:
            return .vector(count: dimensions[0])
        case 2:
            return .matrix(rows: dimensions[0], columns: dimensions[1])
        case 3:
            guard dimensions[0] == 1 else {
                throw refusal(
                    "\(value): rank-3 shape \(milShape(dimensions)) needs a leading 1; "
                        + "only [1, H, W] is accepted on build \(ANEGraphConstraints.verifiedBuild)")
            }
            return .batchedMatrix(rows: dimensions[1], columns: dimensions[2])
        case 4:
            guard dimensions[0] == 1 else {
                throw refusal(
                    "\(value): rank-4 shape \(milShape(dimensions)) needs a leading 1")
            }
            guard dimensions[2] == 1 else {
                throw refusal(
                    "\(value): rank-4 shape \(milShape(dimensions)) puts the extent on axis 2. "
                        + "[1, C, S, 1] compiles and then fails at evaluate on build "
                        + "\(ANEGraphConstraints.verifiedBuild); use [1, C, 1, S]")
            }
            return .channelSequence(channels: dimensions[1], sequence: dimensions[3])
        default:
            throw refusal(
                "\(value): rank \(dimensions.count) is outside the accepted set "
                    + "[1, C, 1, S] / [1, H, W] / [M, N] / [N]")
        }
    }

    /// The declared shape for a constant that broadcasts against this layout.
    ///
    /// Not cosmetic. A per-channel gain declared `[C]` or `[1, C]` is **rejected
    /// at compile**, while the same bytes declared `[1, C, 1, 1]` compile and
    /// produce correct values. Every normalisation with a learned gain depends
    /// on getting this right, and nothing about the failure says so.
    ///
    /// - Returns: `nil` when the constant cannot broadcast against this layout
    ///   at all, which the caller turns into a refusal naming both shapes.
    /// - Complexity: O(1).
    public func broadcastDimensions(forConstantWith elementCount: Int) -> [Int]? {
        if elementCount == self.elementCount { return milDimensions }
        if elementCount == 1 { return milDimensions.map { _ in 1 } }
        switch self {
        case .channelSequence(let channels, _) where elementCount == channels:
            return [1, channels, 1, 1]
        case .batchedMatrix(let rows, _) where elementCount == rows:
            return [1, rows, 1]
        case .matrix(_, let columns) where elementCount == columns:
            return [1, columns]
        case .vector, .matrix, .batchedMatrix, .channelSequence:
            return nil
        }
    }
}

/// Builds the one refusal this package raises.
///
/// - Complexity: O(1).
func refusal(_ detail: String) -> EngineError {
    .unsupportedOperation(backend: ANEGraphBackendIdentifier.rawValue, operation: detail)
}

/// The name this backend answers to, needed by ``refusal(_:)`` before the
/// backend type itself exists.
let ANEGraphBackendIdentifier: BackendIdentifier = "ane.compiled"

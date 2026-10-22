public import BasaltCore

/// `[1, C, S, 1]` compiles and then fails at evaluate — rejected here, at lowering time, rather than shipped.
public enum ANETensorLayout: Sendable, Hashable {
    /// The only rank-4 form that survives evaluate; C is the model width, S the token count, so a decode step is S == 1.
    case channelSequence(channels: Int, sequence: Int)

    case batchedMatrix(rows: Int, columns: Int)

    case matrix(rows: Int, columns: Int)

    case vector(count: Int)

    public var milDimensions: [Int] {
        switch self {
            case .channelSequence(let channels, let sequence): [1, channels, 1, sequence]
            case .batchedMatrix(let rows, let columns): [1, rows, columns]
            case .matrix(let rows, let columns): [rows, columns]
            case .vector(let count): [count]
        }
    }

    public var milType: String {
        "tensor<fp16, \(Self.milShape(milDimensions))>"
    }

    public var channelCount: Int? {
        if case .channelSequence(let channels, _) = self { channels } else { nil }
    }

    public var elementCount: Int {
        milDimensions.reduce(1, *)
    }

    public var rowElementCount: Int { milDimensions.last ?? 1 }

    public var rowCount: Int { elementCount / max(rowElementCount, 1) }

    public var rowByteCount: Int { rowElementCount * 2 }

    /// Not `rowByteCount`: the hardware pads the innermost axis to `ANEGraphConstraints.surfaceRowAlignmentBytes`, and assuming dense layout gives a cancelled request or silently wrong numbers.
    public var rowStrideByteCount: Int {
        let alignment = ANEGraphConstraints.surfaceRowAlignmentBytes
        return (rowByteCount + alignment - 1) / alignment * alignment
    }

    public var surfaceByteCount: Int { rowCount * rowStrideByteCount }

    /// True exactly when the innermost extent is a multiple of 32 fp16 elements — the coincidence that hid the padding bug for so long.
    public var isDenselyPacked: Bool { rowByteCount == rowStrideByteCount }

    static func milShape(_ dimensions: [Int]) -> String {
        "[" + dimensions.map(String.init).joined(separator: ", ") + "]"
    }

    public static func classify(
        _ shape: TensorShape, of value: String
    ) throws(EngineError) -> ANETensorLayout {
        // MIL prints outermost-first; TensorShape stores innermost-first.
        try classify(milDimensions: shape.reversed, of: value)
    }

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

func refusal(_ detail: String) -> EngineError {
    .unsupportedOperation(backend: ANEGraphBackendIdentifier.rawValue, operation: detail)
}

let ANEGraphBackendIdentifier: BackendIdentifier = "ane.compiled"

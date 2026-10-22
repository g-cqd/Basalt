/// Deliberately small — every decoder-only transformer decomposes into these seven. Adding an eighth is a protocol change, so the bar is that no existing kind can express it.
public enum OperationKind: String, Sendable, Hashable, Codable, CaseIterable {
    case gemm
    case gemv
    case rmsNorm
    case softmax
    case rope
    case activation
    case dequantise
}

/// Shape is part of the identity on purpose: the best backend for a GEMM isn't the best for a GEMV, and within one kind, small operations can be faster on CPU than accelerator (submission dominates) — a shapeless descriptor couldn't express either.
public struct OperationDescriptor: Sendable, Hashable {
    public var kind: OperationKind

    /// Tokens, for a projection: 1 during decode, prompt length during prefill — the number that separates bandwidth-bound from compute-bound.
    public var rows: Int

    public var columns: Int

    public var inner: Int

    public var batchCount: Int

    public var activationType: TensorDataType

    public var weightQuantisation: QuantisationScheme

    /// Separate from `activationType` because they genuinely differ — fp16 activations with fp32 accumulation is standard, and a backend limited to activation-type accumulation must be able to say so.
    public var accumulatorType: TensorDataType

    /// `nil` means dense (every weight read) — NOT the common case for MoE/nested checkpoints; treating a sparse one as dense overstates bytes moved 3x+ and misprices every decode step by the same factor.
    public var activeWeightElements: Int?

    /// Not folded into `activeWeightElements`: under grouped-query attention the cache is read once per KV head while arithmetic runs once per query head, so bytes and FLOPs scale by different factors — this enters `trafficByteCount` only, never `flopCount`.
    public var keyValueCacheByteCount: Int

    public init(
        kind: OperationKind,
        rows: Int,
        columns: Int,
        inner: Int,
        batchCount: Int = 1,
        activationType: TensorDataType = .float32,
        weightQuantisation: QuantisationScheme = .none(.float32),
        accumulatorType: TensorDataType = .float32,
        activeWeightElements: Int? = nil,
        keyValueCacheByteCount: Int = 0
    ) {
        self.kind = kind
        self.rows = rows
        self.columns = columns
        self.inner = inner
        self.batchCount = batchCount
        self.activationType = activationType
        self.weightQuantisation = weightQuantisation
        self.accumulatorType = accumulatorType
        self.activeWeightElements = activeWeightElements
        self.keyValueCacheByteCount = keyValueCacheByteCount
    }

    public var effectiveWeightElements: Int {
        activeWeightElements ?? (columns * inner)
    }

    /// Multiply-accumulates count as two FLOPs each — matching the probe harness's convention, so a measured GFLOP/s figure is directly comparable to a cost predicted here.
    public var flopCount: Int {
        let elements = rows * columns * batchCount
        return switch kind {
            // Sparse activation cuts arithmetic in the same proportion as bytes: an expert that doesn't fire is neither read nor multiplied.
            case .gemm, .gemv: 2 * rows * batchCount * effectiveWeightElements
            case .rmsNorm: 4 * elements
            case .softmax: 5 * elements
            case .rope: 6 * elements
            case .activation: 4 * elements
            case .dequantise: 4 * elements
        }
    }

    public var trafficByteCount: Int {
        let activationBytes =
            activationType.byteWidth * (rows * inner + rows * columns) * batchCount
        let operandBytes =
            switch kind {
                case .gemm, .gemv:
                    (effectiveWeightElements / Swift.max(weightQuantisation.blockElementCount, 1))
                        * weightQuantisation.blockByteCount + activationBytes
                case .dequantise:
                    ((rows * columns) / Swift.max(weightQuantisation.blockElementCount, 1))
                        * weightQuantisation.blockByteCount
                        + weightQuantisation.dequantisedType.byteCount(forElements: rows * columns)
                case .rmsNorm, .softmax, .rope, .activation:
                    2 * activationType.byteWidth * rows * columns * batchCount
            }
        return operandBytes + keyValueCacheByteCount
    }

    /// The roofline x-axis. Measured ridge points on this machine run 24-92 depending on unit; an fp16 decode GEMV sits at ~1.0 — deep in memory-bound territory, which is why no compute unit can improve it and the only lever left is fewer bytes per token.
    public var arithmeticIntensity: Double {
        let traffic = trafficByteCount
        return traffic > 0 ? Double(flopCount) / Double(traffic) : 0
    }

    public var isDecodeShaped: Bool { kind == .gemv || rows == 1 }
}

extension OperationDescriptor: CustomStringConvertible {
    public var description: String {
        let active = activeWeightElements.map { " active=\($0)" } ?? ""
        let cache = keyValueCacheByteCount > 0 ? " kv=\(keyValueCacheByteCount)" : ""
        return "\(kind.rawValue)(m=\(rows) n=\(columns) k=\(inner) b=\(batchCount) "
            + "act=\(activationType.rawValue) w=\(weightQuantisation)\(active)\(cache))"
    }
}

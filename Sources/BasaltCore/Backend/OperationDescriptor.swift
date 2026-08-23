/// The primitive a transformer layer is asking for.
///
/// Deliberately small. Everything a decoder-only transformer does decomposes
/// into these seven, and a backend that implements them can run a model it has
/// never seen. Adding an eighth is a protocol change, so the bar is that no
/// existing kind can express it.
public enum OperationKind: String, Sendable, Hashable, Codable, CaseIterable {
    /// Matrix times matrix: prefill, and any batched projection.
    case gemm
    /// Matrix times vector: one decode step.
    case gemv
    /// Root-mean-square normalisation with a learned gain.
    case rmsNorm
    /// Row-wise softmax, optionally scaled and causally masked.
    case softmax
    /// Rotary position embedding applied in place over head pairs.
    case rope
    /// Pointwise non-linearity — SiLU or GeLU, gated or not.
    case activation
    /// Unpacking quantised weights into a float type.
    case dequantise
}

/// Everything the dispatcher needs to price one operation.
///
/// Shape is part of the identity on purpose. The measurements say the best
/// backend for a GEMM is not the best backend for a GEMV — prefill fp16 spans
/// 259 to 5189 GFLOP/s across APIs while decode is pinned at 54-59 GB/s
/// whatever runs it — and they further say that *within* one kind, a small
/// enough operation is faster on the CPU than on an accelerator because
/// submission dominates (a 512-shaped matmul measured 0.33 ms on CPU against
/// 0.44 ms on the ANE). A descriptor without a shape could not express either
/// fact.
public struct OperationDescriptor: Sendable, Hashable {
    public var kind: OperationKind

    /// Output rows. Tokens, for a projection: 1 during decode, the prompt
    /// length during prefill. This single number is what separates the
    /// bandwidth-bound regime from the compute-bound one.
    public var rows: Int

    /// Output columns — the number of output features.
    public var columns: Int

    /// Reduction length: the shared inner dimension of a matrix product, or
    /// the row length of an elementwise or reduction op.
    public var inner: Int

    /// Independent repetitions, e.g. attention heads.
    public var batchCount: Int

    /// Element type of the activations flowing through.
    public var activationType: TensorDataType

    /// How the weight operand is packed, if there is one.
    public var weightQuantisation: QuantisationScheme

    /// Element type accumulation happens in.
    ///
    /// Separate from ``activationType`` because they genuinely differ: fp16
    /// activations with fp32 accumulation is the standard arrangement, and a
    /// backend that can only accumulate in the activation type has to be able
    /// to say so.
    public var accumulatorType: TensorDataType

    /// Weight elements this operation will actually read, when that is fewer
    /// than `columns * inner`.
    ///
    /// `nil` means dense: every weight is read. It is *not* the common case
    /// for the models this engine is aimed at. A mixture-of-experts checkpoint
    /// fires a handful of experts per token, and a nested or per-layer-embedding
    /// checkpoint — the Gemma "E4B" shape, 12B stored against roughly 4B active
    /// — reads a sub-tensor of each stored tensor. Treating either as dense
    /// overstates the bytes moved by three times or more.
    ///
    /// That error is not cosmetic, because decode sits on the memory roof at
    /// 96-104% of peak read: the bytes term *is* the prediction. A dispatcher
    /// that assumes dense residency prices every decode step three times too
    /// slow, stops distinguishing the backends correctly, and — worse — hides
    /// the one real lever, which is reading fewer bytes per token.
    public var activeWeightElements: Int?

    /// Bytes of key/value cache this operation streams, over and above its
    /// weights and its activations.
    ///
    /// The second half of what a decode step reads, and the half that grows.
    /// Weight bytes are fixed by the checkpoint; cache bytes are the context
    /// length multiplied by ``KeyValueCacheShape/bytesPerToken``, and at 32K on
    /// an 8B grouped-query model the two are the same order — 4.29 GB of fp16
    /// cache against roughly 4.5 GB of 4-bit weights. Since decode runs at
    /// 96-104% of the memory roof, a term that doubles the bytes halves the
    /// token rate, so leaving it out does not make the prediction slightly
    /// optimistic; it makes it wrong by 2x at the lengths a long conversation
    /// actually reaches.
    ///
    /// **Why it is not simply more weight elements.** Grouped-query attention
    /// shares one key/value plane across several query heads: the cache is read
    /// once per key/value head while the arithmetic runs once per query head. So
    /// the bytes and the FLOPs scale by different factors — four apart on the
    /// routine 32-against-8 arrangement — and no single element count can
    /// produce both. This term therefore enters ``trafficByteCount`` and stays
    /// out of ``flopCount``.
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

    /// Weight elements actually read: ``activeWeightElements`` when stated,
    /// the full matrix otherwise.
    public var effectiveWeightElements: Int {
        activeWeightElements ?? (columns * inner)
    }

    /// Multiply-accumulates, counted as two FLOPs each — the same accounting
    /// the probes used (`2 * n^3` for a square GEMM), so a GFLOP/s figure
    /// measured there is directly comparable to a cost predicted here.
    public var flopCount: Int {
        let elements = rows * columns * batchCount
        return switch kind {
        // Sparse activation cuts the arithmetic in the same proportion as the
        // bytes: an expert that does not fire is neither read nor multiplied.
        case .gemm, .gemv: 2 * rows * batchCount * effectiveWeightElements
        // sum of squares, one reciprocal square root, one scale, one gain
        case .rmsNorm: 4 * elements
        // max, subtract, exp, sum, divide
        case .softmax: 5 * elements
        // two multiplies and an add per element of each rotated pair
        case .rope: 6 * elements
        // worst case is SiLU: one exp, one add, one reciprocal, one multiply
        case .activation: 4 * elements
        // a shift, a subtract and a multiply-add per weight
        case .dequantise: 4 * elements
        }
    }

    /// Bytes that must cross the memory bus at least once.
    ///
    /// Weights dominate and are counted at their *packed* size and their
    /// *active* size, because that is what the bus actually carries. Both
    /// reductions are the same lever seen twice: a Q4_K matrix at 4.5 bits per
    /// weight moves 3.5x less than fp16, and a checkpoint that activates a
    /// third of itself per token moves three times less again. Since decode is
    /// bandwidth-bound, each ratio is a token-rate ratio. Activations are
    /// counted in and out.
    ///
    /// ``keyValueCacheByteCount`` is added on top of all of it, because at long
    /// context the cache is not a rounding error against the weights — it is the
    /// same size as them.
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

    /// FLOPs per byte moved.
    ///
    /// The roofline x-axis, counting two FLOPs per multiply-accumulate to match
    /// the `2n^3` the probes used. Measured ridge points on this machine are 24
    /// to 92 depending on unit; an fp16 decode GEMV sits at 1.0 — 0.5
    /// multiply-accumulates per byte — which is why no compute unit can improve
    /// it and why the only lever left is fewer bytes per token.
    public var arithmeticIntensity: Double {
        let traffic = trafficByteCount
        return traffic > 0 ? Double(flopCount) / Double(traffic) : 0
    }

    /// Whether this is a single-token step rather than a batch.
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

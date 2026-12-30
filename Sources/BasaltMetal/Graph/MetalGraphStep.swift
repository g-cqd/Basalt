import BasaltCore
import Metal

#if canImport(MetalPerformanceShaders)
    import MetalPerformanceShaders
#endif

struct MetalGraphStep: Sendable {
    /// Parameters for an inline `MPSMatrixMultiplication` prefill projection (`C = A × B^T`) encoded directly into
    /// the graph's command buffer against a shared transient FP16 weight scratch buffer.
    struct MPSMatMulSpec: Sendable, Equatable {
        let rows: Int
        let columns: Int
        let inner: Int
        let inputIsHalf: Bool
        let outputIsHalf: Bool
        let inputBuffer: Int
        let weightBuffer: Int
        let outputBuffer: Int
    }

    enum Kernel: Sendable, Equatable {
        case fixed(MetalKernel)
        case cacheAppend
        /// `attention_split2_f16` or `attention_split2_f32`; head dimension must stay part of `Equatable` since it selects a distinct pipeline (the register-allocated accumulator's trip count is compile-time).
        case attentionSplit(headDimension: Int)
        /// Flash-Decoding split-K stage 1 (`flash_decode_f16` / `flash_decode_f32`) for few-head long-context decode.
        case attentionFlashDecode(headDimension: Int)
        /// Single-dispatch fused RoPE + KV-append + split-K decode attention (`attention_fused_decode_{f16,f32}`).
        case attentionFusedDecode(headDimension: Int)
        /// Stage-1 fused split-K RoPE + KV-append + Flash-Decoding (`attention_fused_decode_split_{f16,f32}`).
        case attentionFusedDecodeSplit(headDimension: Int)
        case attentionFlash(headDimension: Int)
        /// Tiled 8-query-per-TG TurboQuant FlashAttention (`attention_flash_tq4` / `attention_flash_tq2`).
        case attentionFlashTQ(headDimension: Int)
        /// Tiled 8-query-per-TG KIVI FlashAttention (`attention_flash_kivi4` / `attention_flash_kivi2`).
        case attentionFlashKIVI(headDimension: Int)
        /// Inline `MPSMatrixMultiplication` prefill projection (`A × B^T`).
        case mpsMatMul(MPSMatMulSpec)
    }

    enum Source: Sendable, Hashable {
        case buffer(Int)
        case cacheKeys
        case cacheValues
        /// Every linear-attention block's convolution history, and every block's delta-rule matrices: two device buffers the cache owns, which a block addresses by an element offset in its payload, not by a binding of its own.
        case recurrentConvolution
        case recurrentDelta
        /// The cache's checkpoint planes, which a speculative verify pass writes the state after its first token into.
        case checkpointConvolution
        case checkpointDelta
    }

    struct Binding: Sendable, Hashable {
        let source: Source
        /// The encoder index the kernel declares it at; carried explicitly because the constant payload sits between buffers on every kernel here, so an implied ordering would risk swapping weights and activations the first time one changes.
        let index: Int
        /// Byte offset within the bound device buffer (`0` for single-sequence steps; row byte offset for batched
        /// multi-sequence per-sequence steps).
        let offset: Int

        init(_ source: Source, at index: Int = 0, offset: Int = 0) {
            self.source = source
            self.index = index
            self.offset = offset
        }

        func at(_ index: Int, offset: Int = 0) -> Binding { Binding(source, at: index, offset: offset) }
    }

    /// A weight tensor wrapped in place, and where inside its page-aligned buffer it starts. Never reaches `setBuffer(offset:)`: `bytesNoCopy` rounds down to a page, so a tensor's in-page offset is an arbitrary byte count that violates the encoder's alignment requirement, and is passed to the kernel as a parameter instead.
    struct WrappedWeight: Sendable, Hashable {
        let buffer: Int
        let offset: Int
    }

    enum Payload: Sendable {
        case gemv(GEMVParams)
        case skinnyGEMV(SkinnyGEMVParams)
        /// The only form setting two constants: shape at `payloadIndex`, weight byte offset at the index after it.
        case gemm(GEMMParams, weightOffset: UInt32)
        case norm(NormParams)
        case rope(RopeParams)
        case elementwise(ElementwiseParams)
        /// `slot`, and nothing else, is filled in per token.
        case append(CacheParams)
        /// `length` and `start` are filled in per token.
        case attention(AttentionParams)
        /// Single-dispatch fused decode attention: `length`, `start`, `appendSlot`, `capacity`, `cacheHeadStride` patched per token.
        case fusedDecodeAttention(FusedDecodeAttentionParams)

        case argmax(ArgmaxParams)
        case gather(GatherParams)

        case convolution(ConvolutionParams)
        case l2Norm(L2NormParams)
        case delta(DeltaParams)
        case split(SplitParams)
        case partialRope(PartialRopeParams)
        case moeRouter(MoERouterParams)
        case moeGatherMM(GatherMMParams)
        case moeCombine(MoECombineParams)
        case dequantise(DequantiseParams)
        case none
    }

    let kernel: Kernel
    let bindings: [Binding]
    let payload: Payload

    /// Which of `bindings` this step writes; read by `MetalGraphProgram/groups` to decide which launches may run concurrently — getting it wrong does not fail loudly, it produces a race with fluent-looking output. Everything in `bindings` not listed here is a read.
    let writes: [Source]

    let payloadIndex: Int

    /// Threadgroups, in the kernel's own geometry. Two-dimensional only for attention, which puts a threadgroup on each (token, query head).
    let threadgroups: MTLSize

    /// Three forms, not a byte count: the flash kernel's cache-typed scratch can't be sized until a cache is handed to it per call — its matrix-multiply units need both operands at one type.
    enum Scratch: Sendable, Equatable {
        case none
        case fixed(Int)
        case flash(headDimension: Int)
    }

    let scratch: Scratch

    let layer: Int?

    /// Which cache in a multi-sequence batched submission (`0` for single-sequence regions).
    let sequenceIndex: Int

    /// Disjoint row slice within shared activation buffers (`nil` = whole buffer; non-nil = only slice `s`).
    let slice: Int?

    init(
        kernel: Kernel, bindings: [Binding], payload: Payload, payloadIndex: Int,
        threadgroups: MTLSize, writes: [Source], scratch: Scratch = .none,
        layer: Int? = nil, sequenceIndex: Int = 0, slice: Int? = nil
    ) {
        self.kernel = kernel
        self.bindings = bindings
        self.payload = payload
        self.payloadIndex = payloadIndex
        self.threadgroups = threadgroups
        self.writes = writes
        self.scratch = scratch
        self.layer = layer
        self.sequenceIndex = sequenceIndex
        self.slice = slice
    }

    /// Whether `self` and `other` access a conflicting buffer or cache plane (one writes what the other reads or writes).
    func conflicts(with other: MetalGraphStep) -> Bool {
        func match(_ a: [Source], _ b: [Source]) -> Bool {
            for s in a where b.contains(s) {
                switch s {
                    case .buffer:
                        if slice == nil || other.slice == nil || slice == other.slice { return true }
                    default:
                        if sequenceIndex == other.sequenceIndex { return true }
                }
            }
            return false
        }
        return match(writes, other.reads) || match(writes, other.writes) || match(reads, other.writes)
    }

    var reads: [Source] {
        bindings.map(\.source).filter { source in !writes.contains(source) }
    }

    /// For attributing device time; read off the payload rather than the kernel, since payload is what lowering chose (kernel is what packing chose) — grouping by kernel would need a table kept in step with `MetalKernel`'s ~20 quantised entry points.
    enum Category: String, Sendable, Hashable, CaseIterable {
        case gemv
        case gemm
        case normalisation
        case rotation
        case elementwise
        case cacheAppend
        case attention
        /// A linear-attention block's convolution, normalisation and delta rule: the work attention does for a block that keeps a matrix instead of a cache.
        case recurrence
        /// Choosing a token and gathering its embedding — the two launches joining one chained decode step to the next; no region's own steps carry this, so a region-only attribution reports it nowhere.
        case sampling
    }

    var category: Category {
        switch payload {
            case .gemv, .skinnyGEMV, .moeGatherMM: .gemv
            case .gemm, .dequantise, .none: .gemm
            case .norm: .normalisation
            case .rope, .partialRope: .rotation
            case .elementwise, .split, .moeRouter, .moeCombine: .elementwise
            case .convolution, .l2Norm, .delta: .recurrence
            case .append: .cacheAppend
            case .attention, .fusedDecodeAttention: .attention
            case .argmax, .gather: .sampling
        }
    }

    /// Argument-table indices this step's constants occupy — `setBytes` evicts whatever buffer was bound at the index it's given, so this must be spelled out per step. Only `Payload/gemm(_:weightOffset:)` takes two.
    var constantIndices: [Int] {
        switch payload {
            case .gemm: return [payloadIndex, payloadIndex + 1]
            case .none: return []
            default: return [payloadIndex]
        }
    }
}

/// SAFETY: `MTLBuffer` allocations are immutable after compilation and written by one command buffer at a time under the region's submission lock.
struct MetalBufferBox: @unchecked Sendable {
    let buffer: any MTLBuffer

    /// Retained only to keep a wrapped tensor's pages mapped; never read.
    let backing: TensorView?

    init(_ buffer: any MTLBuffer, backing: TensorView? = nil) {
        self.buffer = buffer
        self.backing = backing
    }
}

/// Checked once by `CompiledGraph/accepts(_:)`; a cache of the wrong shape would not fail loudly — it would read another block's keys and produce fluent, wrong output.
struct MetalCacheRequirement: Sendable, Hashable {
    let layerCount: Int
    let keyValueHeadCount: Int
    let headDimension: Int
    let allowsMixedHeadDimension: Bool

    /// What a hybrid model's linear-attention blocks need beside the keys and values: how many blocks, and their shape. `nil` for a region with no recurrence.
    var recurrent: MetalRecurrentRequirement?

    init(
        layerCount: Int, keyValueHeadCount: Int, headDimension: Int,
        allowsMixedHeadDimension: Bool = false,
        recurrent: MetalRecurrentRequirement? = nil
    ) {
        self.layerCount = layerCount
        self.keyValueHeadCount = keyValueHeadCount
        self.headDimension = headDimension
        self.allowsMixedHeadDimension = allowsMixedHeadDimension
        self.recurrent = recurrent
    }
}

struct MetalRecurrentRequirement: Sendable, Hashable {
    /// One past the highest block slot any node of the region addresses.
    let layerCount: Int
    let geometry: LinearAttentionGeometry
    /// Positions the region folds into the state per submission, which is what the host store's counter advances by.
    let tokenCount: Int
}

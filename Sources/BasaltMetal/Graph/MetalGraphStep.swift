import BasaltCore
import Metal

/// One kernel launch, resolved as far as it can be before the token it runs in.
///
/// **Everything that can be decided at compile time is.** A step holds its
/// pipeline, its buffer bindings and its constant payload already built, so
/// encoding it costs a `setComputePipelineState`, a handful of `setBuffer`s, one
/// `setBytes` and a `dispatchThreadgroups` — and nothing else. That matters
/// because a decode step encodes about 480 of these into one command buffer, so
/// per-step host work is multiplied by 480 and lands against a budget of half a
/// millisecond.
struct MetalGraphStep: Sendable {
    /// Which kernel, or which family when the choice depends on the cache.
    enum Kernel: Sendable, Equatable {
        case fixed(MetalKernel)
        /// `kv_append_f16` or `kv_append_f32`, by the cache's element type.
        case cacheAppend
        /// `attention_split_f16` or `attention_split_f32`, likewise.
        case attention
        /// `attention_split2_f16` or `attention_split2_f32`, specialised on the
        /// head dimension besides — the register-accumulator form of the case
        /// above, which stays as the fallback for a head this one declines.
        ///
        /// The head is carried for the reason ``attentionFlash(headDimension:)``
        /// carries it: it selects a *pipeline* and not only a constant, so two
        /// widths are two pipelines and must not compare equal.
        case attentionSplit(headDimension: Int)
        /// `attention_flash_f16` or `attention_flash_f32`, likewise, and
        /// specialised on the head dimension besides. The form a chunk of
        /// positions takes; see `Flash.metal`.
        ///
        /// The head is carried because it selects a *pipeline* here and not only
        /// a constant: the kernel's accumulator lives in registers, which needs
        /// its fragment count fixed at compile time. Two attention nodes of
        /// different head widths in one region would therefore be two pipelines,
        /// which is why this case is not equal to another of a different width.
        case attentionFlash(headDimension: Int)

        /// Whether this is the split reduction, in either of its spellings.
        ///
        /// Spelled once because the distinction that matters to a caller is
        /// almost never *which* split kernel but split-rather-than-flash — both
        /// carry an `.attention` payload, so the payload cannot separate them.
        /// A call site that tested `== .attention` for this silently stopped
        /// matching when the specialised kernel landed.
        var isSplitReduction: Bool {
            switch self {
            case .attention, .attentionSplit: true
            default: false
            }
        }
    }

    /// Where one bound buffer comes from.
    ///
    /// The cache is named rather than indexed because it arrives per call: one
    /// compiled region serves every sequence, and a sequence is what a cache is.
    enum Source: Sendable, Hashable {
        case buffer(Int)
        case cacheKeys
        case cacheValues
    }

    struct Binding: Sendable, Hashable {
        let source: Source
        /// The encoder index the kernel declares it at. Carried rather than
        /// implied by position, because the constant payload sits between the
        /// buffers on every kernel here and an implied ordering would put the
        /// weights where the activations go the first time one changes.
        let index: Int

        init(_ source: Source, at index: Int = 0) {
            self.source = source
            self.index = index
        }

        /// The same binding at another encoder index.
        ///
        /// - Complexity: O(1).
        func at(_ index: Int) -> Binding { Binding(source, at: index) }
    }

    /// A weight tensor wrapped in place, and where inside its page-aligned
    /// buffer it starts.
    ///
    /// The offset never reaches `setBuffer(offset:)`. `bytesNoCopy` rounds down
    /// to a page and a tensor starts wherever the file put it, so the remainder
    /// is an arbitrary byte count and the encoder's offset has an alignment
    /// requirement; it is handed to the kernel as a parameter instead, which is
    /// what every GEMV in this module already takes it as.
    struct WrappedWeight: Sendable, Hashable {
        let buffer: Int
        let offset: Int
    }

    /// The `setBytes` payload, and the two forms that need ring state the host
    /// only knows once the token starts.
    enum Payload: Sendable {
        case gemv(GEMVParams)
        /// The only form that sets two constants: the tiled GEMM takes its
        /// shape at ``payloadIndex`` and the weight tensor's byte offset inside
        /// its page-aligned buffer at the index after it.
        case gemm(GEMMParams, weightOffset: UInt32)
        case norm(NormParams)
        case rope(RopeParams)
        case elementwise(ElementwiseParams)
        /// `slot`, and nothing else, is filled in per token.
        case append(CacheParams)
        /// `length` and `start` are filled in per token.
        case attention(AttentionParams)

        // The two payloads no lowering emits. They belong to ``MetalDecodeChain``,
        // which joins one decode step to the next on the device, and they are
        // cases here rather than a table of their own because a constant *is* a
        // binding: it occupies the same argument-table index a buffer would, so
        // it has to take part in the same reduction as everything else.
        case argmax(ArgmaxParams)
        case gather(GatherParams)
    }

    let kernel: Kernel
    let bindings: [Binding]
    let payload: Payload

    /// Which of ``bindings`` this step writes to.
    ///
    /// **Required, not derived, and that is the point.** It is what
    /// ``MetalGraphProgram/groups`` reads to decide which launches may run at
    /// once, and getting it wrong does not fail — it produces a race whose
    /// output is fluent. There is no convention that could be trusted instead:
    /// the destination is binding 2 on a projection, binding 3 on a rotation,
    /// and two of them on a cache append. So every site states it, and a new
    /// kernel added without stating it does not compile.
    ///
    /// Everything in ``bindings`` and not here is a read.
    let writes: [Source]

    /// The encoder index the payload is set at.
    let payloadIndex: Int

    /// Threadgroups, in the kernel's own geometry. Two-dimensional only for
    /// attention, which puts a threadgroup on each (token, query head).
    let threadgroups: MTLSize

    /// Dynamic threadgroup memory this step's kernel is handed.
    ///
    /// Three forms and not a byte count, because one of them cannot be a byte
    /// count at compile time: `Flash.metal` stores its staged query and its
    /// softmax weights in the *cache's* element type — the matrix units take
    /// both operands of a multiply at one type — and a region is compiled once
    /// and handed a cache per call.
    enum Scratch: Sendable, Equatable {
        /// The kernel declares its own.
        case none
        case fixed(Int)
        /// ``FlashAttentionLayout`` at this head dimension, resolved against the
        /// cache the call supplies.
        case flash(headDimension: Int)
    }

    let scratch: Scratch

    /// Which block's cache this step touches, for the two forms that touch one.
    let layer: Int?

    init(
        kernel: Kernel, bindings: [Binding], payload: Payload, payloadIndex: Int,
        threadgroups: MTLSize, writes: [Source], scratch: Scratch = .none,
        layer: Int? = nil
    ) {
        self.kernel = kernel
        self.bindings = bindings
        self.payload = payload
        self.payloadIndex = payloadIndex
        self.threadgroups = threadgroups
        self.writes = writes
        self.scratch = scratch
        self.layer = layer
    }

    /// The sources this step reads.
    ///
    /// - Complexity: O(*bindings*), which is at most six.
    var reads: [Source] {
        bindings.map(\.source).filter { source in !writes.contains(source) }
    }

    /// What kind of work this step is, for attributing a region's device time.
    ///
    /// **Read off the payload rather than the kernel**, because the payload is
    /// what the lowering chose and the kernel is what the packing chose: a
    /// projection is a ``Payload/gemv(_:)`` whether its weights are fp32 or
    /// `Q4_K`, and grouping the twenty-odd quantised entry points back together
    /// by name would be a table to keep in step with `MetalKernel`.
    enum Category: String, Sendable, Hashable, CaseIterable {
        /// A projection at one position — one float of output per row.
        case gemv
        /// A projection over a chunk of positions.
        case gemm
        case normalisation
        case rotation
        case elementwise
        /// Writing this step's keys and values into the cache's planes.
        case cacheAppend
        /// The reduction itself, in whichever of its three forms.
        case attention
        /// Choosing a token, and gathering the row it names — the two launches
        /// that join one chained decode step to the next. No region's own steps
        /// carry this, so an attribution over a region reports it nowhere.
        case sampling
    }

    /// - Complexity: O(1).
    var category: Category {
        switch payload {
        case .gemv: .gemv
        case .gemm: .gemm
        case .norm: .normalisation
        case .rope: .rotation
        case .elementwise: .elementwise
        case .append: .cacheAppend
        case .attention: .attention
        case .argmax, .gather: .sampling
        }
    }

    /// The argument-table indices this step's constants occupy.
    ///
    /// **Spelled out because `setBytes` is a binding.** It does not write to a
    /// table of its own; it puts a scratch allocation in the buffer table at the
    /// index it is given, evicting whatever was bound there. Only
    /// ``Payload/gemm(_:weightOffset:)`` takes two.
    ///
    /// - Complexity: O(1).
    var constantIndices: [Int] {
        if case .gemm = payload { return [payloadIndex, payloadIndex + 1] }
        return [payloadIndex]
    }
}

/// A device buffer held for the life of a compiled region.
///
/// `@unchecked Sendable` for the audited reason ``WeightBufferCache/Wrapped``
/// gives: `MTLBuffer` is one of the few Metal types the macOS 27 SDK does not
/// annotate, the allocations here never change after compilation, and their
/// contents are written by one command buffer at a time — the region holds a
/// lock across its whole submission.
struct MetalBufferBox: @unchecked Sendable {
    let buffer: any MTLBuffer

    /// Retained solely to keep a wrapped tensor's pages mapped, exactly as
    /// ``WeightBufferCache`` does. Never read.
    let backing: TensorView?

    init(_ buffer: any MTLBuffer, backing: TensorView? = nil) {
        self.buffer = buffer
        self.backing = backing
    }
}

/// The geometry a compiled region requires of the cache it is handed.
///
/// Checked once, by ``CompiledGraph/accepts(_:)``, rather than per token. A
/// cache of the wrong shape would not fail loudly — it would read another
/// block's keys and produce fluent output, which is the failure that takes a day
/// to find.
struct MetalCacheRequirement: Sendable, Hashable {
    let layerCount: Int
    let keyValueHeadCount: Int
    let headDimension: Int
}

import BasaltCore
import Metal

/// Everything one step says to the encoder, resolved as far as a compiled region
/// can resolve it.
///
/// **A compute encoder is a state machine, and a region says the same thing to
/// it about six hundred times a token.** A pipeline stays selected until another
/// is; a buffer stays bound at its index until another is bound there; a
/// threadgroup memory length stays set. So most of what a step sets, the step
/// before it already set: thirty blocks run the same fifteen kernels in the same
/// order, an attention node binds the same two cache planes to its append and
/// its reduction, and a recycled activation buffer arrives back at the same
/// index it left.
///
/// The redundancy is decided **when the region is compiled**, not per token,
/// because the step list and every binding in it are fixed by then.
///
/// **And so is everything else the encoder needs.** This type began as three
/// booleans consulted alongside ``MetalGraphStep``, which meant encoding a step
/// read two arrays and copied a struct holding two more — four retain/release
/// pairs per step, times five hundred and forty steps, for values that never
/// change after compilation. It now carries the whole instruction: the pipeline
/// object itself rather than a key to look it up by, the threadgroup geometry
/// already built, the scratch length already computed, and each binding's
/// `MTLBuffer` already resolved. Encoding a step reads one array element and
/// makes only the calls that step genuinely changes.
///
/// **The two things that cannot be resolved at compile time are both constant
/// within a submission**, which is why they are still resolved once rather than
/// per step: a cache arrives per call, so ``MetalGraphStep/Source/cacheKeys``
/// names a buffer instead of holding one, and the pipeline and scratch length of
/// a cache-touching kernel depend on the cache's element type — so both variants
/// are held and one branch picks between them.
///
/// ### Concurrency
/// `@unchecked Sendable` for the reason ``MetalBufferBox`` gives: `MTLBuffer`
/// and `MTLComputePipelineState` are not annotated by the macOS 27 SDK, and
/// these references are written once at compilation and only ever read
/// afterwards.
struct MetalStepEncoding: @unchecked Sendable {
    /// A buffer binding with its device buffer already found.
    struct Binding {
        /// The buffer, or `nil` when it is one of the cache's two planes.
        let buffer: (any MTLBuffer)?
        /// Which plane, when ``buffer`` is `nil`.
        let plane: Plane
        /// The encoder index the kernel declares it at.
        let index: Int

        enum Plane { case none, keys, values }
    }

    /// What stands at one argument-table index while the reduction walks the
    /// steps.
    ///
    /// A buffer named by the graph, or the constant table at a byte offset. One
    /// type rather than two pieces of state because the two genuinely occupy the
    /// same table and evict each other, and a reduction that modelled them apart
    /// would let a constant survive a buffer bound over it.
    enum Occupant: Hashable {
        case source(MetalGraphStep.Source)
        case constant(Int)
    }

    /// A kernel resolved to the pipeline objects it can become.
    ///
    /// Two, not one, because four of this module's kernels come in an fp16 and
    /// an fp32 form chosen by the cache — and a cache is a per-call argument.
    /// Holding both costs two references per step and removes a dictionary
    /// lookup, hashing a `String`, from three hundred and thirty-two steps a
    /// token.
    struct Pipeline {
        let float32: any MTLComputePipelineState
        let float16: any MTLComputePipelineState

        /// - Complexity: O(1).
        func of(_ element: TensorDataType) -> any MTLComputePipelineState {
            element == .float32 ? float32 : float16
        }
    }

    /// The bindings that differ from what is already bound at their index.
    let bindings: [Binding]

    /// The pipeline to select, or `nil` when the step before selected the same.
    let pipeline: Pipeline?

    /// Dynamic threadgroup memory to set, by cache element type, or `nil` when
    /// the step before it set the same length — or when the kernel declares its
    /// own and never reads this.
    let scratch: (float32: Int, float16: Int)?

    /// Where this step's constant is in the table, and how the encoder gets it
    /// there. One entry, or two for the tiled GEMM.
    let constants: [Constant]

    /// One constant, as a place in ``MetalGraphProgram/constants`` rather than
    /// as bytes to copy.
    ///
    /// **The cheapest form of this is a `setBufferOffset` and that is the point.**
    /// Every step used to hand the driver forty bytes with `setBytes`, which
    /// takes a scratch allocation and copies; four hundred and fifty times a
    /// token. The whole table is written when the region is compiled, so a step
    /// that finds it already bound at its index moves one word.
    struct Constant {
        /// Byte offset into the table.
        let offset: Int
        /// The argument-table index the kernel declares it at.
        let index: Int
        /// Whether the table has to be *bound* at ``index``, or is already there
        /// and only the offset moves.
        let rebind: Bool
    }

    let threadgroups: MTLSize
    let threadsPerThreadgroup: MTLSize

    /// Reduces every step against the state the ones before it leave behind, and
    /// resolves what is left against `context` and `buffers`.
    ///
    /// Order matters and is the encoder's: ``MetalGraphProgram/groups`` are
    /// contiguous ranges taken in order, so the encoding order is exactly the
    /// step order. A `memoryBarrier` between two groups orders memory and
    /// changes no binding, which is what makes state carry across one.
    ///
    /// **A constant is a binding**, and it always was: `setBytes` did not write
    /// somewhere else, it put a scratch allocation in the *same* argument table
    /// at the index it was given, so a payload evicted whatever buffer was bound
    /// there. The indices genuinely collide across kernels: a GEMV's constant
    /// goes to index 3 and the attention reduction's partials buffer is bound at
    /// index 3, and both run thirty times a token. Leaving that out of the
    /// reduction is a race whose output is fluent — thirty blocks deep, the
    /// second attention node of a region reads whatever the projection before it
    /// left at index 3.
    ///
    /// It is now a binding in the plainer sense too, so the reduction is one
    /// rule rather than two: ``Occupant`` says what stands at an index, and a
    /// step emits a call only when what it wants is not already there. The
    /// collision is caught by the same comparison as everything else, and the
    /// *offset* is part of what is compared — two steps sharing the table at one
    /// index and reading different slots of it are as different as two buffers.
    ///
    /// - Parameter eliding: whether a step may leave out what the step before it
    ///   already set. True for the region's own plan, which encodes every step in
    ///   order. **False for anything that encodes a subset**: the reduction below
    ///   is sound only because the step before really did run, so a plan used to
    ///   encode some of the steps and not others has to state all of every one.
    ///   Leaving this on for a subset does not fail loudly — it binds a
    ///   projection's weights where an attention kernel expects its partials, and
    ///   the GPU reads whatever is there. See
    ///   ``MetalCompiledGraph/probeDeviceSeconds(omitting:cache:iterations:regrouping:)``.
    /// - Complexity: O(*steps* · *bindings*), once per compilation.
    static func plan(
        _ steps: [MetalGraphStep], context: MetalContext, buffers: [MetalBufferBox],
        constants: [Int], eliding: Bool = true
    ) -> [MetalStepEncoding] {
        var bound: [Int: Occupant] = [:]
        var selected: MetalGraphStep.Kernel?
        var scratch: MetalGraphStep.Scratch = .none
        var planned: [MetalStepEncoding] = []
        planned.reserveCapacity(steps.count)
        for (index, step) in steps.enumerated() {
            if !eliding {
                bound = [:]
                selected = nil
                scratch = .none
            }
            var changed: [Binding] = []
            changed.reserveCapacity(step.bindings.count)
            for binding in step.bindings where bound[binding.index] != .source(binding.source) {
                bound[binding.index] = .source(binding.source)
                changed.append(resolve(binding, buffers: buffers))
            }
            var slots: [Constant] = []
            let base = index < constants.count ? constants[index] : 0
            for (which, at) in step.constantIndices.enumerated() {
                let offset = base + which * MetalConstantTable.stride
                let standing = bound[at]
                guard standing != .constant(offset) else { continue }
                if case .constant = standing {
                    slots.append(Constant(offset: offset, index: at, rebind: false))
                } else {
                    slots.append(Constant(offset: offset, index: at, rebind: true))
                }
                bound[at] = .constant(offset)
            }
            // A step whose scratch is `.none` declares its own threadgroup
            // memory and never reads the dynamic length, so a stale one behind
            // it is harmless and is left alone.
            let wantsScratch = step.scratch != .none && step.scratch != scratch
            if wantsScratch { scratch = step.scratch }
            let kernels = variants(of: step.kernel)
            planned.append(
                MetalStepEncoding(
                    bindings: changed,
                    pipeline: selected == step.kernel
                        ? nil
                        : pipelines(of: step.kernel, context: context),
                    scratch: wantsScratch ? lengths(of: step.scratch) : nil,
                    constants: slots,
                    threadgroups: step.threadgroups,
                    threadsPerThreadgroup: MTLSize(
                        width: kernels.float32.threadsPerThreadgroup, height: 1, depth: 1)))
            selected = step.kernel
        }
        return planned
    }

    /// - Complexity: O(1).
    private static func resolve(
        _ binding: MetalGraphStep.Binding, buffers: [MetalBufferBox]
    ) -> Binding {
        switch binding.source {
        case .buffer(let index):
            return Binding(buffer: buffers[index].buffer, plane: .none, index: binding.index)
        case .cacheKeys:
            return Binding(buffer: nil, plane: .keys, index: binding.index)
        case .cacheValues:
            return Binding(buffer: nil, plane: .values, index: binding.index)
        }
    }

    /// The two pipeline objects a step's kernel resolves to.
    ///
    /// Everything but the flash kernel comes from the table ``MetalContext``
    /// filled at probe time. That one is specialised on the head dimension, and
    /// a specialisation that was refused falls back to the unspecialised
    /// pipeline — which is correct and takes the threadgroup accumulator, and
    /// which ``MetalGraphBuilder/emitFlash(_:queries:heads:headDimension:tokens:keyValueHeads:layer:scale:)``
    /// has already declined to emit, so reaching it means the region was built
    /// against a different context than it is encoded on.
    ///
    /// - Complexity: O(1) once the cache is warm.
    private static func pipelines(
        of kernel: MetalGraphStep.Kernel, context: MetalContext
    ) -> Pipeline {
        if case .attentionFlash(let headDimension) = kernel,
            let specialised = context.flashPipelines.pair(headDimension: headDimension)
        {
            return specialised
        }
        if case .attentionSplit(let headDimension) = kernel,
            let specialised = context.flashPipelines.splitPair(headDimension: headDimension)
        {
            return specialised
        }
        let kernels = variants(of: kernel)
        return Pipeline(
            float32: context.pipeline(kernels.float32),
            float16: context.pipeline(kernels.float16))
    }

    /// The fp32 and fp16 kernels a step's family resolves to.
    ///
    /// A fixed kernel is both, which keeps the branch at encode time uniform
    /// rather than making it a three-way test.
    ///
    /// Not private because the replay test needs to say what pipeline a step
    /// *wanted*, and a step that skips its selection no longer carries one.
    ///
    /// - Complexity: O(1).
    static func variants(
        of kernel: MetalGraphStep.Kernel
    ) -> (float32: MetalKernel, float16: MetalKernel) {
        switch kernel {
        case .fixed(let named): (named, named)
        case .cacheAppend: (.appendCacheFloat32, .appendCacheFloat16)
        case .attention: (.attentionFloat32, .attentionFloat16)
        // Deliberately the *unspecialised* names, which is what makes the
        // fallback below safe: `attention_split2_*` at the head dimension that
        // means "unspecialised" is a kernel whose every loop bound is zero, so
        // resolving a declined specialisation through the eager table would
        // dispatch a no-op rather than fail. Naming the old pair here means a
        // decline lands on the kernel this one replaces, which is correct at
        // every shape.
        case .attentionSplit: (.attentionFloat32, .attentionFloat16)
        case .attentionFlash: (.attentionFlashFloat32, .attentionFlashFloat16)
        }
    }

    /// The threadgroup memory a step needs, by cache element type.
    ///
    /// Only the flash kernel's differs between the two: it stores its staged
    /// query and its softmax weights in the *cache's* element type, because the
    /// matrix units take both operands of a multiply at one type.
    ///
    /// - Complexity: O(1).
    private static func lengths(
        of scratch: MetalGraphStep.Scratch
    ) -> (float32: Int, float16: Int)? {
        guard scratch != .none else { return nil }
        return (
            scratchLength(of: scratch, elementBytes: TensorDataType.float32.byteWidth),
            scratchLength(of: scratch, elementBytes: TensorDataType.float16.byteWidth)
        )
    }

    /// Threadgroup memory `scratch` needs for a cache of this element width.
    ///
    /// Not private because the replay test asserts the reduced encoding sets the
    /// same length the unreduced one would, and a step that skips its
    /// `setThreadgroupMemoryLength` no longer carries the number.
    ///
    /// - Complexity: O(1).
    static func scratchLength(of scratch: MetalGraphStep.Scratch, elementBytes: Int) -> Int {
        switch scratch {
        case .none: 0
        case .fixed(let bytes): bytes
        case .flash(let headDimension):
            FlashAttentionLayout(headDimension: headDimension, elementBytes: elementBytes)
                .byteCount
        }
    }
}

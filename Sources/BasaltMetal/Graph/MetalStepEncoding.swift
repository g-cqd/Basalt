import BasaltCore

/// What one step has to say to the encoder, given what the step before it left
/// said.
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
/// because the step list and every binding in it are fixed by then. Encoding a
/// step therefore costs the calls it genuinely changes and no test at all —
/// which is the same reason ``MetalGraphStep`` resolves its pipeline and its
/// constants at compile time.
///
/// **The two bindings that arrive per call are still comparable at compile
/// time**: a cache is supplied per execution, but it is one cache for the whole
/// submission, so two steps naming ``MetalGraphStep/Source/cacheKeys`` at the
/// same index bind the same buffer whichever cache arrives. The same holds for
/// the pipeline: ``MetalGraphStep/Kernel/attention`` resolves by the cache's
/// element type, and within one submission that is a constant.
struct MetalStepEncoding: Sendable {
    /// The bindings that differ from what is already bound at their index.
    let bindings: [MetalGraphStep.Binding]

    /// Whether the pipeline differs from the one already selected.
    let selectsPipeline: Bool

    /// Whether the threadgroup memory length differs from the one already set.
    let setsScratch: Bool

    /// Reduces every step against the state the ones before it leave behind.
    ///
    /// Order matters and is the encoder's: ``MetalGraphProgram/groups`` are
    /// contiguous ranges taken in order, so the encoding order is exactly the
    /// step order. A `memoryBarrier` between two groups orders memory and
    /// changes no binding, which is what makes state carry across one.
    ///
    /// **A constant is a binding.** `setBytes` does not write somewhere else —
    /// it puts a scratch allocation in the *same* argument table at the index it
    /// is given, so a payload evicts whatever buffer was bound there. The
    /// indices genuinely collide across kernels: a GEMV's constant goes to index
    /// 3 and the attention reduction's partials buffer is bound at index 3, and
    /// both run thirty times a token. Modelling the constant as a binding that
    /// arrives every step is what makes this reduction safe, and leaving it out
    /// is a race whose output is fluent — thirty blocks deep, the second
    /// attention node of a region reads whatever the projection before it left
    /// at index 3.
    ///
    /// - Complexity: O(*steps* · *bindings*), once per compilation.
    static func plan(_ steps: [MetalGraphStep]) -> [MetalStepEncoding] {
        var bound: [Int: MetalGraphStep.Source] = [:]
        var selected: MetalGraphStep.Kernel?
        var scratch: MetalGraphStep.Scratch = .none
        var planned: [MetalStepEncoding] = []
        planned.reserveCapacity(steps.count)
        for step in steps {
            var changed: [MetalGraphStep.Binding] = []
            changed.reserveCapacity(step.bindings.count)
            for binding in step.bindings where bound[binding.index] != binding.source {
                bound[binding.index] = binding.source
                changed.append(binding)
            }
            for index in step.constantIndices { bound[index] = nil }
            // A step whose scratch is `.none` declares its own threadgroup
            // memory and never reads the dynamic length, so a stale one behind
            // it is harmless and is left alone.
            let wantsScratch = step.scratch != .none && step.scratch != scratch
            if wantsScratch { scratch = step.scratch }
            planned.append(
                MetalStepEncoding(
                    bindings: changed, selectsPipeline: selected != step.kernel,
                    setsScratch: wantsScratch))
            selected = step.kernel
        }
        return planned
    }
}

/// A backend that compiles a region of the model once and runs it per token.
///
/// The second of the two levels a backend can participate at. Every backend
/// implements ``ComputeBackend``; only some also implement this, and the
/// difference is not a matter of degree — it decides whether a unit is usable
/// at all.
///
/// The measurement: the accelerator on this machine reaches 9534 GFLOP/s in
/// fp16 with weights compiled in as resident constants, but has a **dispatch
/// floor of 89-116 µs regardless of shape**. Per-operation dispatch therefore
/// caps a 32-layer model at about 270 tokens per second whatever the arithmetic
/// rate, because 32 × 0.115 ms of floor is 3.7 ms per token before any work.
/// Compiling a whole block — ideally the whole model — pays that floor once.
///
/// A backend that conforms should prefer to be given the largest region it can
/// take: the planner asks for the whole graph first and narrows only where
/// ``supportedOperations`` refuses.
public protocol GraphBackend: ComputeBackend {
    /// Operations this backend can lower.
    ///
    /// A set rather than a predicate so the planner can partition a graph
    /// without a compile attempt per candidate region — a compile here means
    /// invoking a model compiler and costs hundreds of milliseconds.
    var supportedOperations: Set<GraphOperation> { get }

    /// The largest weight blob this backend will compile into one region.
    ///
    /// Weights become resident constants, so a region is bounded by what the
    /// unit can hold, not by what the machine can allocate.
    var maximumCompiledConstantBytes: Int { get }

    /// Compiles a region.
    ///
    /// `async` because compiling is genuinely slow — a model compiler runs, and
    /// on the accelerator path it writes and reads files. Callers do this once,
    /// in ``ComputeBackend/prewarm(_:)`` or at load, never inside a token.
    ///
    /// - Throws: ``EngineError/unsupportedOperation(backend:operation:)`` for a
    ///   region this backend cannot lower, which the planner treats as a
    ///   request to split rather than as a failure.
    func compile(_ graph: ComputeGraph) async throws(EngineError) -> any CompiledGraph
}

extension CompiledGraph {
    /// Zero — reported rather than absent, so a caller need not ask whether a
    /// backend can answer before asking what the answer is.
    ///
    /// - Complexity: O(1).
    public var averageDeviceSeconds: Double { 0 }

    /// Zero, for the same reason ``averageDeviceSeconds`` is.
    ///
    /// - Complexity: O(1).
    public var averageSubmissionSeconds: Double { 0 }

    /// Zero, for the same reason ``averageDeviceSeconds`` is.
    ///
    /// - Complexity: O(1).
    public var averageEncodeSeconds: Double { 0 }

    /// Zero, matching the means it would otherwise qualify.
    ///
    /// - Complexity: O(1).
    public var submissionCount: Int { 0 }
}

extension GraphBackend {
    /// Whether every node of `graph` is lowerable and its constants fit.
    ///
    /// - Complexity: O(*nodes*).
    public func canCompile(_ graph: ComputeGraph) -> Bool {
        guard graph.constantByteCount <= maximumCompiledConstantBytes else { return false }
        return graph.nodes.allSatisfy { supportedOperations.contains($0.operation) }
    }

    /// The longest run of nodes from `start` this backend could take as one
    /// region.
    ///
    /// Runs rather than arbitrary subsets, because a region has to be
    /// contiguous in dependency order for its interior values to stay interior
    /// — a value produced inside a region and consumed outside it has to become
    /// an output, and every extra output is another fp16 boundary tensor to
    /// copy.
    ///
    /// - Complexity: O(*nodes*).
    public func longestRegion(in graph: ComputeGraph, from start: Int) -> Range<Int> {
        var end = start
        while end < graph.nodes.count,
            supportedOperations.contains(graph.nodes[end].operation)
        {
            end += 1
        }
        return start..<end
    }
}

/// A region that has been compiled and can be executed.
///
/// Separate from the backend because its lifetime is different: a backend lives
/// as long as the process and a compiled region lives as long as the model it
/// was compiled for. Holding one keeps whatever the backend allocated —
/// resident weights, a loaded model, a pipeline state — alive.
public protocol CompiledGraph: Sendable {
    /// Which backend produced it.
    var backend: BackendIdentifier { get }

    /// Nodes of the original graph this region covers, so the planner can tell
    /// what is left for the per-operation path.
    var coveredNodes: Range<Int> { get }

    /// Measured cost of one dispatch, independent of shape.
    ///
    /// The number that decides whether compiling was worth it. 89-116 µs on the
    /// accelerator, effectively zero on a CPU backend.
    var dispatchOverheadSeconds: Double { get }

    /// What the *device's* own clock says this region's executions cost, as a
    /// mean over the ones it has run, or zero for a backend that cannot say.
    ///
    /// **The number that decides what is left to win.** An execution's wall time
    /// is host encode, plus device execution, plus the round trip that joins
    /// them, and the three are removed by entirely different means — an indirect
    /// command buffer takes the first, a better kernel the second. A wall clock
    /// alone cannot tell them apart, and on a machine that is not idle it cannot
    /// be trusted to compare two runs either; the *ratio* of these two numbers
    /// inside one process can.
    var averageDeviceSeconds: Double { get }

    /// What the *host's* clock says one execution costs, from the first byte
    /// staged to the moment the device reports it done, as a mean.
    ///
    /// The other half of the split ``averageDeviceSeconds`` starts. Their
    /// difference is the host's own contribution — describing the work, handing
    /// it over, and being told it finished — which is the term an indirect
    /// command buffer or a cheaper binding removes and a better kernel does not.
    /// Reported apart from the caller's wall clock because a caller times the
    /// read-back and the sampler too, and those are removed by different means
    /// again.
    ///
    /// Zero for a backend that cannot say, which is the same answer
    /// ``averageDeviceSeconds`` gives.
    var averageSubmissionSeconds: Double { get }

    /// What the host spends *describing* one execution, as a mean.
    ///
    /// Contained in ``averageSubmissionSeconds``, and the part of it a caller
    /// can do something about by encoding differently. The remainder — that mean
    /// less this and less ``averageDeviceSeconds`` — is the round trip to the
    /// device and back, which is removed by submitting less often rather than by
    /// saying less. Zero for a backend that cannot say.
    var averageEncodeSeconds: Double { get }

    /// How many executions the means above are means *over*.
    ///
    /// A mean without its count cannot be differenced, and differencing is what
    /// a profiler does: to say what one window of executions cost when the
    /// counters have been running since load, a caller needs both endpoints and
    /// the number of samples between them. Zero for a backend that does not
    /// count.
    var submissionCount: Int { get }

    /// Whether this region can run over `cache`.
    ///
    /// Asked once, before a generation, rather than inside a token. A region
    /// containing an ``GraphOperation/attention`` node reads and writes the
    /// cache *where it computes*, so it accepts only a cache that lives there —
    /// and the honest place to discover that is at load, where the caller can
    /// still build a different one or keep the per-operation path.
    ///
    /// Defaults to `true`, which is right for every region with no node that
    /// touches a cache: those never look at it.
    ///
    /// - Complexity: O(1).
    func accepts(_ cache: any KeyValueCache) -> Bool

    /// Runs the region.
    ///
    /// - Parameters:
    ///   - inputs: every value named in the graph's `inputs`.
    ///   - outputs: preallocated storage for every value named in `outputs`.
    ///     Preallocated rather than returned because this runs once per token
    ///     and an allocation per token is a measurable share of a 3.7 ms
    ///     budget.
    ///   - cache: the sequence's key/value cache, for a region containing an
    ///     ``GraphOperation/attention`` node. Passed per call rather than bound
    ///     at compile because one compiled region serves every sequence, and a
    ///     sequence is exactly what a cache is.
    /// - Throws: ``EngineError/shapeMismatch(expected:actual:)`` when an input
    ///   or output does not match what was compiled.
    /// - Complexity: one dispatch; the arithmetic is the region's.
    func execute(
        inputs: [String: TensorView], outputs: inout [String: MutableTensor],
        cache: (any KeyValueCache)?
    ) throws(EngineError)
}

extension CompiledGraph {
    public func accepts(_ cache: any KeyValueCache) -> Bool { true }

    /// Runs a region that reads no cache.
    ///
    /// - Complexity: one dispatch.
    public func execute(
        inputs: [String: TensorView], outputs: inout [String: MutableTensor]
    ) throws(EngineError) {
        try execute(inputs: inputs, outputs: &outputs, cache: nil)
    }
}

/// Which levels of participation a backend offers.
///
/// Declared rather than inferred from a conformance so the dispatcher can
/// reason about it without a dynamic cast at every decision.
public struct ParticipationLevels: OptionSet, Sendable, Hashable {
    public let rawValue: Int
    public init(rawValue: Int) { self.rawValue = rawValue }

    /// Implements the individual primitives. Every backend does.
    public static let perOperation = ParticipationLevels(rawValue: 1 << 0)

    /// Compiles regions. Only backends whose dispatch cost makes per-operation
    /// use pointless — and those whose speed makes compiling worth it.
    public static let compiledSubgraph = ParticipationLevels(rawValue: 1 << 1)
}

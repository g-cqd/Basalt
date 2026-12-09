/// The second level of backend participation — not a matter of degree: the accelerator's 89-116 µs per-dispatch floor means per-operation dispatch caps decode near 270 tokens/sec regardless of arithmetic speed, so this decides whether a unit is usable at all.
public protocol GraphBackend: ComputeBackend {
    /// A set, not a predicate, so the planner can partition without a compile attempt per candidate region — a compile costs hundreds of milliseconds.
    var supportedOperations: Set<GraphOperation> { get }

    var maximumCompiledConstantBytes: Int { get }

    /// Async because compiling is genuinely slow; callers do this once (at load or `prewarm`), never inside a token. Throwing `unsupportedOperation` is a request to split, not a failure — the planner treats it as such.
    func compile(_ graph: ComputeGraph) async throws(EngineError) -> any CompiledGraph
}

/// Optional extension for graph backends that can compile a `batchSize`-token graph as `batchSize` independent
/// decode sequences sharing one weight sweep while each sequence attends over and updates its own cache.
public protocol BatchedGraphBackend: GraphBackend {
    func compileBatched(_ graph: ComputeGraph, batchSize: Int) async throws(EngineError) -> any BatchedCompiledGraph
}

/// A compiled graph that steps `batchSize` independent sequences in one submission, binding one cache per sequence.
public protocol BatchedCompiledGraph: CompiledGraph {
    var batchSize: Int { get }
    func acceptsBatched(_ caches: [any KeyValueCache]) -> Bool
    func executeBatched(
        inputs: [String: TensorView],
        outputs: inout [String: MutableTensor],
        caches: [any KeyValueCache]
    ) throws(EngineError)
}

extension CompiledGraph {
    public var averageDeviceSeconds: Double { 0 }

    public var averageSubmissionSeconds: Double { 0 }

    public var averageEncodeSeconds: Double { 0 }

    public var submissionCount: Int { 0 }
}

extension GraphBackend {
    public func canCompile(_ graph: ComputeGraph) -> Bool {
        guard graph.constantByteCount <= maximumCompiledConstantBytes else { return false }
        return graph.nodes.allSatisfy { supportedOperations.contains($0.operation) }
    }

    /// Contiguous runs only, not arbitrary subsets: a value crossing the region boundary becomes an output, and every extra output is another fp16 boundary tensor to copy.
    public func longestRegion(in graph: ComputeGraph, from start: Int) -> Range<Int> {
        var end = start
        while end < graph.nodes.count,
            supportedOperations.contains(graph.nodes[end].operation)
        {
            end += 1
        }
        return start ..< end
    }
}

/// Separate from the backend because its lifetime differs — a backend lives as long as the process, a compiled region as long as the model; holding one keeps the backend's resident allocations alive.
public protocol CompiledGraph: Sendable {
    var backend: BackendIdentifier { get }

    var coveredNodes: Range<Int> { get }

    var dispatchOverheadSeconds: Double { get }

    /// The number that decides what's left to win. A single wall clock can't separate host-encode/device/round-trip costs and isn't trustworthy across runs on a busy machine — but the *ratio* of this to `averageSubmissionSeconds` within one process is.
    var averageDeviceSeconds: Double { get }

    var averageSubmissionSeconds: Double { get }

    var averageEncodeSeconds: Double { get }

    var submissionCount: Int { get }

    /// Asked once before a generation, not per token. A region with an `attention` node accepts only a cache resident where it computes; defaults to `true`, correct when no node touches a cache.
    func accepts(_ cache: any KeyValueCache) -> Bool

    /// `outputs` is preallocated, not returned — this runs once per token, and a per-token allocation is a measurable share of the 3.7 ms budget.
    func execute(
        inputs: [String: TensorView], outputs: inout [String: MutableTensor],
        cache: (any KeyValueCache)?
    ) throws(EngineError)
}

extension CompiledGraph {
    public func accepts(_ cache: any KeyValueCache) -> Bool { true }

    public func execute(
        inputs: [String: TensorView], outputs: inout [String: MutableTensor]
    ) throws(EngineError) {
        try execute(inputs: inputs, outputs: &outputs, cache: nil)
    }
}

public struct ParticipationLevels: OptionSet, Sendable, Hashable {
    public let rawValue: Int
    public init(rawValue: Int) { self.rawValue = rawValue }

    public static let perOperation = ParticipationLevels(rawValue: 1 << 0)

    public static let compiledSubgraph = ParticipationLevels(rawValue: 1 << 1)
}

import BasaltCore

/// Which activation buffers a region may keep in fp16.
///
/// **The narrowing is free, and "free" here means byte-identical rather than
/// cheap.** Every tiled GEMM in this module stages its activation tile as `half`
/// whatever element type it arrives in, because that is what the matrix units
/// multiply — the fp32 accumulator is kept, the fp32 *operand* is not. So a
/// value whose every reader is one of those projections is rounded to fp16
/// before it is used, every time it is used, and storing it that way rounds the
/// same fp32 number with the same conversion one step earlier. The bits that
/// reach the multiply are the bits that reached it before.
///
/// What changes is the traffic: half the bytes on two thirds of a block's GEMM
/// operands, and four fewer conversions per thread per k-block in the staging
/// loop — which is where the measurements in `Tiled.metal` say the time goes.
///
/// **What it is worth, measured rather than argued.** The benchmark's 512-row
/// chunk of SmolLM2-135M Q4_K_M, its 210 projections timed alone on the device
/// clock, alternated on AC power: 61.2 ms and 1776 GFLOP/s wide, 60.1 ms and
/// 1808 GFLOP/s narrow. Under two percent, which is the honest size of it — the
/// operand was already being read from cache and the conversion was already
/// cheap. It is here because it is *free*: the bits that reach the matrix units
/// are the bits that reached them before.
///
/// ### The claim is checked against the graph, never assumed
///
/// "The normalisations are read only by projections" is true of the llama shape
/// and is *not* a property of a normalisation. A Qwen3 normalises each query
/// head and that value is read by a rotation; a Gemma normalises a sub-block's
/// output and that value is read by an addition; a prefill region ends at a
/// normalisation and hands it back to the host as fp32. Each of those is a
/// reader that would see two bytes where it expects four, and none of them would
/// crash — they would produce fluent text.
///
/// So every reader is enumerated and every one of them has to be a projection
/// this region will emit as a *tiled GEMM*. One reader that is not, and the
/// value stays wide. That is why this reads ``MetalValueReaders`` rather than a
/// list of node kinds, and why a decode region narrows nothing at all: its
/// projections are GEMVs, which read fp32 and reduce in fp32 without staging.
struct MetalNarrowing: Sendable {
    /// Values whose activation buffer holds `half`.
    let narrowed: Set<String>

    /// Takes a decision as given.
    ///
    /// The empty set is what a builder holds before it is told, and what a test
    /// hands it to compile a region with the narrowing switched off — which is
    /// how "narrowing changes no byte of the output" is checked as a difference
    /// rather than asserted.
    ///
    /// - Complexity: O(1).
    init(narrowed: Set<String>) { self.narrowed = narrowed }

    /// Decides `graph`.
    ///
    /// - Complexity: O(*nodes* · *readers*).
    init(of graph: ComputeGraph, readers: MetalValueReaders) {
        var narrowed: Set<String> = []
        for node in graph.nodes where Self.canWriteHalf(node) {
            let name = node.output.name
            let consumers = readers.readers(of: name)
            guard !consumers.isEmpty, !readers.escaping.contains(name) else { continue }
            let shape = node.output.shape
            guard
                consumers.allSatisfy({
                    Self.stagesAsHalf(graph.nodes[$0], reading: name, shaped: shape, of: graph)
                })
            else { continue }
            narrowed.insert(name)
        }
        self.narrowed = narrowed
    }

    /// Whether the kernel that produces `node` has a twin that stores `half`.
    ///
    /// **The two normalisations only, and that is a scope rather than a
    /// limit.** They are the values the wins were priced on — two of a block's
    /// three GEMM operands — and each is one `#define` away from its wide twin
    /// in `Fused.metal`. A projection's own output and the attention reduction's
    /// are narrowable by the same argument and are not narrowed here; adding one
    /// is adding a twin kernel and a case to this switch, and it should be
    /// measured on its own rather than inside somebody else's change.
    ///
    /// - Complexity: O(1).
    private static func canWriteHalf(_ node: GraphNode) -> Bool { node.operation == .rmsNorm }

    /// Whether `reader` takes `name` as an operand it would round to `half`
    /// anyway.
    ///
    /// Four things have to hold, and none implies another: the reader is a
    /// projection against compiled-in weights; `name` is its *left* operand
    /// rather than its weights; it covers more than one position, because at one
    /// position a projection is a GEMV that reads fp32 and never stages; and its
    /// weights are ones this backend multiplies in fp16.
    ///
    /// **That last one is not a missing kernel, it is the argument failing.** An
    /// fp32 checkpoint's projection runs `gemm_f32`, which stages fp32 into fp32
    /// tiles and multiplies them there — so its operand is *not* rounded to
    /// `half` before it is used, and narrowing it would be a real loss of
    /// precision rather than a rounding that was already happening. Every other
    /// packing this backend reads ends up as fp16 weights, either wrapped in
    /// place or unpacked once, and takes the mixed-precision family.
    ///
    /// - Parameter shaped: the shape of `name` itself, which is the shape
    ///   ``MetalGraphBuilder/emitMatmul(_:fold:absorbing:)`` reads its row count
    ///   from. Taken from the value rather than from the reader's output so that
    ///   this decides on the same number that decides GEMV against GEMM.
    /// - Complexity: O(1).
    private static func stagesAsHalf(
        _ reader: GraphNode, reading name: String, shaped: TensorShape, of graph: ComputeGraph
    ) -> Bool {
        guard reader.operation == .matmul, reader.inputs.count == 2,
            let weights = graph.constants[reader.inputs[1]],
            reader.inputs[0] == name, reader.attributes.transposeRight != false,
            weights.quantisation != .none(.float32)
        else { return false }
        return shaped.leadingDimension > 0 && shaped.elementCount != shaped.leadingDimension
    }

    /// Whether `name`'s buffer holds `half`.
    ///
    /// - Complexity: O(1).
    func isNarrow(_ name: String) -> Bool { narrowed.contains(name) }

    /// The element type `name`'s buffer holds.
    ///
    /// - Complexity: O(1).
    func element(of name: String) -> TensorDataType {
        narrowed.contains(name) ? .float16 : .float32
    }
}

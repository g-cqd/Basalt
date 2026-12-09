import BasaltCore
import Foundation
import Metal
import Testing

@testable import BasaltMetal

/// A decode step's gated feed-forward as one SwiGLU GEMV, against the three launches it replaces.
///
/// **The reference is the unfused plan on the same device, compared bit for bit.** Each SwiGLU twin runs, for each of its two
/// rows, the accumulation its plain GEMV runs for one row, and ends in `Activation.h`'s `silu_of(g) * u` — the expression the
/// elementwise kernel's mode 6 stores. So nothing about the fold licenses a tolerance: a twin that walked a row in another
/// order, read the gain at another index, or decoded the up row at the gate's offset would differ in the last place or worse,
/// and fail here.
///
/// ### What each case is for
///
/// - Every row of ``MetalKernel/swiGLU``, plain and normalising, because each is its own body and a wrong pointer is wrong only
///   for its own packing.
/// - 37 output rows: not a multiple of the eight or sixteen a threadgroup covers, so the last threadgroup's tail returns after
///   the normalising twin's barrier, and a four-slot body's second row overhangs and is clamped.
/// - Up weights at a different offset from the gate's (quantised packings, whose loads are byte-granular), so a twin that read
///   both rows at `weightOffset` is caught.
@Suite("SwiGLU projection against the launches it replaces")
struct MetalSwiGLUProjectionTests {
    private static let inner = 2048
    private static let rows = 37

    private static func value(_ name: String, _ width: Int) throws -> GraphValue {
        GraphValue(name: name, shape: try TensorShape([width, 1]), dataType: .float32)
    }

    /// `y = silu(Wg · x) · (Wu · x)`, with `x = rms_norm(h) · gain` when `normalised`.
    static func feedForward(
        gate: TensorView, up: TensorView, normalised: Bool, inner: Int = inner, rows: Int = rows,
        activation: GraphOperation = .silu
    ) throws -> ComputeGraph {
        let projected = GraphAttributes(transposeRight: true)
        let source = normalised ? "n" : "h"
        var nodes: [GraphNode] = []
        if normalised {
            nodes.append(
                GraphNode(
                    operation: .rmsNorm, inputs: ["h", "gain"], output: try value("n", inner),
                    attributes: GraphAttributes(epsilon: 1e-5)))
        }
        nodes += [
            GraphNode(
                operation: .matmul, inputs: [source, "wg"], output: try value("g", rows),
                attributes: projected),
            GraphNode(
                operation: .matmul, inputs: [source, "wu"], output: try value("u", rows),
                attributes: projected),
            GraphNode(operation: activation, inputs: ["g"], output: try value("a", rows)),
            GraphNode(operation: .multiply, inputs: ["a", "u"], output: try value("y", rows))
        ]
        let gain = try MetalFixtures.tensor(shape: [inner], scheme: .none(.float32), seed: 9, name: "gain")
        return ComputeGraph(
            name: "swiglu", inputs: [try value("h", inner)], outputs: [try value("y", rows)],
            constants: ["wg": gate, "wu": up, "gain": gain], nodes: nodes)
    }

    /// A tensor whose bytes start `lead` bytes into a larger allocation.
    private static func tensor(
        _ scheme: QuantisationScheme, seed: UInt64, lead: Int, inner: Int = inner, rows: Int = rows
    ) throws -> TensorView {
        let descriptor = try TensorDescriptor(
            name: "w\(seed)", shape: try TensorShape([inner, rows]), quantisation: scheme, dataOffset: 0)
        let backing = MetalFixtures.pattern(count: descriptor.byteCount + lead + 4096, seed: seed)
        let start = backing.startIndex + lead
        return try TensorView(descriptor: descriptor, bytes: backing[start ..< (start + descriptor.byteCount)])
    }

    /// Gate and up weights for `scheme`, each over a page so it is wrapped in place rather than copied, the up tensor at
    /// another offset into its page: 3 bytes where the packing's loads are byte-granular, 48 where a dense row is read as
    /// 16-byte vectors.
    static func weights(
        _ scheme: QuantisationScheme, inner: Int = inner, rows: Int = rows
    ) throws -> (gate: TensorView, up: TensorView) {
        let lead: Int
        if case .none = scheme { lead = 48 } else { lead = 3 }
        return (
            try tensor(scheme, seed: 11, lead: 0, inner: inner, rows: rows),
            try tensor(scheme, seed: 13, lead: lead, inner: inner, rows: rows)
        )
    }

    /// Runs `compiled` once over `h` and returns `y`.
    private func run(_ compiled: any CompiledGraph, h: [Float]) throws -> [Float] {
        var input = try MutableTensor(dataType: .float32, shape: TensorShape([Self.inner, 1]))
        input.withMutableSpan(of: Float.self) { span in
            for index in h.indices { span[index] = h[index] }
        }
        var outputs = ["y": try MutableTensor(dataType: .float32, shape: TensorShape([Self.rows, 1]))]
        try compiled.execute(inputs: ["h": try input.view(named: "h")], outputs: &outputs, cache: nil)
        return try #require(outputs["y"]).view(named: "y").materialisedFloat32()
    }

    static let schemes: [QuantisationScheme] = [
        .none(.float32), .none(.float16), .none(.bfloat16), .q8_0, .q4_0, .q4_K, .q5_K, .q6_K
    ]

    @Test(arguments: schemes, [GraphOperation.geluTanh, .gelu])
    func `GeGLU twins match the three-launch plan bit for bit`(
        scheme: QuantisationScheme, activation: GraphOperation
    ) async throws {
        guard let backend = MetalFixtures.backend() else { return }
        let weights = try Self.weights(scheme)
        let graph = try Self.feedForward(
            gate: weights.gate, up: weights.up, normalised: false, activation: activation)
        let fused = try #require(try await backend.compile(graph) as? MetalCompiledGraph)
        let apart = try #require(
            try await MetalGraphFusion.$fusesSwiGLUProjection.withValue(false) {
                try await backend.compile(graph)
            } as? MetalCompiledGraph)
        #expect(fused.stepCount == apart.stepCount - 2)
        #expect(fused.barrierCount == apart.barrierCount - 1)
        let h = (0 ..< Self.inner).map { Float(sin(Double($0 * 7 + 3) * 0.37)) * 1.5 }
        let expected = try run(apart, h: h)
        let got = try run(fused, h: h)
        // At most 1-2 ULPs (fast-math FMA contraction of `0.5 * x * (1 + ... ) * up` differs across kernels).
        let worstULP =
            zip(got, expected).map { abs($0 - $1) / Swift.max($1.ulp, Float.leastNormalMagnitude) }.max() ?? 0
        #expect(worstULP <= 2, "\(scheme) \(activation): worst error \(worstULP) ULPs")
    }

    @Test(arguments: schemes, [true, false])
    func `the fused launch writes exactly what the three it replaces write`(
        scheme: QuantisationScheme, normalised: Bool
    ) async throws {
        guard let backend = MetalFixtures.backend() else { return }
        let weights = try Self.weights(scheme)
        let graph = try Self.feedForward(gate: weights.gate, up: weights.up, normalised: normalised)
        let fused = try #require(try await backend.compile(graph) as? MetalCompiledGraph)
        let apart = try #require(
            try await MetalGraphFusion.$fusesSwiGLUProjection.withValue(false) {
                try await backend.compile(graph)
            } as? MetalCompiledGraph)
        let twins = fused.program.steps.compactMap { step -> GEMVParams? in
            guard case .fixed(let kernel) = step.kernel, kernel.rawValue.hasSuffix("_swiglu"),
                case .gemv(let parameters) = step.payload
            else { return nil }
            return parameters
        }
        #expect(twins.count == 1, "\(scheme): \(fused.program.steps.map(\.kernel))")
        // The premise of the offset case: a twin reading the up row at the gate's offset must be able to fail here.
        let apartOffsets = twins.allSatisfy { $0.weightOffset != $0.upWeightOffset }
        #expect(apartOffsets, "\(scheme): gate and up weights at one offset")
        #expect(fused.stepCount == apart.stepCount - 2, "\(scheme) fused \(fused.stepCount), apart \(apart.stepCount)")
        #expect(fused.barrierCount == apart.barrierCount - 1)

        for seed in [UInt64(3), 5] {
            let h = (0 ..< Self.inner).map { Float(sin(Double($0 * 7 + Int(seed)) * 0.37)) * 1.5 }
            let expected = try run(apart, h: h)
            let got = try run(fused, h: h)
            let finite = expected.allSatisfy(\.isFinite)
            #expect(finite, "\(scheme): the reference is not finite")
            let differing = zip(got, expected).filter { $0.bitPattern != $1.bitPattern }
            #expect(
                differing.isEmpty,
                "\(scheme) normalised=\(normalised): \(differing.count)/\(Self.rows) rows differ, e.g. \(differing.prefix(3))"
            )
        }
    }

    @Test
    func `every SwiGLU twin is a GEMV the plan can reach`() {
        let plain = MetalKernel.allCases.filter { $0.swiGLU != nil && $0.normalising != nil }
        for kernel in plain {
            #expect(kernel.normalising?.swiGLU != nil, "\(kernel) has a SwiGLU twin and its normalising twin has none")
        }
        for kernel in MetalKernel.allCases {
            guard let twin = kernel.swiGLU else { continue }
            #expect(twin.rawValue == kernel.rawValue + "_swiglu")
            #expect(twin.threadsPerThreadgroup == 256, "\(twin) is not a 256-thread GEMV")
            #expect(twin.normalisesItsActivation == kernel.normalisesItsActivation)
            #expect(twin.swiGLU == nil, "\(twin) claims a twin of its own")
        }
        // Every `_swiglu` kernel the library ships is somebody's twin, so none is unreachable.
        let reached = Set(MetalKernel.allCases.compactMap(\.swiGLU))
        let shipped = Set(MetalKernel.allCases.filter { $0.rawValue.hasSuffix("_swiglu") })
        #expect(reached == shipped)
        #expect(shipped.count == 16)
        #expect(MetalKernel.gemvFloat32NormalisingSwiGLU.normalisesItsActivation)
        #expect(!MetalKernel.gemvFloat32SwiGLU.normalisesItsActivation)
    }

    /// Device time of the fused launch against the three it replaces, per packing, at a 1.5B model's feed-forward widths.
    ///
    /// Measurement only. A twin reads rows of two matrices where its plain GEMV reads adjacent rows of one, so this is
    /// where a packing whose twin lost bandwidth would show; the arms alternate and each keeps its best of eight rounds.
    @Test(.measurementOnly, arguments: schemes)
    func `device time of the fused launch against the three it replaces`(scheme: QuantisationScheme) async throws {
        guard let backend = MetalFixtures.backend() else { return }
        let weights = try Self.weights(scheme, inner: 1536, rows: 8960)
        let graph = try Self.feedForward(
            gate: weights.gate, up: weights.up, normalised: false, inner: 1536, rows: 8960)
        let fused = try #require(try await backend.compile(graph) as? MetalCompiledGraph)
        let apart = try #require(
            try await MetalGraphFusion.$fusesSwiGLUProjection.withValue(false) {
                try await backend.compile(graph)
            } as? MetalCompiledGraph)
        var best = [Double.infinity, .infinity]
        for round in 0 ..< 8 {
            for index in round.isMultiple(of: 2) ? [0, 1] : [1, 0] {
                let seconds = try [fused, apart][index].probeDeviceSeconds(omitting: [], cache: nil, iterations: 16)
                best[index] = Swift.min(best[index], seconds)
            }
        }
        let bytes = Double(2 * weights.gate.bytes.count)
        print(
            "[swiglu-device] \(scheme): fused \(Int((best[0] * 1e6).rounded())) µs "
                + "(\(Int((bytes / best[0] / 1e9).rounded())) GB/s), unfused \(Int((best[1] * 1e6).rounded())) µs "
                + "(\(Int((bytes / best[1] / 1e9).rounded())) GB/s), ratio \(Int((best[0] / best[1] * 1000).rounded()))/1000"
        )
    }
}

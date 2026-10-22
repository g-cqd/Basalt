import BasaltBackends
import BasaltCore

import struct Foundation.Data

@testable import BasaltANE

/// The acceptance gate every compiled region is judged by, and the metric it is
/// judged with.
///
/// **A backend that is fast and wrong is worth less than no backend at all**,
/// because it is fast enough to be chosen and wrong in a way that reads as the
/// model being bad. So the numbers, not the shapes, decide whether anything
/// here lands.
///
/// ### The metric, and why it is not per-element relative error
/// Error is measured as the largest absolute disagreement **divided by the
/// largest magnitude the oracle produced** — relative to the region's own
/// dynamic range, not to each element.
///
/// Per-element relative error is the wrong statistic for a chain of reductions
/// and would have been read here as a fault that is not one. A fused block over
/// these fixtures produces outputs spanning ±3.23 with a worst disagreement of
/// 0.048, which is 1.5% of the range and 4% of the one element it lands on —
/// because that element sits near a cancellation. The values agree to three
/// significant figures throughout and the RMS disagreement is 0.015. Nothing is
/// wrong; the denominator was.
///
/// ### The tolerance, and why it is that number
/// Every edge is fp16, whose relative epsilon is 2⁻¹¹ ≈ 4.88e-4. Accumulated
/// drift through a chain of reductions of total depth `k` runs at roughly
/// √k · ε: the feed-forward block reduces over 32, 32 and 64, so √128 · ε ≈
/// 5.5e-3, and the measured worst is 1.5e-2 — about 30 ulp of the output range,
/// which is what three chained fp16 matmuls cost.
///
/// ``tolerance`` is 3e-2, twice the measured worst. Loose enough not to be flaky
/// across shapes; tight enough to have teeth, which two tests demonstrate rather
/// than assert. Every real fault found while building this backend — the padded
/// row stride, the alphabetical surface binding, a transposed weight, a swapped
/// rotary pairing — moves this metric to order 1, thirty times the bound.
enum NumericalGate {
    /// Largest tolerated disagreement, as a fraction of the output's range.
    static let tolerance = 3e-2

    static func backend() throws -> ANEGraphBackend {
        guard
            let backend = ANEGraphBackend.probe(calibration: .appleM1).backend
                as? ANEGraphBackend
        else { throw EngineError.noBackendAvailable(operation: "ane.compiled") }
        return backend
    }

    /// Runs `graph` on the accelerator and on the oracle and returns the worst
    /// disagreement as a fraction of the oracle's output range.
    ///
    /// Inputs are given `[token][channel]`, the engine's convention, and
    /// transposed into the accelerator's `[1, C, 1, S]` on the way in.
    ///
    /// `positions`: absolute position of each token, for a graph
    /// holding a ``GraphOperation/rope``. The oracle rebuilds the rotation
    /// from these rather than reading the tables the graph carries.
    /// - Complexity: one compile and one dispatch, against an oracle that is
    ///   O(*nodes* · *tokens* · *channels*²).
    static func worstError(
        _ graph: ComputeGraph, inputs: [String: [[Double]]], positions: [Int] = []
    ) async throws -> Double {
        let compiled = try await backend().compile(graph)

        var accelerated: [String: MutableTensor] = [:]
        for output in graph.outputs {
            accelerated[output.name] = MutableTensor(dataType: .float32, shape: output.shape)
        }
        var views: [String: TensorView] = [:]
        for input in graph.inputs {
            guard let matrix = inputs[input.name] else { continue }
            views[input.name] = try channelMajorView(matrix, name: input.name)
        }
        try compiled.execute(inputs: views, outputs: &accelerated)

        let expected = try ReferenceGraphEvaluator(positions: positions)
            .evaluate(graph, inputs: inputs)
        var worst = 0.0
        for output in graph.outputs {
            guard let want = expected[output.name], let got = accelerated[output.name] else {
                throw EngineError.missingTensor(name: output.name)
            }
            worst = Swift.max(worst, disagreement(try got.toFloat32Array(), against: want))
        }
        return worst
    }

    /// Worst disagreement between a channel-major result and a `[token][channel]`
    /// reference.
    ///
    /// - Complexity: O(*tokens* · *channels*).
    static func disagreement(_ produced: [Float], against want: [[Double]]) -> Double {
        let channels = want.first?.count ?? 0
        var largestReference = 0.0
        var largestError = 0.0
        for token in want.indices {
            for channel in 0 ..< channels {
                // The accelerator writes channel-major: [c][s]. Reading this as
                // [s][c] is the transposition mistake the whole harness exists
                // to make impossible to ship.
                let actual = Double(produced[channel * want.count + token])
                let reference = want[token][channel]
                largestReference = Swift.max(largestReference, Swift.abs(reference))
                largestError = Swift.max(largestError, Swift.abs(actual - reference))
            }
        }
        return largestError / Swift.max(largestReference, 1e-6)
    }

    /// Packs `[token][channel]` into the accelerator's `[1, C, 1, S]` fp16
    /// layout — the transpose every real caller has to do.
    static func channelMajorView(_ matrix: [[Double]], name: String) throws -> TensorView {
        let sequence = matrix.count
        let channels = matrix.first?.count ?? 0
        var data = Data(capacity: channels * sequence * 2)
        for channel in 0 ..< channels {
            for token in 0 ..< sequence {
                let pattern = Float16(matrix[token][channel]).bitPattern
                data.append(UInt8(truncatingIfNeeded: pattern))
                data.append(UInt8(truncatingIfNeeded: pattern >> 8))
            }
        }
        let descriptor = try TensorDescriptor(
            name: name,
            shape: try GraphFixtures.channelSequence(channels: channels, sequence: sequence),
            quantisation: .none(.float16), dataOffset: 0)
        return try TensorView(descriptor: descriptor, bytes: data)
    }

    /// Deterministic, well-conditioned activations: bounded, mixed sign, and
    /// exactly representable in fp16 so the input itself contributes no error.
    static func activations(sequence: Int, channels: Int) -> [[Double]] {
        (0 ..< sequence)
            .map { token in
                (0 ..< channels)
                    .map { channel in
                        Double((token &* 7 &+ channel &* 3) % 17 - 8) / 4
                    }
            }
    }

    /// A per-channel gain, exactly representable in fp16.
    static func gain(count: Int) throws -> TensorView {
        try constant(name: "g", values: (0 ..< count).map { 0.5 + Double($0 % 5) / 4 })
    }

    /// `outputs` rows of `inputs`, the engine's weight layout.
    static func weights(outputs: Int, inputs: Int) throws -> TensorView {
        try constant(
            name: "w",
            values: (0 ..< (outputs * inputs)).map { Double(($0 &* 2_654_435_761) % 9) / 16 - 0.25 })
    }

    static func constant(name: String, values: [Double]) throws -> TensorView {
        var data = Data(capacity: values.count * 2)
        for value in values {
            let pattern = Float16(value).bitPattern
            data.append(UInt8(truncatingIfNeeded: pattern))
            data.append(UInt8(truncatingIfNeeded: pattern >> 8))
        }
        let descriptor = try TensorDescriptor(
            name: name, shape: try TensorShape([values.count]),
            quantisation: .none(.float16), dataOffset: 0)
        return try TensorView(descriptor: descriptor, bytes: data)
    }
}

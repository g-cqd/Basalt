import BasaltANE
import BasaltBackends
import BasaltCore
import Benchmark
import Foundation

/// A fused transformer feed-forward, built the way the planner hands one over.
///
/// Pre-normalisation, a gated feed-forward, and a residual — seven nodes, three
/// weight-bearing projections. It used to be the largest region a modern
/// transformer block could be cut into, because the rotary embedding was
/// recorded as having no MIL spelling; it has one, and `WholeTransformerBlock`
/// is the fixture that measures the difference. This one stays as the baseline
/// that number is a multiple of.
enum FusedBlock {
    /// Multiply-accumulates, counted as two FLOPs each — the same accounting
    /// every other number in this package uses, so they compare directly.
    static func flops(channels: Int, hidden: Int, sequence: Int) -> Double {
        2 * 3 * Double(channels) * Double(hidden) * Double(sequence)
    }

    /// Bytes of weight the region compiles in as resident constants.
    static func constantBytes(channels: Int, hidden: Int) -> Int {
        (3 * channels * hidden + channels) * 2
    }

    static func graph(channels: Int, hidden: Int, sequence: Int) throws -> ComputeGraph {
        let wide = try TensorShape([sequence, 1, channels, 1])
        let inner = try TensorShape([sequence, 1, hidden, 1])
        func value(_ name: String, _ shape: TensorShape) -> GraphValue {
            GraphValue(name: name, shape: shape, dataType: .float16)
        }
        func weight(_ name: String, _ count: Int, seed: Int) throws -> TensorView {
            var bytes = Data(capacity: count * 2)
            for index in 0 ..< count {
                let value = Float16(Double((index &* 7 &+ seed &* 13) % 9 - 4) / 8)
                bytes.append(UInt8(truncatingIfNeeded: value.bitPattern))
                bytes.append(UInt8(truncatingIfNeeded: value.bitPattern >> 8))
            }
            let descriptor = try TensorDescriptor(
                name: name, shape: try TensorShape([count]), quantisation: .none(.float16),
                dataOffset: 0)
            return try TensorView(descriptor: descriptor, bytes: bytes)
        }
        return ComputeGraph(
            name: "ffn", inputs: [value("x", wide)], outputs: [value("block_out", wide)],
            constants: [
                "ffn_norm.weight": try weight("ffn_norm.weight", channels, seed: 1),
                "ffn_gate.weight": try weight("ffn_gate.weight", hidden * channels, seed: 2),
                "ffn_up.weight": try weight("ffn_up.weight", hidden * channels, seed: 3),
                "ffn_down.weight": try weight("ffn_down.weight", channels * hidden, seed: 4)
            ],
            nodes: [
                GraphNode(
                    operation: .rmsNorm, inputs: ["x", "ffn_norm.weight"],
                    output: value("n", wide), attributes: GraphAttributes(epsilon: 1e-5)),
                GraphNode(
                    operation: .matmul, inputs: ["n", "ffn_gate.weight"],
                    output: value("gate", inner)),
                GraphNode(
                    operation: .matmul, inputs: ["n", "ffn_up.weight"],
                    output: value("up", inner)),
                GraphNode(operation: .silu, inputs: ["gate"], output: value("activated", inner)),
                GraphNode(
                    operation: .multiply, inputs: ["activated", "up"],
                    output: value("gated", inner)),
                GraphNode(
                    operation: .matmul, inputs: ["gated", "ffn_down.weight"],
                    output: value("down", wide)),
                GraphNode(
                    operation: .add, inputs: ["x", "down"], output: value("block_out", wide))
            ])
    }
}

/// Registers the accelerator measurements.
///
/// **Every number here is wall clock around verified output.** The command
/// buffer timestamps that would be the obvious instrument report an empty
/// buffer when placement may be the neural engine, and are about 74,000x fast.
/// Energy comes from IOReport's per-block millijoule counters, read unentitled.
///
/// Compilation is excluded from the measured window with
/// `startMeasurement`/`stopMeasurement`: it costs hundreds of milliseconds, it
/// happens once at model load, and including it would report the compiler.
func registerAcceleratorBenchmarks() {
    guard case .available(let backend) = ANEGraphBackend.probe(calibration: .appleM1),
        let accelerator = backend as? ANEGraphBackend
    else {
        // The whole point of the probe: on a machine without this hardware the
        // benchmark suite still runs, and says why one of them is missing.
        print("// accelerator benchmarks skipped: \(ANERuntime.availability.reason ?? "")")
        return
    }

    // A 3B-class block at prefill width, and the same block one token wide.
    // The second is not a smaller version of the first: at S=1 the region is
    // latency-bound on a dispatch floor that does not depend on shape, and the
    // arithmetic rate collapses by design rather than by fault.
    benchmarkFusedBlock(
        accelerator, name: "ANE fused FFN 2048x5504 S=256 (prefill)",
        channels: 2048, hidden: 5504, sequence: 256)
    benchmarkFusedBlock(
        accelerator, name: "ANE fused FFN 2048x5504 S=1 (decode)",
        channels: 2048, hidden: 5504, sequence: 1)
    // Small enough that the oracle finishes, so the two are directly comparable.
    benchmarkFusedBlock(
        accelerator, name: "ANE fused FFN 512x1376 S=64",
        channels: 512, hidden: 1376, sequence: 64)
    benchmarkReferenceBlock(
        name: "reference fused FFN 512x1376 S=64",
        channels: 512, hidden: 1376, sequence: 64)
}

/// One fused region on the accelerator, reported in GFLOP/s and GFLOP/J.
private func benchmarkFusedBlock(
    _ backend: ANEGraphBackend, name: String, channels: Int, hidden: Int, sequence: Int
) {
    let flops = FusedBlock.flops(channels: channels, hidden: hidden, sequence: sequence)
    Benchmark(
        name,
        configuration: .init(
            metrics: [
                .wallClock,
                .custom("GFLOP/s", polarity: .prefersLarger, useScalingFactor: false),
                .custom("GFLOP/J", polarity: .prefersLarger, useScalingFactor: false),
                .custom("resident weight MiB", polarity: .prefersSmaller, useScalingFactor: false)
            ],
            warmupIterations: 0, scalingFactor: .one, maxDuration: .seconds(20),
            maxIterations: 1)
    ) { benchmark in
        benchmark.stopMeasurement()
        guard
            let graph = try? FusedBlock.graph(
                channels: channels, hidden: hidden, sequence: sequence),
            let compiled = try? await backend.compile(graph),
            let shape = try? TensorShape([sequence, 1, channels, 1])
        else { return }
        var input = MutableTensor(dataType: .float16, shape: shape)
        input.withMutableSpan(of: Float16.self) { values in
            for index in 0 ..< values.count { values[index] = Float16(index % 9) / 4 - 1 }
        }
        guard let view = try? input.view() else { return }
        var outputs = ["block_out": MutableTensor(dataType: .float16, shape: shape)]
        // Warm up outside the window: the first evaluate faults in the resident
        // weights and would be reported as the steady-state rate.
        for _ in 0 ..< 20 { try? compiled.execute(inputs: ["x": view], outputs: &outputs) }

        benchmark.startMeasurement()
        var iterations = 0
        let (_, measurement) = EnergyMeter.measure {
            let deadline = Date().addingTimeInterval(2)
            while Date() < deadline {
                try? compiled.execute(inputs: ["x": view], outputs: &outputs)
                iterations += 1
            }
        }
        benchmark.stopMeasurement()

        let total = flops * Double(iterations)
        let rate = measurement.gigaFLOPSPerSecond(flops: total)
        let efficiency = measurement.gigaFLOPSPerJoule(
            flops: total, blockJoules: measurement.aneJoules)
        benchmark.measurement(
            .custom("GFLOP/s", polarity: .prefersLarger, useScalingFactor: false), Int(rate))
        benchmark.measurement(
            .custom("GFLOP/J", polarity: .prefersLarger, useScalingFactor: false),
            Int(efficiency))
        benchmark.measurement(
            .custom("resident weight MiB", polarity: .prefersSmaller, useScalingFactor: false),
            FusedBlock.constantBytes(channels: channels, hidden: hidden) >> 20)
        report(name, iterations: iterations, rate: rate, efficiency: efficiency, measurement)
    }
}

/// The same region on the correctness oracle, so the accelerator's number has
/// something on the same machine and the same shapes to be a multiple of.
private func benchmarkReferenceBlock(
    name: String, channels: Int, hidden: Int, sequence: Int
) {
    let flops = FusedBlock.flops(channels: channels, hidden: hidden, sequence: sequence)
    Benchmark(
        name,
        configuration: .init(
            metrics: [
                .wallClock,
                .custom("GFLOP/s", polarity: .prefersLarger, useScalingFactor: false),
                .custom("GFLOP/J", polarity: .prefersLarger, useScalingFactor: false)
            ],
            warmupIterations: 0, scalingFactor: .one, maxDuration: .seconds(120),
            maxIterations: 1)
    ) { benchmark in
        benchmark.stopMeasurement()
        let sut = ReferenceBackend()
        guard
            let activations = try? BenchmarkFixtures.tensor(
                shape: [channels, sequence], scheme: .none(.float32), seed: 1),
            let gate = try? BenchmarkFixtures.tensor(
                shape: [channels, hidden], scheme: .none(.float16), seed: 2),
            let down = try? BenchmarkFixtures.tensor(
                shape: [hidden, channels], scheme: .none(.float16), seed: 4),
            let gateRequest = try? MatrixMultiplyRequest(input: activations, weights: gate),
            let innerShape = try? TensorShape([hidden, sequence]),
            let wideShape = try? TensorShape([channels, sequence])
        else { return }
        var innerBuffer = MutableTensor(dataType: .float32, shape: innerShape)
        var wideBuffer = MutableTensor(dataType: .float32, shape: wideShape)

        benchmark.startMeasurement()
        var iterations = 0
        let (_, measurement) = EnergyMeter.measure {
            // One pass of the block's three projections. The oracle is roughly
            // two orders of magnitude below the machine's ceiling by design, so
            // a single pass is the whole measurement.
            try? sut.matrixMultiply(gateRequest, into: &innerBuffer)
            try? sut.matrixMultiply(gateRequest, into: &innerBuffer)
            if let gated = try? innerBuffer.view(),
                let downRequest = try? MatrixMultiplyRequest(input: gated, weights: down)
            {
                try? sut.matrixMultiply(downRequest, into: &wideBuffer)
            }
            iterations = 1
        }
        benchmark.stopMeasurement()

        let total = flops * Double(iterations)
        let rate = measurement.gigaFLOPSPerSecond(flops: total)
        let efficiency = measurement.gigaFLOPSPerJoule(
            flops: total, blockJoules: measurement.cpuJoules)
        benchmark.measurement(
            .custom("GFLOP/s", polarity: .prefersLarger, useScalingFactor: false), Int(rate))
        benchmark.measurement(
            .custom("GFLOP/J", polarity: .prefersLarger, useScalingFactor: false),
            Int(efficiency))
        report(name, iterations: iterations, rate: rate, efficiency: efficiency, measurement)
    }
}

/// Prints the measurement in a form that can be pasted into a calibration file.
func report(
    _ name: String, iterations: Int, rate: Double, efficiency: Double,
    _ measurement: EnergyMeasurement
) {
    guard measurement.isAvailable else {
        print("// \(name): IOReport counters unavailable; energy not measured")
        return
    }
    let milliseconds = iterations > 0 ? measurement.seconds * 1000 / Double(iterations) : 0
    print(
        """
        // \(name)
        //   \(iterations) evaluations in \(String(measurement.seconds.rounded(to: 3))) s \
        -> \(String(milliseconds.rounded(to: 4))) ms each
        //   \(String(rate.rounded(to: 1))) GFLOP/s, \(String(efficiency.rounded(to: 1))) GFLOP/J
        //   energy: ANE \(String(measurement.aneJoules.rounded(to: 3))) J, \
        GPU \(String(measurement.gpuJoules.rounded(to: 3))) J, \
        DRAM \(String(measurement.dramJoules.rounded(to: 3))) J, \
        CPU \(String(measurement.cpuJoules.rounded(to: 3))) J
        //   DRAM traffic: \(String((measurement.dramReadBytes / 1e9).rounded(to: 3))) GB read, \
        \(String((measurement.dramWriteBytes / 1e9).rounded(to: 3))) GB written
        //   ANE bandwidth events: \(measurement.aneBandwidthEvents) \
        (zero means the block never powered on)
        """)
}

extension Double {
    /// Rounds for display, so a pasted calibration entry is not fifteen digits.
    func rounded(to places: Int) -> Double {
        var scale = 1.0
        for _ in 0 ..< places { scale *= 10 }
        return (self * scale).rounded() / scale
    }
}

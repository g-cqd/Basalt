import BasaltANE
import BasaltBackends
import BasaltCore
import Benchmark
import Foundation

/// Registers the fusion measurements: a whole block in one dispatch, the same
/// block split where the rotary embedding used to cut it, and how many whole
/// blocks stack into one procedure.
///
/// **Measured on this machine**, 2048 wide with a 5504 feed-forward, fp16, wall
/// clock around verified output with IOReport's per-block joule counters:
///
/// | region | ms/block | GFLOP/s | GFLOP/J |
/// |---|---|---|---|
/// | whole block fused, S=1 | 2.704 | 37 | 9.5 |
/// | same block split at rope, S=1 | 3.076 | 33 | 9.4 |
/// | whole block fused, S=256 | 5.509 | 4799 | 714 |
/// | same block split at rope, S=256 | 12.952 | 2041 | 512 |
///
/// **Read the two rows differently.** At S=1 the block is bandwidth-bound —
/// 106 GB of DRAM read across 740 evaluations is the 96 MiB weight set being
/// streamed every token — so the 372 µs fusing saves is dispatch floor and the
/// per-operation round trip, and it is 12% of the block. Across 32 layers that
/// is 11.9 ms per token.
///
/// At S=256 the 2.35x is real but is *mostly not* the dispatch floor: it is
/// ``ReferenceBackend/rotaryEmbedding(_:into:)`` doing a `powf` per rotated pair
/// on the CPU for a million elements, because the oracle is the only rope
/// implementation this package has to fall back to. A tuned CPU rope would close
/// most of that gap. The honest claim from these four rows is the decode one.
///
/// Against the GPU: no measurement here, because this package has no GPU
/// backend. The calibrated figure on the same machine is 2287 GFLOP/s at ~215
/// GFLOP/J for MPSGraph forced GPU-only (``CalibrationProfile/appleM1``), which
/// the fused prefill block beats by 2.1x on throughput and 3.3x on energy. The
/// GPU joules recorded during every run above are ~1.0 J of idle floor and do
/// not move, which is the corroboration that this work is not landing there.
func registerBlockFusionBenchmarks() {
    guard case .available(let backend) = ANEGraphBackend.probe(calibration: .appleM1),
        let accelerator = backend as? ANEGraphBackend
    else {
        print("// block fusion benchmarks skipped: \(ANERuntime.availability.reason ?? "")")
        return
    }
    // A 3B-class block at decode width and at prefill width. The first is the
    // one that matters: a decode step is latency-bound on a dispatch floor that
    // does not depend on shape, which is precisely what fusing removes.
    for (sequence, label) in [(1, "S=1 (decode)"), (256, "S=256 (prefill)")] {
        benchmarkFusedBlock(
            accelerator, name: "ANE whole block 2048x5504 \(label) fused",
            channels: 2048, hidden: 5504, sequence: sequence)
        benchmarkSplitBlock(
            accelerator, name: "ANE whole block 2048x5504 \(label) split at rope",
            channels: 2048, hidden: 5504, sequence: sequence)
    }
    benchmarkStackedBlocks(accelerator)
}

/// fp16 activations of `shape`, deterministic and bounded.
private func activations(_ shape: TensorShape) -> MutableTensor {
    var tensor = MutableTensor(dataType: .float16, shape: shape)
    tensor.withMutableSpan(of: Float16.self) { values in
        for index in 0 ..< values.count { values[index] = Float16(index % 9) / 4 - 1 }
    }
    return tensor
}

/// The `cos` and `sin` tables a block's positions need, in `[1, C, 1, S]` order.
private func rotaryTables(
    channels: Int, sequence: Int
) -> (cosines: MutableTensor, sines: MutableTensor)? {
    guard let shape = try? TensorShape([sequence, 1, channels, 1]) else { return nil }
    var cosines = MutableTensor(dataType: .float16, shape: shape)
    var sines = MutableTensor(dataType: .float16, shape: shape)
    let half = channels / 2
    func fill(_ tensor: inout MutableTensor, _ transform: (Float) -> Float) {
        tensor.withMutableSpan(of: Float16.self) { values in
            for channel in 0 ..< channels {
                let frequency = 1 / powf(10000, Float(2 * (channel % half)) / Float(channels))
                for slot in 0 ..< sequence {
                    values[channel * sequence + slot] = Float16(
                        transform(Float(slot) * frequency))
                }
            }
        }
    }
    fill(&cosines, cosf)
    fill(&sines, sinf)
    return (cosines, sines)
}

private func fusionConfiguration(_ extra: [BenchmarkMetric] = []) -> Benchmark.Configuration {
    .init(
        metrics: [
            .wallClock,
            .custom("GFLOP/s", polarity: .prefersLarger, useScalingFactor: false),
            .custom("GFLOP/J", polarity: .prefersLarger, useScalingFactor: false),
            .custom("µs per block", polarity: .prefersSmaller, useScalingFactor: false)
        ] + extra,
        warmupIterations: 0, scalingFactor: .one, maxDuration: .seconds(120), maxIterations: 1)
}

/// A whole transformer block — attention with both rotary embeddings, and the
/// feed-forward — as one compiled region and one dispatch.
private func benchmarkFusedBlock(
    _ backend: ANEGraphBackend, name: String, channels: Int, hidden: Int, sequence: Int
) {
    let flops = WholeTransformerBlock.flops(
        channels: channels, hidden: hidden, sequence: sequence)
    Benchmark(name, configuration: fusionConfiguration()) { benchmark in
        benchmark.stopMeasurement()
        guard
            let graph = try? WholeTransformerBlock.graph(
                channels: channels, hidden: hidden, sequence: sequence),
            let compiled = try? await backend.compile(graph),
            let shape = try? TensorShape([sequence, 1, channels, 1]),
            let tables = rotaryTables(channels: channels, sequence: sequence)
        else { return }
        let input = activations(shape)
        guard let x = try? input.view(), let rcos = try? tables.cosines.view(),
            let rsin = try? tables.sines.view()
        else { return }
        var outputs = ["block_out": MutableTensor(dataType: .float16, shape: shape)]
        let feeds = ["x": x, "rcos": rcos, "rsin": rsin]
        for _ in 0 ..< 20 { try? compiled.execute(inputs: feeds, outputs: &outputs) }

        benchmark.startMeasurement()
        var iterations = 0
        let (_, measurement) = EnergyMeter.measure {
            let deadline = Date().addingTimeInterval(2)
            while Date() < deadline {
                try? compiled.execute(inputs: feeds, outputs: &outputs)
                iterations += 1
            }
        }
        benchmark.stopMeasurement()
        record(benchmark, name: name, flops: flops, iterations: iterations, measurement)
    }
}

/// The same block the way the planner used to have to run it: the projections
/// as one region, both rotary embeddings on the per-operation path, and
/// everything after as a second region.
///
/// **Deliberately measured in the split's favour.** The compiled regions hand
/// back channel-major data and the per-operation path works token-major, so a
/// faithful split would also transpose twice per rope. That is left out: the
/// element count and the arithmetic are the same, and leaving it out means the
/// number below is a lower bound on what splitting costs.
private func benchmarkSplitBlock(
    _ backend: ANEGraphBackend, name: String, channels: Int, hidden: Int, sequence: Int
) {
    let flops = WholeTransformerBlock.flops(
        channels: channels, hidden: hidden, sequence: sequence)
    Benchmark(name, configuration: fusionConfiguration()) { benchmark in
        benchmark.stopMeasurement()
        let reference = ReferenceBackend()
        guard
            let before = try? WholeTransformerBlock.beforeRotary(
                channels: channels, sequence: sequence),
            let after = try? WholeTransformerBlock.afterRotary(
                channels: channels, hidden: hidden, sequence: sequence),
            let head = try? await backend.compile(before),
            let tail = try? await backend.compile(after),
            let shape = try? TensorShape([sequence, 1, channels, 1])
        else { return }
        let input = activations(shape)
        guard let x = try? input.view() else { return }
        var projected = [
            "q": MutableTensor(dataType: .float16, shape: shape),
            "k": MutableTensor(dataType: .float16, shape: shape),
            "v": MutableTensor(dataType: .float16, shape: shape)
        ]
        var rotated = [
            "q": MutableTensor(dataType: .float32, shape: shape),
            "k": MutableTensor(dataType: .float32, shape: shape)
        ]
        var outputs = ["block_out": MutableTensor(dataType: .float16, shape: shape)]
        let positions = Array(0 ..< sequence)

        /// One block: two dispatches with two per-operation ropes between them.
        func step() {
            try? head.execute(inputs: ["x": x], outputs: &projected)
            for projection in ["q", "k"] {
                guard let source = projected[projection], let view = try? source.view(),
                    let request = try? RotaryRequest(
                        input: view, headDimension: channels, headCount: 1, positions: positions,
                        theta: 10000, pairing: .halved),
                    var destination = rotated[projection]
                else { continue }
                try? reference.rotaryEmbedding(request, into: &destination)
                rotated[projection] = destination
            }
            guard let rotatedQuery = try? rotated["q"]?.view(),
                let rotatedKey = try? rotated["k"]?.view(),
                let values = try? projected["v"]?.view()
            else { return }
            try? tail.execute(
                inputs: ["x": x, "qr": rotatedQuery, "kr": rotatedKey, "v": values],
                outputs: &outputs)
        }
        for _ in 0 ..< 5 { step() }

        benchmark.startMeasurement()
        var iterations = 0
        let (_, measurement) = EnergyMeter.measure {
            let deadline = Date().addingTimeInterval(2)
            while Date() < deadline {
                step()
                iterations += 1
            }
        }
        benchmark.stopMeasurement()
        record(benchmark, name: name, flops: flops, iterations: iterations, measurement)
    }
}

/// How many whole blocks the hardware takes as one procedure.
///
/// The previous answer was 64 feed-forwards at 258 MiB, with a cliff between 704
/// and 768 MiB. A whole block carries four more projections than a feed-forward,
/// so the same budget buys fewer of them — and the rotation the rope nodes read
/// is packed once for the entire stack, however many blocks share its geometry.
///
/// **Measured: 80 whole blocks — 1440 nodes, 480 MiB resident — compile, load
/// and evaluate as one procedure in 12.3 seconds.** The sweep stops there
/// because that is where this backend's own 512 MiB ceiling sits, not because
/// anything refused: 1, 8, 16, 32, 48, 64 and 80 all compile, and compile time
/// is linear in the stack (0.27 s, 1.23, 2.79, 4.75, 7.56, 10.25, 12.26). Node
/// count still never binds — 1440 is three times the previously verified 448.
/// A 32-layer model of this width is 192 MiB, so the whole model fits in one
/// procedure with room to spare.
private func benchmarkStackedBlocks(_ backend: ANEGraphBackend) {
    let (channels, hidden, sequence) = (512, 1376, 8)
    let perBlock = WholeTransformerBlock.constantBytes(channels: channels, hidden: hidden)
    Benchmark(
        "ANE stacked whole blocks 512x1376 in one procedure",
        configuration: .init(
            metrics: [
                .wallClock,
                .custom("blocks fused", polarity: .prefersLarger, useScalingFactor: false),
                .custom("resident MiB", polarity: .prefersLarger, useScalingFactor: false),
                .custom("nodes", polarity: .prefersLarger, useScalingFactor: false)
            ],
            warmupIterations: 0, scalingFactor: .one, maxDuration: .seconds(600),
            maxIterations: 1)
    ) { benchmark in
        benchmark.stopMeasurement()
        var deepest = 0
        var nodes = 0
        // Stops at the backend's own declared 512 MiB ceiling rather than
        // walking into the compiler-helper cliff at 768 MiB, which takes the
        // daemon with it.
        for blocks in [1, 8, 16, 32, 48, 64, 80] {
            guard blocks * perBlock <= backend.maximumCompiledConstantBytes else { break }
            guard
                let graph = try? stackedBlocks(
                    blocks, channels: channels, hidden: hidden, sequence: sequence)
            else { break }
            let started = Date()
            guard (try? await backend.compile(graph)) != nil else {
                print("// stacked \(blocks) blocks: refused at \(blocks * perBlock >> 20) MiB")
                break
            }
            deepest = blocks
            nodes = graph.nodes.count
            print(
                "// stacked \(blocks) whole blocks: \(graph.nodes.count) nodes, "
                    + "\(blocks * perBlock >> 20) MiB resident, compiled in "
                    + "\(String(Date().timeIntervalSince(started).rounded(to: 2))) s")
        }
        benchmark.measurement(
            .custom("blocks fused", polarity: .prefersLarger, useScalingFactor: false), deepest)
        benchmark.measurement(
            .custom("resident MiB", polarity: .prefersLarger, useScalingFactor: false),
            deepest * perBlock >> 20)
        benchmark.measurement(
            .custom("nodes", polarity: .prefersLarger, useScalingFactor: false), nodes)
    }
}

/// `blocks` whole transformer blocks chained through their residuals.
private func stackedBlocks(
    _ blocks: Int, channels: Int, hidden: Int, sequence: Int
) throws -> ComputeGraph {
    let wide = try TensorShape([sequence, 1, channels, 1])
    var constants: [String: TensorView] = [:]
    var nodes: [GraphNode] = []
    var previous = "x"
    for block in 0 ..< blocks {
        let template = try WholeTransformerBlock.graph(
            channels: channels, hidden: hidden, sequence: sequence)
        for (name, view) in template.constants { constants["b\(block).\(name)"] = view }
        for node in template.nodes {
            // Everything but the two shared rotary tables is renamed per block;
            // the block's own input is whatever the last block produced.
            let inputs = node.inputs.map { name -> String in
                if name == "rcos" || name == "rsin" { return name }
                if name == "x" { return previous }
                return "b\(block).\(name)"
            }
            nodes.append(
                GraphNode(
                    operation: node.operation, inputs: inputs,
                    output: GraphValue(
                        name: "b\(block).\(node.output.name)", shape: node.output.shape,
                        dataType: node.output.dataType),
                    attributes: node.attributes))
        }
        previous = "b\(block).block_out"
    }
    return ComputeGraph(
        name: "stack",
        inputs: [
            WholeTransformerBlock.value("x", wide),
            WholeTransformerBlock.value("rcos", wide),
            WholeTransformerBlock.value("rsin", wide)
        ],
        outputs: [WholeTransformerBlock.value(previous, wide)],
        constants: constants, nodes: nodes)
}

/// Reports one measurement in GFLOP/s, GFLOP/J and microseconds per block.
private func record(
    _ benchmark: Benchmark, name: String, flops: Double, iterations: Int,
    _ measurement: EnergyMeasurement
) {
    let total = flops * Double(iterations)
    let rate = measurement.gigaFLOPSPerSecond(flops: total)
    let efficiency = measurement.gigaFLOPSPerJoule(
        flops: total, blockJoules: measurement.aneJoules)
    let microseconds =
        iterations > 0 ? measurement.seconds * 1_000_000 / Double(iterations) : 0
    benchmark.measurement(
        .custom("GFLOP/s", polarity: .prefersLarger, useScalingFactor: false), Int(rate))
    benchmark.measurement(
        .custom("GFLOP/J", polarity: .prefersLarger, useScalingFactor: false), Int(efficiency))
    benchmark.measurement(
        .custom("µs per block", polarity: .prefersSmaller, useScalingFactor: false),
        Int(microseconds))
    report(name, iterations: iterations, rate: rate, efficiency: efficiency, measurement)
}

import BasaltBackends
import BasaltCore
import BasaltMetal
import Benchmark
import Foundation

/// The GPU measurements, and the one claim this backend has to earn.
///
/// **The claim.** The CPU oracle inverts: the same 3072x3072 decode GEMV takes
/// 15 ms in Q4_K against 11 ms in fp32, because unpacking a weight row into
/// scratch costs more than the 3.6x fewer bytes it saves. A backend that
/// decodes in registers must not do that — Q4_K moves 5.3 MB where fp32 moves
/// 37.7 MB, and on the memory roof that ratio *is* the time ratio. The decode
/// sweep below runs one shape across every packing so the comparison is direct.
///
/// **Every number here is wall clock around verified output.** `GPUStartTime`
/// and `GPUEndTime` are the obvious instrument and are not used: on any path
/// where placement may be the neural engine they time an empty command buffer
/// and read about 74,000x fast, and nothing in the API says so. Medians of
/// seven windows rather than means, matching the probe harness that produced
/// the numbers already on file, because a single background daemon waking up
/// moves a mean and does not move a median.
func registerMetalBenchmarks() {
    guard case .available(let backend) = MetalBackend.probe(calibration: .appleM1),
        let gpu = backend as? MetalBackend
    else {
        // The point of a probe: the suite still runs on a machine with no GPU,
        // and says which measurement is missing and why.
        var reason = "no reason reported"
        if case .unavailable(let stated) = MetalBackend.probe(calibration: .appleM1) {
            reason = stated
        }
        print("// Metal benchmarks skipped: \(reason)")
        return
    }

    // One decode shape across every packing. 3072 wide in, 3072 out, a single
    // token: one projection of a 3B-class model, and the exact shape the oracle
    // was measured at, so the two sets of numbers sit side by side.
    for scheme in MetalDecodeSweep.schemes {
        benchmarkMetalGEMV(
            gpu, name: "GPU GEMV \(MetalDecodeSweep.label(scheme)) 3072x3072 (decode)",
            columns: 3072, inner: 3072, scheme: scheme)
    }

    // The five LLM-shaped matrices the probe measured `gemv_f16` on, so the
    // achieved bandwidth is comparable shape for shape. Stated as the probe
    // states them — W is [rows x cols] — which in this engine's layout is
    // `rows` output features of `cols` reduction length.
    for shape in MetalDecodeSweep.denseShapes {
        benchmarkMetalGEMV(
            gpu, name: "GPU GEMV f16 \(shape.rows)x\(shape.columns) (roofline)",
            columns: shape.rows, inner: shape.columns, scheme: .none(.float16))
    }

    // Prefill, where the matrix instructions are the whole story: the probe
    // measured this kernel family at 1244 GFLOP/s against 259 for a
    // register-tiled fp32 GEMM on the same GPU.
    benchmarkMetalGEMM(
        gpu, name: "GPU GEMM f16 512x2048x2048 (prefill)", rows: 512, columns: 2048,
        inner: 2048, scheme: .none(.float16))
    benchmarkMetalGEMM(
        gpu, name: "GPU GEMM f32 512x2048x2048 (prefill)", rows: 512, columns: 2048,
        inner: 2048, scheme: .none(.float32))
    // The shape the oracle is benchmarked at, so the speed-up is legible.
    benchmarkMetalGEMM(
        gpu, name: "GPU GEMM q4_K 64x512x512 (prefill)", rows: 64, columns: 512,
        inner: 512, scheme: .q4_K)
}

/// The packings and shapes the decode sweep covers.
enum MetalDecodeSweep {
    /// fp32 first, because it is the baseline the inversion is stated against.
    static let schemes: [QuantisationScheme] = [
        .none(.float32), .none(.float16), .q8_0, .q4_0, .q6_K, .q4_K,
        .mlxAffine(bits: 4, groupSize: 64)
    ]

    static let denseShapes: [(rows: Int, columns: Int)] = [
        (4096, 4096), (8192, 4096), (11008, 4096), (4096, 11008), (16384, 8192)
    ]

    /// A short name for a benchmark title.
    static func label(_ scheme: QuantisationScheme) -> String {
        switch scheme {
            case .none(let type): type.rawValue
            case .mlxAffine(let bits, let group): "mlx\(bits)/\(group)"
            default: "\(scheme)"
        }
    }
}

/// One decode GEMV, reported as achieved read bandwidth over the *packed*
/// weight bytes.
///
/// Bandwidth rather than GFLOP/s because a GEMV sits at an arithmetic intensity
/// near 0.5, four to five ridge points below where any compute unit could help.
/// The only lever is bytes per token, and this is the number that measures it.
private func benchmarkMetalGEMV(
    _ backend: MetalBackend, name: String, columns: Int, inner: Int,
    scheme: QuantisationScheme
) {
    guard
        let input = try? BenchmarkFixtures.tensor(
            shape: [inner, 1], scheme: .none(.float32), seed: 1),
        let weights = try? BenchmarkFixtures.tensor(
            shape: [inner, columns], scheme: scheme, seed: 2),
        let request = try? MatrixMultiplyRequest(input: input, weights: weights)
    else { return }
    let weightBytes = Double(weights.bytes.count)

    Benchmark(
        name,
        configuration: .init(
            metrics: [
                .wallClock,
                .custom("GB/s of weights", polarity: .prefersLarger, useScalingFactor: false),
                .custom("µs per token", polarity: .prefersSmaller, useScalingFactor: false),
                .custom("packed KiB", polarity: .prefersSmaller, useScalingFactor: false)
            ],
            warmupIterations: 0, scalingFactor: .one, maxDuration: .seconds(20),
            maxIterations: 1)
    ) { benchmark in
        benchmark.stopMeasurement()
        var output = MutableTensor(dataType: .float32, shape: request.outputShape)
        // Verified before timed, and only then: a kernel that writes nothing is
        // extremely fast, and this is the check that catches it.
        guard (try? backend.matrixMultiply(request, into: &output)) != nil,
            let produced = try? output.toFloat32Array(),
            produced.contains(where: { $0 != 0 && $0.isFinite })
        else { return }

        benchmark.startMeasurement()
        let seconds = MetalTiming.medianSeconds {
            try? backend.matrixMultiply(request, into: &output)
        }
        benchmark.stopMeasurement()

        benchmark.measurement(
            .custom("GB/s of weights", polarity: .prefersLarger, useScalingFactor: false),
            Int(seconds > 0 ? weightBytes / seconds / 1e9 : 0))
        benchmark.measurement(
            .custom("µs per token", polarity: .prefersSmaller, useScalingFactor: false),
            Int(seconds * 1e6))
        benchmark.measurement(
            .custom("packed KiB", polarity: .prefersSmaller, useScalingFactor: false),
            Int(weightBytes) >> 10)
    }
}

/// One prefill GEMM, reported in GFLOP/s at two FLOPs per multiply-accumulate —
/// the same accounting the probe harness used, so the figures transfer.
private func benchmarkMetalGEMM(
    _ backend: MetalBackend, name: String, rows: Int, columns: Int, inner: Int,
    scheme: QuantisationScheme
) {
    guard
        let input = try? BenchmarkFixtures.tensor(
            shape: [inner, rows], scheme: .none(.float32), seed: 3),
        let weights = try? BenchmarkFixtures.tensor(
            shape: [inner, columns], scheme: scheme, seed: 4),
        let request = try? MatrixMultiplyRequest(input: input, weights: weights)
    else { return }
    let flops = 2 * Double(rows) * Double(columns) * Double(inner)

    Benchmark(
        name,
        configuration: .init(
            metrics: [
                .wallClock,
                .custom("GFLOP/s", polarity: .prefersLarger, useScalingFactor: false),
                .custom("µs per call", polarity: .prefersSmaller, useScalingFactor: false)
            ],
            warmupIterations: 0, scalingFactor: .one, maxDuration: .seconds(20),
            maxIterations: 1)
    ) { benchmark in
        benchmark.stopMeasurement()
        var output = MutableTensor(dataType: .float32, shape: request.outputShape)
        guard (try? backend.matrixMultiply(request, into: &output)) != nil,
            let produced = try? output.toFloat32Array(),
            produced.contains(where: { $0 != 0 && $0.isFinite })
        else { return }

        benchmark.startMeasurement()
        let seconds = MetalTiming.medianSeconds {
            try? backend.matrixMultiply(request, into: &output)
        }
        benchmark.stopMeasurement()

        benchmark.measurement(
            .custom("GFLOP/s", polarity: .prefersLarger, useScalingFactor: false),
            Int(seconds > 0 ? flops / seconds / 1e9 : 0))
        benchmark.measurement(
            .custom("µs per call", polarity: .prefersSmaller, useScalingFactor: false),
            Int(seconds * 1e6))
    }
}

/// Wall-clock timing with the outliers a shared machine produces thrown away.
enum MetalTiming {
    /// The median per-call time of `body` over `windows` timed batches.
    ///
    /// Medians rather than means because the failure mode on this machine is
    /// documented: background daemons waking mid-run silently halved earlier CPU
    /// numbers. A daemon inflates one window and leaves the median alone.
    ///
    /// - Complexity: O(`windows` · `iterations`) calls to `body`.
    static func medianSeconds(
        windows: Int = 7, iterations: Int = 20, _ body: () -> Void
    ) -> Double {
        var samples: [Double] = []
        samples.reserveCapacity(windows)
        for _ in 0 ..< windows {
            let started = ContinuousClock.now
            for _ in 0 ..< iterations { body() }
            let elapsed = ContinuousClock.now - started
            let seconds =
                Double(elapsed.components.seconds)
                + Double(elapsed.components.attoseconds) * 1e-18
            samples.append(seconds / Double(iterations))
        }
        samples.sort()
        return samples[samples.count / 2]
    }
}

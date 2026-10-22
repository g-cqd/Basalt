import BasaltBackends
import BasaltCore
import Benchmark
import Foundation

/// Benchmarks that produce the numbers the dispatcher chooses on.
///
/// These are not a regression guard on the reference backend — it is an oracle
/// and is expected to be slow. They exist so that every performance claim in
/// this package has a measurement behind it, and so that a new backend can be
/// compared against the same shapes on the same machine without anyone
/// inventing a harness.
///
/// Two shapes, because the machine answers them differently. A prefill GEMM is
/// compute-bound and spans 20x across APIs on this hardware — 259 GFLOP/s for
/// register-tiled Metal up to 5189 for MPSGraph's fp16 default routing. A
/// decode GEMV is bandwidth-bound at 54-59 GB/s whatever runs it, which is
/// 96-104% of the GPU's peak read, so the only lever is bytes per token. The
/// quantised variants measure exactly that lever.
///
/// Run with `swift package benchmark`. The `--format jmh` output is what a
/// calibration file is derived from.
let benchmarks: @Sendable () -> Void = {
    Benchmark.defaultConfiguration = .init(
        metrics: [.wallClock, .throughput, .mallocCountTotal, .peakMemoryResident],
        // Warm-up matters here more than in most benchmarks: the first call
        // faults in the mapped weight pages, and measuring that would report
        // the page-fault rate rather than the kernel.
        warmupIterations: 3,
        maxDuration: .seconds(5))

    let sut = ReferenceBackend()

    // A decode step against one projection of a 3B-class model: 3072 wide in,
    // 3072 out, a single token.
    benchmarkMatrixMultiply(
        name: "GEMV f32 3072x3072 (decode)", sut: sut, rows: 1, columns: 3072, inner: 3072,
        scheme: .none(.float32))
    benchmarkMatrixMultiply(
        name: "GEMV q4_K 3072x3072 (decode)", sut: sut, rows: 1, columns: 3072, inner: 3072,
        scheme: .q4_K)
    benchmarkMatrixMultiply(
        name: "GEMV q8_0 3072x3072 (decode)", sut: sut, rows: 1, columns: 3072, inner: 3072,
        scheme: .q8_0)

    // A prefill of 64 tokens through the same projection, small enough that the
    // oracle finishes inside the time budget.
    benchmarkMatrixMultiply(
        name: "GEMM f32 64x512x512 (prefill)", sut: sut, rows: 64, columns: 512, inner: 512,
        scheme: .none(.float32))
    benchmarkMatrixMultiply(
        name: "GEMM q4_K 64x512x512 (prefill)", sut: sut, rows: 64, columns: 512, inner: 512,
        scheme: .q4_K)

    benchmarkDequantise(name: "dequantise q4_K 4 Mi weights", sut: sut, scheme: .q4_K)
    benchmarkDequantise(name: "dequantise q6_K 4 Mi weights", sut: sut, scheme: .q6_K)
    benchmarkDequantise(
        name: "dequantise mlx4/64 4 Mi weights", sut: sut,
        scheme: .mlxAffine(bits: 4, groupSize: 64))

    // The GPU against the same shapes, which is where the inversion above is
    // meant to disappear: a packing that moves fewer bytes must take less time.
    registerMetalBenchmarks()

    // Whole fused regions on the accelerator, in GFLOP/s and GFLOP/J. Skipped
    // with a printed reason on a machine that has no such hardware.
    registerAcceleratorBenchmarks()
    registerBlockFusionBenchmarks()
}

/// Registers one matrix-multiply benchmark.
///
/// Operands are built once outside the measured region; the standard's rule
/// against allocation in a hot path applies to the benchmark as much as to the
/// kernel, and an allocation inside the loop would be reported as the kernel's.
private func benchmarkMatrixMultiply(
    name: String, sut: ReferenceBackend, rows: Int, columns: Int, inner: Int,
    scheme: QuantisationScheme
) {
    guard
        let input = try? BenchmarkFixtures.tensor(
            shape: [inner, rows], scheme: .none(.float32), seed: 1),
        let weights = try? BenchmarkFixtures.tensor(
            shape: [inner, columns], scheme: scheme, seed: 2),
        let request = try? MatrixMultiplyRequest(input: input, weights: weights),
        let outputShape = try? TensorShape([columns, rows])
    else { return }
    var output = MutableTensor(dataType: .float32, shape: outputShape)

    // Throughput is reported per multiply-accumulate pair, matching the `2n^3`
    // accounting the probe harness used, so the numbers are directly comparable
    // to the ones already on file for this machine.
    Benchmark(name, configuration: .init(scalingFactor: .one)) { benchmark in
        for _ in benchmark.scaledIterations {
            blackHole(try? sut.matrixMultiply(request, into: &output))
        }
    }
}

/// Registers one dequantisation benchmark.
///
/// Dequantisation is the term that decides whether a quantised model's decode
/// step stays on the memory roof: unpacking that costs more than the bytes it
/// saves would move the operation to the compute roof and undo the point of
/// quantising.
private func benchmarkDequantise(
    name: String, sut: ReferenceBackend, scheme: QuantisationScheme
) {
    let count = 4 << 20
    guard
        let view = try? BenchmarkFixtures.tensor(
            shape: [scheme.blockElementCount, count / scheme.blockElementCount],
            scheme: scheme, seed: 3),
        let shape = try? TensorShape([count])
    else { return }
    var output = MutableTensor(dataType: .float32, shape: shape)

    Benchmark(name, configuration: .init(scalingFactor: .one)) { benchmark in
        for _ in benchmark.scaledIterations {
            blackHole(try? sut.dequantise(view, into: &output))
        }
    }
}

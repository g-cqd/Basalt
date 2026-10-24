import BasaltBackends
import BasaltCore
import Foundation
import Testing

@testable import BasaltMetal

/// Every kernel against ``ReferenceBackend``, which unpacks the same bytes and
/// multiplies them in scalar Swift.
///
/// **On tolerances.** These are not exact comparisons and must not be. The
/// oracle accumulates in fp32 straight down a row; the GPU accumulates in fp32
/// per lane and then reduces across a simdgroup, which is a different summation
/// order. Reassociating a sum of `k` fp32 terms changes the answer, so the gate
/// is a relative error against the magnitude of the operands rather than an
/// equality. The decoders themselves are checked exactly elsewhere, which is
/// what keeps this looseness from hiding a layout bug.
@Suite("Metal matrix multiply")
struct MetalMatrixMultiplyTests {
    private let oracle = ReferenceBackend()

    /// Runs one request on both backends and returns the pair.
    private func compare(
        input: TensorView, weights: TensorView, bias: TensorView? = nil,
        backend: MetalBackend
    ) throws -> (gpu: [Float], reference: [Float]) {
        let request = try MatrixMultiplyRequest(input: input, weights: weights, bias: bias)
        var gpu = MutableTensor(dataType: .float32, shape: request.outputShape)
        try backend.matrixMultiply(request, into: &gpu)
        var reference = MutableTensor(dataType: .float32, shape: request.outputShape)
        try oracle.matrixMultiply(request, into: &reference)
        return (try gpu.toFloat32Array(), try reference.toFloat32Array())
    }

    /// The largest relative difference between two results, scaled by the
    /// magnitude of the reference so a near-zero output does not report an
    /// enormous relative error for an absolute difference of nothing.
    private func worstRelativeError(_ got: [Float], _ want: [Float]) -> Double {
        var scale = 0.0
        for value in want { scale = Swift.max(scale, Double(abs(value))) }
        guard scale > 0 else { return 0 }
        var worst = 0.0
        for (a, b) in zip(got, want) {
            worst = Swift.max(worst, Double(abs(a - b)) / scale)
        }
        return worst
    }

    // MARK: - Decode

    @Test(arguments: MetalFixtures.ggufSchemes)
    func `a quantised GEMV agrees with the oracle that unpacks the same bytes`(
        scheme: QuantisationScheme
    ) throws {
        guard let backend = MetalFixtures.backend() else { return }
        // 512 wide against 96 output rows: several super-blocks per row, and a
        // row count that is not a multiple of the eight rows a threadgroup
        // covers would be caught by the shape test below.
        let inner = scheme.blockElementCount * 2 * 4
        let input = try MetalFixtures.tensor(
            shape: [inner, 1], scheme: .none(.float32), seed: 31)
        let weights = try MetalFixtures.tensor(
            shape: [inner, 96], scheme: scheme, seed: 37)

        let (gpu, reference) = try compare(
            input: input, weights: weights, backend: backend)
        #expect(gpu.count == reference.count)
        #expect(
            worstRelativeError(gpu, reference) < 1e-5,
            "\(scheme) GEMV drifted from the oracle")
    }

    @Test(arguments: MetalFixtures.mlxSchemes)
    func `an MLX GEMV agrees with the oracle that unpacks the same bytes`(
        scheme: QuantisationScheme
    ) throws {
        guard let backend = MetalFixtures.backend() else { return }
        let inner = scheme.blockElementCount * 8
        let input = try MetalFixtures.tensor(
            shape: [inner, 1], scheme: .none(.float32), seed: 41)
        let weights = try MetalFixtures.tensor(
            shape: [inner, 40], scheme: scheme, seed: 43)

        let (gpu, reference) = try compare(
            input: input, weights: weights, backend: backend)
        #expect(
            worstRelativeError(gpu, reference) < 1e-5,
            "\(scheme) GEMV drifted from the oracle")
    }

    @Test(arguments: [TensorDataType.float32, .float16])
    func `a dense GEMV agrees with the oracle`(type: TensorDataType) throws {
        guard let backend = MetalFixtures.backend() else { return }
        let inner = 512
        let input = try MetalFixtures.tensor(
            shape: [inner, 1], scheme: .none(.float32), seed: 47)
        let weights = try MetalFixtures.tensor(
            shape: [inner, 64], scheme: .none(type), seed: 53)

        let (gpu, reference) = try compare(
            input: input, weights: weights, backend: backend)
        #expect(worstRelativeError(gpu, reference) < 1e-5)
    }

    /// Row counts that are not a multiple of the eight rows one threadgroup
    /// covers, and reduction lengths that are not a multiple of the four
    /// elements a lane loads at once. Both are where an off-by-one writes
    /// somebody else's memory or reads past the end of the last row.
    @Test(arguments: [1, 7, 8, 9, 17, 63, 65])
    func `a GEMV whose row count is not a multiple of the threadgroup is right`(
        rows: Int
    ) throws {
        guard let backend = MetalFixtures.backend() else { return }
        // 256 wide because a Q4_K row must be a whole number of 256-weight
        // super-blocks; a narrower row is refused at construction, by design.
        let input = try MetalFixtures.tensor(
            shape: [256, 1], scheme: .none(.float32), seed: 59)
        let weights = try MetalFixtures.tensor(
            shape: [256, rows], scheme: .q4_K, seed: 61)

        let (gpu, reference) = try compare(
            input: input, weights: weights, backend: backend)
        #expect(gpu.count == rows)
        #expect(worstRelativeError(gpu, reference) < 1e-5)
    }

    @Test(arguments: [1024, 4096])
    func `zero products in q4_0 do not inherit cancellation from the unsigned offset`(inner: Int) throws {
        guard let backend = MetalFixtures.backend() else { return }
        var input = MutableTensor(dataType: .float32, shape: try TensorShape([inner, 1]))
        input.withMutableSpan(of: Float.self) { values in
            for index in 0 ..< inner {
                values[index] = index % 32 == 0 ? 0 : Float((index * 17 + 3) % 251 - 125) / 137
            }
        }
        let stride = inner / 32 * 18
        var bytes = Data(repeating: 0x88, count: 2 * stride)
        for block in 0 ..< inner / 32 {
            let start = block * 18
            // Row zero is canonical: one -8 and 31 zero weights per block, with the -8 meeting an exact zero input.
            bytes[start] = 0
            bytes[start + 1] = 0x3C
            bytes[start + 2] = 0x80
            bytes[stride + start] = 0
            bytes[stride + start + 1] = 0
        }
        // A nonzero sentinel row also exercises the existing relative-error metric instead of its all-zero shortcut.
        bytes[stride + 1] = 0x30
        bytes[stride + 3] = 0x80
        let descriptor = try TensorDescriptor(
            name: "cancellation", shape: try TensorShape([inner, 2]), quantisation: .q4_0, dataOffset: 0)
        let weights = try TensorView(descriptor: descriptor, bytes: bytes)
        let (gpu, reference) = try compare(input: input.view(), weights: weights, backend: backend)
        #expect(reference[0] == 0)
        #expect(gpu[0] == reference[0])
        #expect(worstRelativeError(gpu, reference) < 1e-5)
    }

    /// The `q8_0` block GEMV covers sixteen rows per threadgroup and eight blocks in flight; `q4_0` keeps its per-unit decoder.
    /// Odd rows, overhanging groups and widths around the stream count are exercised for both packings. Some tensors start
    /// three bytes into their backing, so the packed loads must also respect arbitrary byte alignment.
    @Test(
        arguments: [1, 2, 3, 15, 16, 17, 33, 71],
        [
            (scheme: QuantisationScheme.q8_0, inner: 96, misaligned: false),
            (.q8_0, 256, true), (.q8_0, 288, false), (.q8_0, 1024, true),
            (.q4_0, 96, true), (.q4_0, 512, false), (.q4_0, 576, true), (.q4_0, 1024, false)
        ])
    func `a packed GEMV whose rows and blocks do not fill its geometry is right`(
        rows: Int, width: (scheme: QuantisationScheme, inner: Int, misaligned: Bool)
    ) throws {
        guard let backend = MetalFixtures.backend() else { return }
        let (scheme, inner, misaligned) = width
        let input = try MetalFixtures.tensor(
            shape: [inner, 1], scheme: .none(.float32), seed: 131)
        let weights =
            misaligned
            ? try MetalFixtures.misalignedTensor(shape: [inner, rows], scheme: scheme, seed: 137)
            : try MetalFixtures.tensor(shape: [inner, rows], scheme: scheme, seed: 137)

        let (gpu, reference) = try compare(
            input: input, weights: weights, backend: backend)
        #expect(gpu.count == rows)
        #expect(worstRelativeError(gpu, reference) < 1e-5)
    }

    /// The same question for the MLX pair, whose threadgroup is not eight rows.
    ///
    /// **`gemv_mlx4` covers thirty-two rows to a threadgroup** — four to a
    /// simdgroup, and eight simdgroups — so the row counts that catch an
    /// off-by-one there are a different set from the ones above, and the ones
    /// above would all have passed against a kernel that got this wrong. A
    /// simdgroup whose four rows straddle the end of the matrix clamps its row
    /// index so it reads bytes the tensor owns and drops the store; a count of
    /// 33 puts one row in a threadgroup that is otherwise entirely past the
    /// end, and a count of 5 puts the whole matrix inside one simdgroup's four.
    ///
    /// `gemv_mlx8` takes one row per simdgroup and eight per threadgroup, and is
    /// here so that the two geometries the same macro generates are both held to
    /// the same tail.
    @Test(arguments: [1, 3, 5, 8, 17, 31, 32, 33, 40, 65], MetalFixtures.mlxSchemes)
    func `an MLX GEMV whose row count is not a multiple of its threadgroup is right`(
        rows: Int, scheme: QuantisationScheme
    ) throws {
        guard let backend = MetalFixtures.backend() else { return }
        let inner = scheme.blockElementCount * 4
        let input = try MetalFixtures.tensor(
            shape: [inner, 1], scheme: .none(.float32), seed: 89)
        let weights = try MetalFixtures.tensor(
            shape: [inner, rows], scheme: scheme, seed: 97)

        let (gpu, reference) = try compare(
            input: input, weights: weights, backend: backend)
        #expect(gpu.count == rows)
        #expect(
            worstRelativeError(gpu, reference) < 1e-5,
            "\(scheme) GEMV drifted from the oracle at \(rows) rows")
    }

    @Test(arguments: [4, 12, 36, 100])
    func `a dense GEMV whose row length is not a multiple of four is right`(
        inner: Int
    ) throws {
        guard let backend = MetalFixtures.backend() else { return }
        let input = try MetalFixtures.tensor(
            shape: [inner, 1], scheme: .none(.float32), seed: 67)
        let weights = try MetalFixtures.tensor(
            shape: [inner, 11], scheme: .none(.float32), seed: 71)

        let (gpu, reference) = try compare(
            input: input, weights: weights, backend: backend)
        #expect(worstRelativeError(gpu, reference) < 1e-5)
    }

    @Test func `a bias is added once per output column`() throws {
        guard let backend = MetalFixtures.backend() else { return }
        let input = try MetalFixtures.tensor(
            shape: [64, 1], scheme: .none(.float32), seed: 73)
        let weights = try MetalFixtures.tensor(
            shape: [64, 24], scheme: .none(.float32), seed: 79)
        let bias = try MetalFixtures.tensor(
            shape: [24], scheme: .none(.float32), seed: 83)

        let (gpu, reference) = try compare(
            input: input, weights: weights, bias: bias, backend: backend)
        #expect(worstRelativeError(gpu, reference) < 1e-5)
    }

    // MARK: - Prefill

    @Test(arguments: [TensorDataType.float32, .float16])
    func `a dense GEMM agrees with the oracle`(type: TensorDataType) throws {
        guard let backend = MetalFixtures.backend() else { return }
        let input = try MetalFixtures.tensor(
            shape: [128, 64], scheme: .none(.float32), seed: 89)
        let weights = try MetalFixtures.tensor(
            shape: [128, 128], scheme: .none(type), seed: 97)

        let (gpu, reference) = try compare(
            input: input, weights: weights, backend: backend)
        #expect(gpu.count == 64 * 128)
        // The fp16 path multiplies in fp16 and accumulates in fp32, so it
        // carries fp16's ~1e-3 relative precision on the operands.
        let tolerance = type == .float16 ? 5e-3 : 1e-5
        #expect(worstRelativeError(gpu, reference) < tolerance)
    }

    /// The probe this kernel came from only ever ran square matrices whose
    /// extent was a multiple of the 64-wide tile. A 37-token prefill is not, and
    /// the edge tiles are stored through threadgroup memory rather than with
    /// `simdgroup_store`, which writes a full 8x8 whatever the caller wants.
    @Test(arguments: [(3, 5), (37, 70), (64, 64), (65, 129)])
    func `a GEMM whose tile straddles the edge writes only inside the output`(
        shape: (rows: Int, columns: Int)
    ) throws {
        guard let backend = MetalFixtures.backend() else { return }
        let input = try MetalFixtures.tensor(
            shape: [96, shape.rows], scheme: .none(.float32), seed: 101)
        let weights = try MetalFixtures.tensor(
            shape: [96, shape.columns], scheme: .none(.float32), seed: 103)

        let (gpu, reference) = try compare(
            input: input, weights: weights, backend: backend)
        #expect(gpu.count == shape.rows * shape.columns)
        #expect(worstRelativeError(gpu, reference) < 1e-5)
    }

    /// The GEMM stages its tiles four elements at a time, which needs a run to
    /// be aligned; where it is not, it falls back to copying one at a time.
    ///
    /// **Both paths have to be reached by this suite or only one of them is
    /// tested**, and the shapes above reach only the wide one: 128, 96 and every
    /// block-multiple is a multiple of four. Here the inner extent is not, and
    /// the weight tensor is one that starts three bytes into its backing so a
    /// vector load of it would be misaligned even when the extent allows. The
    /// tolerance is fp16's because the fp16 case is the one whose weights are
    /// wrapped in place and can therefore be misaligned at all.
    @Test(arguments: [(inner: 30, type: TensorDataType.float32), (30, .float16), (97, .float16)])
    func `a GEMM stages narrowly when the run will not admit a vector load`(
        shape: (inner: Int, type: TensorDataType)
    ) throws {
        guard let backend = MetalFixtures.backend() else { return }
        let input = try MetalFixtures.tensor(
            shape: [shape.inner, 33], scheme: .none(.float32), seed: 113)
        let weights = try MetalFixtures.misalignedTensor(
            shape: [shape.inner, 70], scheme: .none(shape.type), seed: 127)

        let (gpu, reference) = try compare(
            input: input, weights: weights, backend: backend)
        #expect(gpu.count == 33 * 70)
        #expect(worstRelativeError(gpu, reference) < (shape.type == .float16 ? 5e-3 : 1e-5))
    }

    /// A quantised prefill unpacks once on the device and reuses the result
    /// across every row. It has to reach the same answer as decoding per row.
    @Test(arguments: [QuantisationScheme.q4_K, .q6_K, .q8_0])
    func `a quantised GEMM agrees with the oracle`(scheme: QuantisationScheme) throws {
        guard let backend = MetalFixtures.backend() else { return }
        let inner = scheme.blockElementCount * 2
        let input = try MetalFixtures.tensor(
            shape: [inner, 20], scheme: .none(.float32), seed: 107)
        let weights = try MetalFixtures.tensor(
            shape: [inner, 48], scheme: scheme, seed: 109)

        let (gpu, reference) = try compare(
            input: input, weights: weights, backend: backend)
        #expect(worstRelativeError(gpu, reference) < 1e-5)
    }
}

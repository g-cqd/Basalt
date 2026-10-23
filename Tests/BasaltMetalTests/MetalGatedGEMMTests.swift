import BasaltCore
import Foundation
import Metal
import Testing

@testable import BasaltMetal

/// The tiled GEMM's gated epilogue, dispatched by name.
///
/// **Tested here rather than only through a compiled region**, because a region
/// compares logits and a logit comparison cannot say *which* of the tile, the
/// staging and the epilogue was wrong. This dispatches the kernel directly
/// against operands whose product is exactly representable and asserts the
/// answer element by element, at four geometries: a tile that lies wholly inside
/// the output, one that straddles both edges, one that straddles only the
/// column edge, and the unchecked twin the host reaches when neither edge
/// exists.
///
/// The claim under test is the one the fold rests on — that
/// `act(g) · (W · x)` computed in the epilogue equals `act(g)` times the value
/// the ungated kernel stores, **bit for bit**. So the reference is not a scalar
/// re-derivation of the matrix product but the ungated kernel's own output,
/// multiplied on the host.
@Suite("Metal gated GEMM epilogue")
struct MetalGatedGEMMTests {
    /// One dispatch of a mixed-precision GEMM, gated or not.
    ///
    /// `gate`: the values the epilogue scales the accumulator by, or
    /// `nil` to dispatch the ungated twin and bind no buffer 5.
    /// - Complexity: O(*m* · *n* · *k*) on the device.
    private func run(
        _ kernel: MetalKernel, backend: MetalBackend, a: [Float], w: [Float16],
        rows: Int, columns: Int, inner: Int, gate: [Float]?
    ) throws -> [Float] {
        let context = backend.context
        var weightBytes = Data(capacity: w.count * 2)
        for value in w {
            var bits = value.bitPattern.littleEndian
            for _ in 0 ..< 2 {
                weightBytes.append(UInt8(truncatingIfNeeded: bits))
                bits >>= 8
            }
        }
        // The narrow-activation family reads buffer 0 as `half`, so the operand
        // is uploaded in the type the kernel declares rather than in fp32 —
        // otherwise both twins would read the same bytes as the wrong type and
        // agree about a product neither computed.
        let narrow = kernel.rawValue.contains("f16a")
        guard let aBuffer = context.copiedBuffer(narrow ? Self.halves(of: a) : Self.bytes(of: a)),
            let wBuffer = context.copiedBuffer(weightBytes),
            let cBuffer = context.emptyBuffer(byteCount: rows * columns * 4),
            let gBuffer = context.copiedBuffer(
                Self.bytes(of: gate ?? [Float](repeating: 0, count: rows * columns)))
        else {
            Issue.record("could not allocate the operands")
            return []
        }
        var parameters = GEMMParams(
            rows: UInt32(rows), columns: UInt32(columns), inner: UInt32(inner),
            liveRows: UInt32(rows))
        var offset: UInt32 = 0
        let error = context.dispatch(
            kernel,
            tilesWide: columns.dividedRoundingUp(by: MetalKernel.tileEdge),
            tilesHigh: rows.dividedRoundingUp(by: MetalKernel.tileEdge)
        ) { encoder in
            encoder.setBuffer(aBuffer, offset: 0, index: 0)
            encoder.setBuffer(wBuffer, offset: 0, index: 1)
            encoder.setBuffer(cBuffer, offset: 0, index: 2)
            unsafe encoder.setBytes(
                &parameters, length: MemoryLayout<GEMMParams>.stride, index: 3)
            unsafe encoder.setBytes(&offset, length: MemoryLayout<UInt32>.stride, index: 4)
            if gate != nil { encoder.setBuffer(gBuffer, offset: 0, index: 5) }
        }
        #expect(error == nil, "\(kernel.rawValue) failed to dispatch")
        return unsafe Array(
            UnsafeBufferPointer(
                start: cBuffer.contents().assumingMemoryBound(to: Float.self),
                count: rows * columns))
    }

    /// The same values as fp16, for the family that reads a narrowed operand.
    ///
    /// - Complexity: O(*n*).
    private static func halves(of values: [Float]) -> Data {
        var data = Data(capacity: values.count * 2)
        for value in values {
            var bits = Float16(value).bitPattern.littleEndian
            for _ in 0 ..< 2 {
                data.append(UInt8(truncatingIfNeeded: bits))
                bits >>= 8
            }
        }
        return data
    }

    /// - Complexity: O(*n*).
    private static func bytes(of values: [Float]) -> Data {
        var data = Data(capacity: values.count * 4)
        for value in values {
            var bits = value.bitPattern.littleEndian
            for _ in 0 ..< 4 {
                data.append(UInt8(truncatingIfNeeded: bits))
                bits >>= 8
            }
        }
        return data
    }

    /// The launch the fold removes: `act(gate) · product`, run by the very
    /// kernel a region would have dispatched.
    ///
    /// **The reference is the GPU's own elementwise kernel and not a host
    /// re-derivation**, because the claim is bit-exactness and a host `expf` is
    /// not the `air.fast_exp` the shader compiles to. Comparing against the
    /// scalar form would report a last-place difference on every element the
    /// epilogue got exactly right, and would have hidden the one it got wrong.
    ///
    /// - Complexity: O(*n*) on the device.
    private func gateOnHostKernel(
        _ product: [Float], by gate: [Float], backend: MetalBackend,
        mode: ElementwiseParams.Mode = .siluGated
    ) throws -> [Float] {
        let context = backend.context
        guard let aBuffer = context.copiedBuffer(Self.bytes(of: gate)),
            let bBuffer = context.copiedBuffer(Self.bytes(of: product)),
            let yBuffer = context.emptyBuffer(byteCount: product.count * 4)
        else {
            Issue.record("could not allocate the elementwise operands")
            return []
        }
        var parameters = ElementwiseParams(
            count: UInt32(product.count), mode: mode.rawValue, rowLength: UInt32(product.count))
        let error = context.dispatch(
            .elementwise,
            threadgroups: product.count.dividedRoundingUp(
                by: MetalKernel.elementwise.threadsPerThreadgroup)
        ) { encoder in
            encoder.setBuffer(aBuffer, offset: 0, index: 0)
            encoder.setBuffer(bBuffer, offset: 0, index: 1)
            encoder.setBuffer(yBuffer, offset: 0, index: 2)
            unsafe encoder.setBytes(
                &parameters, length: MemoryLayout<ElementwiseParams>.stride, index: 3)
        }
        #expect(error == nil, "the elementwise reference failed to dispatch")
        return unsafe Array(
            UnsafeBufferPointer(
                start: yBuffer.contents().assumingMemoryBound(to: Float.self),
                count: product.count))
    }

    /// Deterministic operands small enough that an fp16 product keeps its
    /// digits, and a gate spanning both signs so the activation is exercised
    /// either side of zero.
    ///
    /// - Complexity: O(*m* · *k* + *n* · *k* + *m* · *n*).
    private func operands(
        rows: Int, columns: Int, inner: Int
    ) -> (a: [Float], w: [Float16], gate: [Float]) {
        (
            (0 ..< (rows * inner)).map { Float($0 % 17) * 0.03125 - 0.25 },
            (0 ..< (columns * inner)).map { Float16(Float($0 % 13) * 0.03125 - 0.1875) },
            (0 ..< (rows * columns)).map { Float($0 % 23) * 0.125 - 1.375 }
        )
    }

    /// The epilogue multiplies the product the ungated kernel stores, exactly.
    ///
    /// The three staging widths are named rather than reached through a
    /// projection, because which one a projection reaches is decided by the host
    /// and is not what this is about.
    @Test(
        arguments: [
            // wholly inside, and the unchecked twin's own promise
            (MetalKernel.gemmFloat16Weights, MetalKernel.gemmFloat16WeightsGated, 128, 128, 64),
            (.gemmFloat16WeightsExact, .gemmFloat16WeightsExactGated, 128, 128, 64),
            // an edge on both extents
            (.gemmFloat16Weights, .gemmFloat16WeightsGated, 70, 100, 64),
            // and the one-at-a-time staging, on an inner extent a vector load
            // cannot reach
            (.gemmFloat16WeightsNarrow, .gemmFloat16WeightsNarrowGated, 70, 100, 66),
            // the same four against an activation the region narrowed
            (.gemmFloat16Activation, .gemmFloat16ActivationGated, 128, 128, 64),
            (.gemmFloat16ActivationExact, .gemmFloat16ActivationExactGated, 128, 128, 64),
            (.gemmFloat16Activation, .gemmFloat16ActivationGated, 70, 100, 64),
            (.gemmFloat16ActivationNarrow, .gemmFloat16ActivationNarrowGated, 70, 100, 66)
        ] as [(MetalKernel, MetalKernel, Int, Int, Int)])
    func `a gated epilogue writes exactly what the launch it replaces wrote`(
        plain: MetalKernel, gated: MetalKernel, rows: Int, columns: Int, inner: Int
    ) throws {
        guard let backend = MetalFixtures.backend() else { return }
        let (a, w, gate) = operands(rows: rows, columns: columns, inner: inner)
        let ungated = try run(
            plain, backend: backend, a: a, w: w, rows: rows, columns: columns, inner: inner,
            gate: nil)
        let expected = try gateOnHostKernel(ungated, by: gate, backend: backend)
        let fused = try run(
            gated, backend: backend, a: a, w: w, rows: rows, columns: columns, inner: inner,
            gate: gate)
        #expect(ungated.count == fused.count)
        var worst: Float = 0
        var mismatches = 0
        for index in expected.indices where index < fused.count {
            if expected[index].bitPattern != fused[index].bitPattern { mismatches += 1 }
            worst = Swift.max(worst, abs(expected[index] - fused[index]))
        }
        #expect(
            mismatches == 0,
            "\(gated.rawValue): \(mismatches) of \(ungated.count) elements differ, worst \(worst)")
    }

    /// A gated epilogue is not the identity, so a kernel that dropped the gate
    /// could not pass the test above by agreeing with itself.
    ///
    /// **This is the assertion the first version of the epilogue needed and did
    /// not have.** `thread_elements()` returns a reference in this toolchain and
    /// binding it with `auto` copies, so every write to the accumulator was
    /// discarded and the gated kernel wrote exactly what the ungated one wrote.
    /// Against a host re-derivation that looked like a large error; against
    /// nothing at all it would have looked like success.
    @Test("a gated epilogue is not the ungated one")
    func gatingIsNotIdentity() throws {
        guard let backend = MetalFixtures.backend() else { return }
        let (rows, columns, inner) = (128, 128, 64)
        let (a, w, gate) = operands(rows: rows, columns: columns, inner: inner)
        let ungated = try run(
            .gemmFloat16WeightsExact, backend: backend, a: a, w: w, rows: rows,
            columns: columns, inner: inner, gate: nil)
        let fused = try run(
            .gemmFloat16WeightsExactGated, backend: backend, a: a, w: w, rows: rows,
            columns: columns, inner: inner, gate: gate)
        var moved = 0
        for index in ungated.indices where ungated[index] != fused[index] { moved += 1 }
        #expect(moved > ungated.count / 2, "the epilogue changed only \(moved) elements")
    }
}

import BasaltCore
import Foundation
import Metal
import Testing

@testable import BasaltMetal

/// The tiled GEMM's two staging widths, and the argument tables every kernel
/// declares.
///
/// **Both of these cover failures a result comparison cannot see.** A kernel
/// that stages its tile wrongly at one geometry and rightly at another passes
/// every test that only runs the geometry a real model reaches; a dispatch that
/// leaves a declared argument unbound changes no result at all and only fails
/// Metal's validation layer, which is off unless someone turns it on.
@Suite("Metal tiled GEMM")
struct MetalTiledGEMMTests {
    /// `C = A · Wᵀ` in scalar Swift, at the precision the kernel keeps: fp16
    /// operands, an fp32 sum.
    ///
    /// - Complexity: O(*m* · *n* · *k*).
    private func oracle(
        a: [Float], w: [Float16], rows: Int, columns: Int, inner: Int
    ) -> [Float] {
        var out = [Float](repeating: 0, count: rows * columns)
        for row in 0 ..< rows {
            for column in 0 ..< columns {
                var total: Float = 0
                for k in 0 ..< inner {
                    total += Float(Float16(a[row * inner + k])) * Float(w[column * inner + k])
                }
                out[row * columns + column] = total
            }
        }
        return out
    }

    /// Runs one of the mixed-precision GEMMs directly, at a weight offset the
    /// caller chooses.
    private func run(
        _ kernel: MetalKernel, backend: MetalBackend, a: [Float], w: [Float16],
        rows: Int, columns: Int, inner: Int, weightLead: Int
    ) throws -> [Float] {
        let context = backend.context
        let outputBytes = rows * columns * MemoryLayout<Float>.stride
        // The weights are placed `weightLead` bytes into their buffer, which is
        // how a tensor wrapped in place out of a mapped checkpoint arrives.
        var weightBytes = Data(count: weightLead)
        for value in w {
            var bits = value.bitPattern.littleEndian
            for _ in 0 ..< 2 {
                weightBytes.append(UInt8(truncatingIfNeeded: bits))
                bits >>= 8
            }
        }
        var activationBytes = Data(capacity: a.count * 4)
        for value in a {
            var bits = value.bitPattern.littleEndian
            for _ in 0 ..< 4 {
                activationBytes.append(UInt8(truncatingIfNeeded: bits))
                bits >>= 8
            }
        }
        guard let aBuffer = context.copiedBuffer(activationBytes),
            let wBuffer = context.copiedBuffer(weightBytes),
            let cBuffer = context.emptyBuffer(byteCount: outputBytes)
        else {
            Issue.record("could not allocate the operands")
            return []
        }
        var parameters = GEMMParams(
            rows: UInt32(rows), columns: UInt32(columns), inner: UInt32(inner),
            liveRows: UInt32(rows))
        var offset = UInt32(weightLead)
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
        }
        #expect(error == nil, "\(kernel.rawValue) failed to dispatch")
        return unsafe Array(
            UnsafeBufferPointer(
                start: cBuffer.contents().assumingMemoryBound(to: Float.self),
                count: rows * columns))
    }

    /// Deterministic operands small enough that an fp16 product keeps its digits.
    private func operands(
        rows: Int, columns: Int, inner: Int
    ) -> (a: [Float], w: [Float16]) {
        let a = (0 ..< (rows * inner)).map { Float($0 % 17) * 0.03125 - 0.25 }
        let w = (0 ..< (columns * inner)).map { Float16(Float($0 % 13) * 0.03125 - 0.1875) }
        return (a, w)
    }

    /// The staging width must not change the answer.
    ///
    /// **This is the case the shipped kernel got wrong and nothing caught.** The
    /// one-at-a-time staging advanced its destination by a constant that is only
    /// right while a thread's step covers a whole number of fragment rows. At the
    /// 16-deep tile the two dense GEMMs use, a step is eight rows and the
    /// constant is correct; at the 32-deep tile the mixed kernel uses it is four,
    /// the increment evaluates to zero, and every step writes over the last —
    /// leaving fifteen sixteenths of the tile holding whatever the threadgroup
    /// memory held before. It never fired because the narrow path is only reached
    /// by an inner extent that is not a multiple of four or a weight wrapped at
    /// an odd offset, and the only kernel with the 32-deep tile is the one a
    /// compiled region runs against weights it unpacked itself, at offset zero.
    ///
    /// Both widths are dispatched by name here rather than reached through a
    /// projection, because which one a projection reaches is exactly the thing
    /// that hid the bug.
    @Test(
        arguments: [
            (rows: 96, columns: 80, inner: 64),  // whole tiles both ways
            (rows: 37, columns: 70, inner: 96),  // edges on both axes
            (rows: 64, columns: 64, inner: 32),  // one k-block only
            (rows: 130, columns: 24, inner: 160)  // tall and narrow
        ])
    func `the mixed GEMM reaches the same answer at either staging width`(
        shape: (rows: Int, columns: Int, inner: Int)
    ) throws {
        guard let backend = MetalFixtures.backend() else { return }
        let (a, w) = operands(
            rows: shape.rows, columns: shape.columns, inner: shape.inner)
        let want = oracle(
            a: a, w: w, rows: shape.rows, columns: shape.columns, inner: shape.inner)

        for (kernel, lead) in [
            (MetalKernel.gemmFloat16Weights, 0), (.gemmFloat16WeightsNarrow, 0),
            // The offset a vector load cannot start on, which is what sends a
            // real projection down the narrow path.
            (.gemmFloat16WeightsNarrow, 2)
        ] {
            let got = try run(
                kernel, backend: backend, a: a, w: w, rows: shape.rows,
                columns: shape.columns, inner: shape.inner, weightLead: lead)
            #expect(got.count == want.count)
            var worst = 0.0
            var scale = 0.0
            for value in want { scale = Swift.max(scale, Double(abs(value))) }
            for (produced, expected) in zip(got, want) {
                worst = Swift.max(worst, Double(abs(produced - expected)) / Swift.max(scale, 1e-9))
            }
            #expect(
                worst < 5e-3,
                "\(kernel.rawValue) at lead \(lead) drifted by \(worst) on \(shape)")
        }
    }

    /// The unchecked kernel reaches the checked one's answer on the shapes it is
    /// allowed to run.
    ///
    /// **Separately from the sweep above, because it may not run those shapes.**
    /// Its staging reads every address it forms, so a row or column edge would
    /// have it read past the operand — and the point of a test here is to pin
    /// that the *permitted* shapes agree, not to discover what an impermissible
    /// one does. Which shapes are permitted is
    /// ``TiledGEMM/kernel(inner:weightOffset:rows:columns:)``'s to say, and this
    /// case asks it rather than repeating the rule.
    @Test(
        arguments: [
            (rows: 64, columns: 64, inner: 32),  // one tile, one k-block
            (rows: 128, columns: 192, inner: 64),  // several tiles both ways
            (rows: 64, columns: 128, inner: 576)  // the reduction a projection has
        ])
    func `the unchecked GEMM agrees with the checked one wherever it may run`(
        shape: (rows: Int, columns: Int, inner: Int)
    ) throws {
        guard let backend = MetalFixtures.backend() else { return }
        #expect(
            TiledGEMM.float16Weights.kernel(
                inner: shape.inner, weightOffset: 0, rows: shape.rows,
                columns: shape.columns) == .gemmFloat16WeightsExact,
            "\(shape) is meant to be a shape the unchecked kernel takes")
        let (a, w) = operands(
            rows: shape.rows, columns: shape.columns, inner: shape.inner)
        let want = oracle(
            a: a, w: w, rows: shape.rows, columns: shape.columns, inner: shape.inner)
        let got = try run(
            .gemmFloat16WeightsExact, backend: backend, a: a, w: w, rows: shape.rows,
            columns: shape.columns, inner: shape.inner, weightLead: 0)
        #expect(got.count == want.count)
        var worst = 0.0
        var scale = 0.0
        for value in want { scale = Swift.max(scale, Double(abs(value))) }
        for (produced, expected) in zip(got, want) {
            worst = Swift.max(worst, Double(abs(produced - expected)) / Swift.max(scale, 1e-9))
        }
        #expect(worst < 5e-3, "gemm_f16w_f32a_exact drifted by \(worst) on \(shape)")
    }

    /// The staging width is chosen on the host, and the rule is the one the
    /// kernel's vector load needs.
    ///
    /// Every case here carries a row, column or inner extent that keeps it off
    /// the unchecked kernel, so that it tests the staging rule and nothing else.
    @Test func `a projection takes the wide staging only when its runs are aligned`() {
        // An inner extent that is not a multiple of four cannot start a run on a
        // boundary whatever the offset is.
        #expect(
            TiledGEMM.float16Weights.kernel(inner: 30, weightOffset: 0, rows: 64, columns: 64)
                == .gemmFloat16WeightsNarrow)
        #expect(
            TiledGEMM.float16Weights.kernel(inner: 32, weightOffset: 0, rows: 37, columns: 64)
                == .gemmFloat16Weights)
        // A `half4` needs eight bytes, a `float4` sixteen, and the same offset
        // therefore decides differently for the two element types.
        #expect(
            TiledGEMM.float16Weights.kernel(inner: 32, weightOffset: 8, rows: 37, columns: 64)
                == .gemmFloat16Weights)
        #expect(
            TiledGEMM.float16Weights.kernel(inner: 32, weightOffset: 4, rows: 64, columns: 64)
                == .gemmFloat16WeightsNarrow)
        #expect(
            TiledGEMM.float32.kernel(inner: 32, weightOffset: 8, rows: 64, columns: 64)
                == .gemmFloat32Narrow)
        #expect(
            TiledGEMM.float32.kernel(inner: 32, weightOffset: 16, rows: 64, columns: 64)
                == .gemmFloat32)
        #expect(
            TiledGEMM.float16.kernel(inner: 32, weightOffset: 8, rows: 64, columns: 64)
                == .gemmFloat16)
    }

    /// The unchecked kernel is taken only when all three extents are exact, and
    /// each of the three is separately load-bearing.
    ///
    /// **This is a memory-safety rule, not a tuning rule.** The kernel it selects
    /// reads without testing, so a shape that reaches it wrongly reads past an
    /// operand — quietly on a row edge, and off the end of the buffer on the last
    /// row of the last k-block. Each of the three conditions is dropped once
    /// here, because a rule written with `&&` is a rule that can lose a term
    /// without any result changing.
    @Test func `a projection takes the unchecked staging only when nothing has an edge`() {
        let exact = TiledGEMM.float16Weights.kernel(
            inner: 576, weightOffset: 0, rows: 512, columns: 576)
        #expect(exact == .gemmFloat16WeightsExact)
        // A row edge: the benchmark's second prompt chunk.
        #expect(
            TiledGEMM.float16Weights.kernel(
                inner: 576, weightOffset: 0, rows: 283, columns: 576) == .gemmFloat16Weights)
        // A column edge.
        #expect(
            TiledGEMM.float16Weights.kernel(
                inner: 576, weightOffset: 0, rows: 512, columns: 100) == .gemmFloat16Weights)
        // A reduction that is not a whole number of 32-deep blocks.
        #expect(
            TiledGEMM.float16Weights.kernel(
                inner: 592, weightOffset: 0, rows: 512, columns: 576) == .gemmFloat16Weights)
        // An unaligned weight keeps the narrow staging, which has no unchecked
        // twin however exact the extents are.
        #expect(
            TiledGEMM.float16Weights.kernel(
                inner: 576, weightOffset: 4, rows: 512, columns: 576) == .gemmFloat16WeightsNarrow)
        // And the two families the per-operation path runs have none at all.
        #expect(
            TiledGEMM.float32.kernel(inner: 64, weightOffset: 0, rows: 512, columns: 576)
                == .gemmFloat32)
        #expect(
            TiledGEMM.float16.kernel(inner: 64, weightOffset: 0, rows: 512, columns: 576)
                == .gemmFloat16)
    }

    // MARK: - Argument tables

    /// Every buffer index a GEMV kernel declares is one some dispatch binds.
    ///
    /// **The bug this pins is invisible to every other kind of test.** The
    /// per-operation GEMV bound indices 0 to 3, and 4 and 5 for the packings with
    /// sibling planes, and left index 6 — the residual every one of these kernels
    /// declares — empty. Nothing read it, so nothing was wrong with any result;
    /// what was wrong was that `MTL_DEBUG_LAYER=1` reported
    /// `missing Buffer binding at index 6` and aborted before a single compiled
    /// region ran, which took away the only automatic check that a kernel's
    /// arguments and its dispatch still agree.
    ///
    /// Read out of the compiled function rather than written down here, so that a
    /// kernel that gains an argument fails this test instead of failing on a
    /// machine with validation switched on.
    ///
    /// **The placeholder list is asked of the kernel, not of the type**, since a
    /// normalising twin declares a gain at index 7 that its plain form does not
    /// have. Reading one list for both would either leave the twin's gain
    /// unbound — the exact failure this test exists for — or claim the plain
    /// GEMVs bind an index they never declare, and the second `#expect` below is
    /// what stops that second mistake being made silently.
    @Test func `every buffer a GEMV kernel declares is one its dispatch binds`() throws {
        guard let backend = MetalFixtures.backend() else { return }
        let context = backend.context
        // What `runGEMV` and the compiled region between them always bind.
        let named: Set<Int> = [0, 1, 2, 3]
        let siblingPlanes: Set<Int> = [4, 5]

        var checked = 0
        for kernel in MetalKernel.allCases
        where kernel.rawValue.hasPrefix("gemv_") {
            let placeholders = Set(kernel.placeholderBufferIndices)
            let reflected = declaredBufferIndices(kernel, context: context)
            let declared = try #require(reflected, "no reflection for \(kernel.rawValue)")
            let unbound = declared.subtracting(named).subtracting(siblingPlanes)
                .subtracting(placeholders)
            #expect(
                unbound.isEmpty,
                "\(kernel.rawValue) declares buffers \(unbound.sorted()) that no dispatch binds")
            // Not vacuous: the index that was missing really is declared by every
            // one of them, so a test that stopped reaching it would fail here.
            #expect(
                declared.isSuperset(of: placeholders),
                "\(kernel.rawValue) no longer declares \(placeholders.sorted()), so the placeholder list binds a buffer no kernel has"
            )
            checked += 1
        }
        #expect(checked >= 24, "only \(checked) GEMV kernels were reached")
    }

    /// The buffer indices `kernel` declares, read from the compiled function.
    ///
    /// `unsafe` because the reflecting overload takes an autoreleasing out
    /// pointer; there is no other way to ask a pipeline what its arguments are.
    private func declaredBufferIndices(
        _ kernel: MetalKernel, context: MetalContext
    ) -> Set<Int>? {
        guard let function = context.library.makeFunction(name: kernel.rawValue) else {
            return nil
        }
        var reflection: MTLComputePipelineReflection?
        guard
            (try? unsafe context.device.makeComputePipelineState(
                function: function, options: .bindingInfo, reflection: &reflection)) != nil,
            let bindings = reflection?.bindings
        else { return nil }
        return Set(bindings.filter { $0.type == .buffer }.map(\.index))
    }
}

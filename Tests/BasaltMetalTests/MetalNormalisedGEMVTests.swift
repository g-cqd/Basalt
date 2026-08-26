import BasaltCore
import Foundation
import Metal
import Testing

@testable import BasaltMetal

/// The twelve GEMVs that evaluate their operand's normalisation, against the two
/// launches they replace.
///
/// **The reference is `rms_norm`'s own output on the device, never a host
/// re-derivation.** That is the whole design of this suite and it is not
/// fastidiousness: the normalisation reassociates a sum across 256 lanes in eight
/// simdgroups, so a scalar re-derivation on the CPU differs from it in the last
/// place on essentially every element. Comparing against one would drown a real
/// error in a fog of expected disagreement, and the tolerance needed to make it
/// pass would be wider than the error worth catching.
///
/// So the check is a *difference*: `rms_norm` writes a row, the plain GEMV reads
/// it, and the answer is compared **bit for bit** against the normalising twin
/// handed the same unnormalised row. Anything that moves the reduction order —
/// a different stride, a different simdgroup count, a compiler free to
/// reassociate one call site and not the other — makes the two disagree and
/// fails here.
///
/// ### What each case is for
///
/// - Every packing, because the fold is a *sink* swapped into twelve decode
///   loops and a decoder that read the gain at the wrong index would be wrong
///   only for its own packing.
/// - With and without a gain, because the two take different branches of
///   ``rms_gain(_:_:_:)`` and a normalisation with no gain multiplies by an
///   exact one that must not round.
/// - An output width that is **not** a multiple of eight, because the reduction
///   holds a `threadgroup_barrier` and the row guard that follows it is not
///   uniform across a threadgroup. Reversing those two lines is undefined
///   behaviour that happens to work at every width where the last threadgroup is
///   full.
/// - A reduction length that is not a multiple of the 256-lane stride, so the
///   accumulation loop is ragged and the eight partial sums are unequal.
@Suite("Normalising GEMV against the pair it replaces")
struct MetalNormalisedGEMVTests {
    /// Little-endian bytes of `values`.
    private static func bytes(of values: [Float]) -> Data {
        var data = Data(capacity: values.count * 4)
        for value in values {
            var bits = value.bitPattern.littleEndian
            for _ in 0..<4 {
                data.append(UInt8(truncatingIfNeeded: bits))
                bits >>= 8
            }
        }
        return data
    }

    /// Deterministic activations, spread over a couple of decades so that the
    /// sum of squares is not dominated by one term.
    private static func activations(count: Int, seed: UInt64) -> [Float] {
        var state = seed | 1
        return (0..<count).map { _ in
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            return Float(Int32(truncatingIfNeeded: state >> 32)) / Float(1 << 26)
        }
    }

    /// What one dispatch needs to reach the device.
    private struct Operands {
        let weights: any MTLBuffer
        let weightOffset: Int
        let scales: (any MTLBuffer)?
        let biases: (any MTLBuffer)?
        let parameters: GEMVParams
    }

    /// Wraps `view` and builds the parameters both twins are handed.
    ///
    /// - Complexity: O(1); no weight bytes are moved.
    private func operands(
        of view: TensorView, inner: Int, rows: Int, context: MetalContext
    ) throws -> Operands? {
        let scheme = view.quantisation
        let packing = MetalPacking.of(scheme)
        let stride = try MetalBackend.rowStride(of: scheme, inner: inner)
        var wrapped: (buffer: any MTLBuffer, offset: Int)?
        _ = context.withDeviceBuffer(view.bytes) { buffer, offset in
            wrapped = (buffer, offset)
        }
        guard let wrapped else { return nil }
        var scales: (any MTLBuffer)?
        var biases: (any MTLBuffer)?
        if packing?.hasSiblingPlanes == true {
            guard let scaleData = view.scales, let biasData = view.biases,
                let scaleBuffer = context.copiedBuffer(scaleData),
                let biasBuffer = context.copiedBuffer(biasData)
            else { return nil }
            scales = scaleBuffer
            biases = biasBuffer
        }
        return Operands(
            weights: wrapped.buffer, weightOffset: wrapped.offset, scales: scales,
            biases: biases,
            parameters: GEMVParams(
                columns: UInt32(inner), rowCount: UInt32(rows), rowStride: UInt32(stride),
                weightOffset: UInt32(wrapped.offset),
                unitsPerRow: UInt32(packing?.unitCount(forElements: inner) ?? inner),
                groupSize: UInt32(Swift.max(scheme.blockElementCount, 1)),
                groupsPerRow: UInt32(inner / Swift.max(scheme.blockElementCount, 1))))
    }

    /// Dispatches one GEMV, plain or normalising, and returns its `rows` floats.
    ///
    /// - Parameter gain: bound at buffer 7 when the kernel normalises. `nil`
    ///   binds the activation there instead, which is the placeholder a
    ///   normalisation with no gain uses.
    /// - Complexity: O(*rows* · *inner*) on the device.
    private func runGEMV(
        _ kernel: MetalKernel, operands: Operands, activation: any MTLBuffer,
        gain: (any MTLBuffer)?, epsilon: Float, rows: Int, context: MetalContext
    ) throws -> [Float] {
        guard let output = context.emptyBuffer(byteCount: rows * 4) else {
            Issue.record("could not allocate \(rows) floats of output")
            return []
        }
        var parameters = operands.parameters
        parameters.hasGain = gain == nil ? 0 : 1
        parameters.epsilon = epsilon
        let error = context.dispatch(
            kernel, threadgroups: rows.dividedRoundingUp(by: MetalKernel.rowsPerThreadgroup)
        ) { encoder in
            encoder.setBuffer(operands.weights, offset: 0, index: 0)
            encoder.setBuffer(activation, offset: 0, index: 1)
            encoder.setBuffer(output, offset: 0, index: 2)
            unsafe encoder.setBytes(
                &parameters, length: MemoryLayout<GEMVParams>.stride, index: 3)
            if let scales = operands.scales, let biases = operands.biases {
                encoder.setBuffer(scales, offset: 0, index: 4)
                encoder.setBuffer(biases, offset: 0, index: 5)
            }
            // Every index the kernel declares and this dispatch has nothing for.
            // The activation is the cheapest thing to point them at, which is
            // what a compiled region does for the same reason.
            for index in kernel.placeholderBufferIndices {
                encoder.setBuffer(activation, offset: 0, index: index)
            }
            if let gain { encoder.setBuffer(gain, offset: 0, index: 7) }
            // The staged forms read their operand out of threadgroup memory the
            // caller sizes, exactly as a compiled region sizes it.
            if kernel.stagesItsActivation {
                encoder.setThreadgroupMemoryLength(
                    Int(parameters.columns) * MemoryLayout<Float>.stride, index: 0)
            }
        }
        #expect(error == nil, "\(kernel.rawValue) failed to dispatch")
        return unsafe Array(
            UnsafeBufferPointer(
                start: output.contents().assumingMemoryBound(to: Float.self), count: rows))
    }

    /// `rms_norm` over one row, on the device.
    ///
    /// - Complexity: O(*inner*) on the device.
    private func runNorm(
        activation: any MTLBuffer, gain: (any MTLBuffer)?, inner: Int, epsilon: Float,
        context: MetalContext
    ) throws -> (any MTLBuffer)? {
        guard let output = context.emptyBuffer(byteCount: inner * 4) else { return nil }
        var parameters = NormParams(
            rowLength: UInt32(inner), rowCount: 1, hasGain: gain == nil ? 0 : 1,
            epsilon: epsilon)
        let error = context.dispatch(.rmsNorm, threadgroups: 1) { encoder in
            encoder.setBuffer(activation, offset: 0, index: 0)
            encoder.setBuffer(gain ?? activation, offset: 0, index: 1)
            encoder.setBuffer(output, offset: 0, index: 2)
            unsafe encoder.setBytes(
                &parameters, length: MemoryLayout<NormParams>.stride, index: 3)
        }
        #expect(error == nil, "rms_norm failed to dispatch")
        return output
    }

    /// One packing, one width, one gain setting: the pair against the twin.
    ///
    /// - Complexity: O(*rows* · *inner*) on the device, three dispatches.
    private func check(
        scheme: QuantisationScheme, plain: MetalKernel, inner: Int, rows: Int,
        withGain: Bool, backend: MetalBackend
    ) throws {
        let context = backend.context
        let epsilon: Float = 1e-5
        let view = try MetalFixtures.tensor(
            shape: [inner, rows], scheme: scheme, seed: 0x5EED &+ UInt64(inner),
            name: "w")
        guard let operands = try operands(of: view, inner: inner, rows: rows, context: context)
        else {
            Issue.record("could not wrap the weights for \(scheme)")
            return
        }
        guard
            let activation = context.copiedBuffer(
                Self.bytes(of: Self.activations(count: inner, seed: 11))),
            let gainBuffer = context.copiedBuffer(
                Self.bytes(of: Self.activations(count: inner, seed: 23)))
        else {
            Issue.record("could not allocate the activation")
            return
        }
        let gain = withGain ? gainBuffer : nil
        guard
            let normalised = try runNorm(
                activation: activation, gain: gain, inner: inner, epsilon: epsilon,
                context: context)
        else {
            Issue.record("could not allocate the normalised row")
            return
        }
        let reference = try runGEMV(
            plain, operands: operands, activation: normalised, gain: nil, epsilon: 0,
            rows: rows, context: context)
        let twin = try #require(
            plain.normalising, "\(plain.rawValue) has no normalising twin")
        let fused = try runGEMV(
            twin, operands: operands, activation: activation, gain: gain,
            epsilon: epsilon, rows: rows, context: context)
        // The staged form is held to the same reference and not merely to the
        // twin, so it is judged against `rms_norm`'s own output rather than
        // against a kernel that could be wrong in the same way.
        if let staged = twin.stagedNormalising {
            let held = try runGEMV(
                staged, operands: operands, activation: activation, gain: gain,
                epsilon: epsilon, rows: rows, context: context)
            var stagedDiffering: [Int] = []
            for row in 0..<Swift.min(reference.count, held.count)
            where reference[row].bitPattern != held[row].bitPattern {
                stagedDiffering.append(row)
            }
            let stagedComplaint =
                "\(staged.rawValue) at \(rows)x\(inner)\(withGain ? " with gain" : "") differs "
                + "from rms_norm then \(plain.rawValue) at rows "
                + "\(stagedDiffering.prefix(8))"
            #expect(
                held.count == rows,
                "\(staged.rawValue) produced \(held.count) rows, not \(rows)")
            #expect(stagedDiffering.isEmpty, "\(stagedComplaint)")
        }

        #expect(reference.count == rows)
        #expect(fused.count == rows)
        var differing: [Int] = []
        for row in 0..<Swift.min(reference.count, fused.count)
        where reference[row].bitPattern != fused[row].bitPattern {
            differing.append(row)
        }
        let first = differing.first.map { "\(reference[$0]) vs \(fused[$0])" } ?? ""
        let complaint =
            "\(twin.rawValue) at \(rows)x\(inner)\(withGain ? " with gain" : "") differs from "
            + "rms_norm then \(plain.rawValue) at rows \(differing.prefix(8)) — first: \(first)"
        #expect(differing.isEmpty, "\(complaint)")
        // Not vacuous: a kernel that wrote nothing, or that read an unbound
        // buffer as zero, would agree with a reference that did the same.
        #expect(
            reference.contains { $0 != 0 },
            "\(plain.rawValue) produced an all-zero reference, so the comparison says nothing")
    }

    /// The eight ggml packings, both widths, with and without a gain.
    ///
    /// 288 columns is nine 32-weight blocks and is deliberately *not* a multiple
    /// of the 256-lane stride, so lanes 0-31 accumulate two elements and the rest
    /// one, and the eight simdgroup partials genuinely differ. The K-quants take
    /// 512, which their 256-weight super-block forces.
    @Test(arguments: MetalFixtures.ggufSchemes, [true, false])
    func `every ggml packing normalises exactly what rms_norm does`(
        scheme: QuantisationScheme, withGain: Bool
    ) throws {
        guard let backend = MetalFixtures.backend() else { return }
        let plain = try #require(MetalPacking.of(scheme)?.gemv)
        let inner = scheme.blockElementCount > 32 ? 512 : 288
        // 72 rows fills nine threadgroups exactly; 70 leaves the last one with
        // two simdgroups past the end of the matrix, which is the case the
        // barrier's placement is about.
        for rows in [72, 70] {
            try check(
                scheme: scheme, plain: plain, inner: inner, rows: rows, withGain: withGain,
                backend: backend)
        }
    }

    /// The two MLX widths, whose kernels take two more buffers before the gain.
    @Test(arguments: MetalFixtures.mlxSchemes, [true, false])
    func `every MLX packing normalises exactly what rms_norm does`(
        scheme: QuantisationScheme, withGain: Bool
    ) throws {
        guard let backend = MetalFixtures.backend() else { return }
        let plain = try #require(MetalPacking.of(scheme)?.gemv)
        for rows in [72, 70] {
            try check(
                scheme: scheme, plain: plain, inner: 512, rows: rows, withGain: withGain,
                backend: backend)
        }
    }

    /// The two dense kernels, whose loops are written out rather than generated
    /// and so are the two most likely to drift.
    ///
    /// 102 columns is not a multiple of four, so the scalar tail after the
    /// vector loop runs — the one place the dense twins normalise an element
    /// through ``rms_apply(_:_:_:)`` rather than ``rms_apply4(_:_:_:)``, and the
    /// two must agree.
    @Test(arguments: [MetalKernel.gemvFloat16, .gemvFloat32], [true, false])
    func `both dense GEMVs normalise exactly what rms_norm does`(
        plain: MetalKernel, withGain: Bool
    ) throws {
        guard let backend = MetalFixtures.backend() else { return }
        let scheme: QuantisationScheme =
            plain == .gemvFloat16 ? .none(.float16) : .none(.float32)
        for inner in [512, 102] {
            for rows in [72, 70] {
                try check(
                    scheme: scheme, plain: plain, inner: inner, rows: rows,
                    withGain: withGain, backend: backend)
            }
        }
    }

    /// Every GEMV in the library has a normalising twin, and no other kernel
    /// claims one.
    ///
    /// **The mapping is what a fold consults to pick a kernel**, and a packing
    /// whose twin was missing would either fail to compile a region or — worse,
    /// if the mapping fell back — decode the right bytes into the wrong outputs.
    /// Read out of the library's own kernel list rather than written down twice.
    @Test func `every plain GEMV has a normalising twin and declares its gain`() throws {
        guard let backend = MetalFixtures.backend() else { return }
        var paired = 0
        for kernel in MetalKernel.allCases
        where kernel.rawValue.hasPrefix("gemv_") && !kernel.normalisesItsActivation {
            let twin = try #require(
                kernel.normalising, "\(kernel.rawValue) has no normalising twin")
            #expect(twin.rawValue == kernel.rawValue + "_norm")
            #expect(twin.normalisesItsActivation)
            #expect(
                twin.placeholderBufferIndices.contains(MetalKernel.gemvGainBufferIndex),
                "\(twin.rawValue) does not bind its gain")
            #expect(
                !kernel.placeholderBufferIndices.contains(MetalKernel.gemvGainBufferIndex),
                "\(kernel.rawValue) binds a gain it does not declare")
            paired += 1
        }
        #expect(paired == 12, "\(paired) plain GEMVs were reached, not twelve")
        // A twin is never itself somebody's plain form, so the relation has no
        // cycle and `normalisesItsActivation` and `normalising` cannot both hold.
        for kernel in MetalKernel.allCases where kernel.normalisesItsActivation {
            #expect(kernel.normalising == nil, "\(kernel.rawValue) claims a twin of its own")
        }
        _ = backend
    }

    /// The staged forms are named consistently, declare their gain, and stage
    /// nothing that is not one of them.
    ///
    /// **Two of these three assertions guard a silent wrong answer rather than a
    /// crash.** A staged form left out of ``MetalKernel/normalisesItsActivation``
    /// would leave buffer 7 unbound on a kernel that reads it, and a kernel that
    /// claimed ``MetalKernel/stagesItsActivation`` without reading threadgroup
    /// memory would have a length set for it and quietly evict a neighbour's
    /// occupancy. Both produce output, and neither produces an error.
    @Test func `every staged form is a normalising twin's, and says so`() throws {
        var staged = 0
        for kernel in MetalKernel.allCases {
            guard let form = kernel.stagedNormalising else { continue }
            #expect(
                kernel.normalisesItsActivation,
                "\(kernel.rawValue) has a staged form but does not normalise")
            #expect(form.rawValue == kernel.rawValue + "_staged")
            #expect(form.stagesItsActivation, "\(form.rawValue) does not declare its staging")
            let unbound =
                "\(form.rawValue) stages a normalised row but is not counted as normalising, "
                + "so its gain at index 7 would go unbound"
            #expect(form.normalisesItsActivation, "\(unbound)")
            #expect(
                form.placeholderBufferIndices.contains(MetalKernel.gemvGainBufferIndex),
                "\(form.rawValue) does not bind its gain")
            #expect(form.stagedNormalising == nil, "\(form.rawValue) claims a staged form")
            staged += 1
        }
        #expect(staged == 8, "\(staged) twins have a staged form, not eight")
        // Nothing outside that set claims to stage, so the length is set for
        // exactly the kernels that read one.
        let claiming = MetalKernel.allCases.filter(\.stagesItsActivation)
        #expect(claiming.count == 8, "\(claiming.count) kernels claim to stage, not eight")
        for kernel in claiming {
            #expect(kernel.rawValue.hasSuffix("_norm_staged"), "\(kernel.rawValue) stages")
        }
    }

    /// The width rule admits every normalising projection of the checkpoints
    /// this engine is measured on, and refuses the width where staging was
    /// measured to lose.
    ///
    /// Written as the shapes rather than as the constant, because the constant
    /// is meaningless on its own: what makes 6144 the right number is that
    /// SmolLM2, Qwen2.5 and Qwen3 normalise at 576, 896 and 1024 columns, and
    /// that a 3072-wide operand measured 0.85x and a 4864-wide one 0.76x.
    @Test func `the staging width rule takes every model in the suite and stops before the cliff`()
    {
        func stages(columns: Int) -> Bool {
            columns * MemoryLayout<Float>.stride <= MetalKernel.stagedNormalisingByteLimit
        }
        // The embedding widths every normalising projection in the suite reads.
        #expect(stages(columns: 576), "SmolLM2 would not stage")
        #expect(stages(columns: 896), "Qwen2.5 would not stage")
        #expect(stages(columns: 1024), "Qwen3 would not stage")
        // The last width measured at or above parity, and the first two below.
        #expect(stages(columns: 1536))
        #expect(!stages(columns: 3072), "3072 columns measured 0.85x and must be refused")
        #expect(!stages(columns: 4864), "4864 columns measured 0.76x and must be refused")
        // Whatever the limit is, it has to fit in what the part will give a
        // threadgroup at all — 32 KB on every Apple GPU this runs on.
        #expect(MetalKernel.stagedNormalisingByteLimit <= 32768)
    }
}

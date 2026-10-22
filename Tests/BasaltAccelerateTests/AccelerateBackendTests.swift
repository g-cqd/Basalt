import BasaltBackends
import BasaltCore
import CBasaltBNNS
import Darwin
import Foundation
import Testing

@testable import BasaltAccelerate

/// BNNS against ``ReferenceBackend``, and against its own declaration.
@Suite("Accelerate backend")
struct AccelerateBackendTests {
    @Test func `probing answers rather than trapping, and checks a value not a symbol`() {
        // `BNNSMatMul` is deprecated in favour of the BNNSGraph family, and the
        // failure a deprecation eventually produces is an entry point that still
        // links and quietly stops working. So the probe multiplies 1x1 and
        // checks the answer.
        switch AccelerateBackend.probe(calibration: .appleM1) {
            case .available(let backend):
                #expect(backend.identifier == AccelerateBackend.backendIdentifier)
            case .unavailable(let reason):
                #expect(!reason.isEmpty, "an unavailable backend must say what it checked")
        }
        #expect(basalt_bnns_available())
    }

    @Test func `the identifier matches the calibration entry already on file`() {
        #expect(CalibrationProfile.appleM1[AccelerateBackend.backendIdentifier] != nil)
    }

    /// The finding that made BNNS the fp16 route, made executable.
    ///
    /// Accelerate's BLAS has no half-precision GEMM on this build. Not
    /// deprecated, not stubbed — *absent*, which is why `sgemm` is the only BLAS
    /// matrix multiply available and why an fp16 path has to come from BNNS. If a
    /// future SDK adds it, this fails and somebody gets to reconsider.
    @Test func `Accelerate exports no fp16 BLAS GEMM, which is why this backend uses BNNS`() {
        #expect(unsafe dlsym(UnsafeMutableRawPointer(bitPattern: -2), "cblas_hgemm") == nil)
        // The control: the fp32 one is right there, so this is a statement about
        // `hgemm` and not about how the lookup was done.
        #expect(unsafe dlsym(UnsafeMutableRawPointer(bitPattern: -2), "cblas_sgemm") != nil)
    }

    @Test(arguments: AccelerateFixtures.shapes)
    func `every fp16 shape agrees with the oracle to within the stated tolerance`(
        shape: (rows: Int, columns: Int, inner: Int)
    ) throws {
        guard
            let worst = try AccelerateFixtures.disagreement(
                rows: shape.rows, columns: shape.columns, inner: shape.inner, type: .float16)
        else { return }
        #expect(
            worst < AccelerateFixtures.tolerance,
            "backward error \(worst) at \(shape.rows)x\(shape.columns)x\(shape.inner)")
    }

    @Test(arguments: AccelerateFixtures.shapes)
    func `every fp32 shape agrees with the oracle to within the stated tolerance`(
        shape: (rows: Int, columns: Int, inner: Int)
    ) throws {
        guard
            let worst = try AccelerateFixtures.disagreement(
                rows: shape.rows, columns: shape.columns, inner: shape.inner, type: .float32)
        else { return }
        #expect(
            worst < AccelerateFixtures.tolerance,
            "backward error \(worst) at \(shape.rows)x\(shape.columns)x\(shape.inner)")
    }

    /// The accumulator is fp32 even when the operands are fp16.
    ///
    /// 4095 is odd and the fp16 spacing at that magnitude is 2, so a path that
    /// accumulated or rounded through fp16 would answer 4094 or 4096. This is the
    /// check that says the fast precision costs nothing at the output, and it is
    /// what lets the fp16 tolerance be the same as the fp32 one.
    @Test
    func `an fp16 product accumulates in fp32, so a sum fp16 cannot hold survives`() throws {
        guard let backend = AccelerateFixtures.backend() else { return }
        let inner = 4095
        var ones = Data(capacity: inner * 2)
        for _ in 0 ..< inner {
            let pattern = Float16(1).bitPattern
            ones.append(UInt8(truncatingIfNeeded: pattern))
            ones.append(UInt8(truncatingIfNeeded: pattern >> 8))
        }
        let descriptor = try TensorDescriptor(
            name: "ones", shape: try TensorShape([inner, 1]), quantisation: .none(.float16),
            dataOffset: 0)
        let view = try TensorView(descriptor: descriptor, bytes: ones)
        let request = try MatrixMultiplyRequest(input: view, weights: view)
        var produced = MutableTensor(dataType: .float32, shape: request.outputShape)
        try backend.matrixMultiply(request, into: &produced)
        #expect(try produced.toFloat32Array() == [4095])
    }

    @Test func `the bias is added to every row and to no column twice`() throws {
        guard AccelerateFixtures.backend() != nil else { return }
        let bias = try AccelerateFixtures.tensor(rows: 1, columns: 53, seed: 77, name: "b")
        guard
            let worst = try AccelerateFixtures.disagreement(
                rows: 12, columns: 53, inner: 64, bias: bias)
        else { return }
        #expect(worst < AccelerateFixtures.tolerance, "backward error \(worst)")
    }

    /// Mixed precisions widen rather than narrow.
    ///
    /// fp16 activations with fp32 weights take the fp32 kernel, because narrowing
    /// the *weights* to reach the faster one would be a precision claim made on
    /// the caller's behalf — and the fp32 kernel is right there.
    @Test func `fp16 activations against fp32 weights take the wider kernel`() throws {
        guard let backend = AccelerateFixtures.backend() else { return }
        let (m, n, k) = (6, 20, 48)
        let input = try AccelerateFixtures.tensor(
            rows: m, columns: k, seed: 1, type: .float16, name: "x")
        let weights = try AccelerateFixtures.tensor(
            rows: n, columns: k, seed: 5, type: .float32, name: "w")
        let request = try MatrixMultiplyRequest(input: input, weights: weights)
        var produced = MutableTensor(dataType: .float32, shape: request.outputShape)
        try backend.matrixMultiply(request, into: &produced)
        var expected = MutableTensor(dataType: .float32, shape: request.outputShape)
        try ReferenceBackend().matrixMultiply(request, into: &expected)
        let worst = AccelerateFixtures.backwardError(
            try produced.toFloat32Array(), against: try expected.toFloat32Array(),
            left: AccelerateFixtures.values(rows: m, columns: k, seed: 1),
            right: AccelerateFixtures.values(rows: n, columns: k, seed: 5),
            rows: m, columns: n, inner: k)
        #expect(worst < AccelerateFixtures.tolerance, "backward error \(worst)")
    }

    @Test func `the kinds this backend declines are absent from its capabilities`() throws {
        guard let backend = AccelerateFixtures.backend() else { return }
        let declined: Set<OperationKind> = [.rmsNorm, .softmax, .rope, .activation, .dequantise]
        #expect(backend.capabilities.supportedKinds.isDisjoint(with: declined))
        let input = try AccelerateFixtures.tensor(rows: 1, columns: 8, seed: 3)
        var output = MutableTensor(dataType: .float32, shape: input.shape)
        #expect(throws: EngineError.self) {
            try backend.softmax(try SoftmaxRequest(input: input), into: &output)
        }
    }

    /// The cost model declines what the capability model structurally cannot.
    ///
    /// ``BackendCapabilities/supports(_:)`` consults the quantisation set only for
    /// *packed* weights, so a dense bf16 tensor would otherwise pass on its
    /// activation type alone and reach a kernel with two cases and no third.
    @Test func `the cost model refuses dense weights of a type BNNS has no kernel for`() throws {
        guard let backend = AccelerateFixtures.backend() else { return }
        let base = OperationDescriptor(
            kind: .gemm, rows: 32, columns: 256, inner: 256,
            activationType: .float16, weightQuantisation: .none(.float16),
            accumulatorType: .float32)
        #expect(backend.estimatedCost(of: base) != nil)

        var dense32 = base
        dense32.weightQuantisation = .none(.float32)
        dense32.activationType = .float32
        #expect(backend.estimatedCost(of: dense32) != nil)

        var brain = base
        brain.weightQuantisation = .none(.bfloat16)
        #expect(backend.estimatedCost(of: brain) == nil)

        var packed = base
        packed.weightQuantisation = .q6_K
        #expect(backend.estimatedCost(of: packed) == nil)

        // A decode step is quoted: unlike the coprocessor's 32-row tile, BNNS has
        // no minimum block, so the roofline's `m = 1` is the real `m`.
        var decode = base
        decode.kind = .gemv
        decode.rows = 1
        #expect(backend.estimatedCost(of: decode) != nil)
    }

    @Test func `discovery registers it without the dispatcher knowing it exists`() {
        let (dispatcher, rejected) = BackendDispatcher.discovering([AccelerateBackend.self])
        if AccelerateFixtures.backend() != nil {
            #expect(dispatcher.backends.count == 1)
            #expect(dispatcher.backends.first?.identifier == AccelerateBackend.backendIdentifier)
        } else {
            #expect(rejected[AccelerateBackend.backendIdentifier] != nil)
        }
    }
}

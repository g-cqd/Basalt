import BasaltBackends
import BasaltCore
import Foundation
import Testing

@testable import BasaltMPS

/// `MPSMatrixMultiplication` against ``ReferenceBackend``, and against its own
/// declaration.
@Suite("MPS matrix backend")
struct MPSMatrixBackendTests {
    @Test func `probing answers rather than trapping, whatever this machine has`() {
        switch MPSMatrixBackend.probe(calibration: .appleM1) {
            case .available(let backend):
                #expect(backend.identifier == MPSMatrixBackend.backendIdentifier)
            case .unavailable(let reason):
                #expect(!reason.isEmpty, "an unavailable backend must say what it checked")
        }
    }

    @Test func `the identifier matches the calibration entry already on file`() {
        #expect(CalibrationProfile.appleM1[MPSMatrixBackend.backendIdentifier] != nil)
    }

    @Test func `the device's two memory ceilings are read rather than assumed`() throws {
        guard let backend = MPSFixtures.matrixBackend() else { return }
        #expect(backend.capabilities.maxWorkingSetBytes > 0)
        #expect(backend.capabilities.maxAllocationBytes > 0)
        // They genuinely differ on this machine — 13.00 GiB resident against
        // 8.888 GiB in one allocation — so a weight matrix between them fits in
        // memory and still cannot be one buffer.
        #expect(
            backend.capabilities.maxAllocationBytes
                <= backend.capabilities.maxWorkingSetBytes)
    }

    @Test(arguments: MPSFixtures.shapes)
    func `every fp16 shape agrees with the oracle to within the stated tolerance`(
        shape: (rows: Int, columns: Int, inner: Int)
    ) throws {
        guard let backend = MPSFixtures.matrixBackend() else { return }
        let worst = try MPSFixtures.disagreement(
            backend, rows: shape.rows, columns: shape.columns, inner: shape.inner, type: .float16)
        #expect(
            worst < MPSFixtures.tolerance,
            "backward error \(worst) at \(shape.rows)x\(shape.columns)x\(shape.inner)")
    }

    @Test(arguments: MPSFixtures.shapes)
    func `every fp32 shape agrees with the oracle to within the stated tolerance`(
        shape: (rows: Int, columns: Int, inner: Int)
    ) throws {
        guard let backend = MPSFixtures.matrixBackend() else { return }
        let worst = try MPSFixtures.disagreement(
            backend, rows: shape.rows, columns: shape.columns, inner: shape.inner, type: .float32)
        #expect(
            worst < MPSFixtures.tolerance,
            "backward error \(worst) at \(shape.rows)x\(shape.columns)x\(shape.inner)")
    }

    /// fp16 operands with an fp32 result matrix really do accumulate in fp32.
    ///
    /// 4095 is odd and the fp16 spacing there is 2, so a path that accumulated or
    /// rounded through fp16 would answer 4094 or 4096. This is what lets the fp16
    /// tolerance be the same as the fp32 one instead of three orders looser.
    @Test
    func `an fp16 product accumulates in fp32, so a sum fp16 cannot hold survives`() throws {
        guard let backend = MPSFixtures.matrixBackend() else { return }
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

    /// Weights that do not start on a page still produce the right answer, at
    /// both an element-aligned lead and an unaligned one.
    ///
    /// The zero-copy wrap rounds the base *down* to its page and passes the
    /// remainder as an offset. Getting that arithmetic wrong reads the weights a
    /// few bytes early, which produces a plausible matrix rather than a crash — so
    /// it is checked against the oracle rather than against a pointer. The odd
    /// lead is the one that found a real fault: `MPSMatrix`'s offset is in bytes
    /// but must land on an element boundary, so an odd offset into fp16 has to
    /// fall back to a copy instead of reading every value straddling two.
    @Test(arguments: [3, 32])
    func `weights that start mid-page are read from the right byte`(lead: Int) throws {
        guard let backend = MPSFixtures.matrixBackend() else { return }
        let (m, n, k) = (5, 64, 128)
        let input = try MPSFixtures.tensor(rows: m, columns: k, seed: 1, name: "x")
        let weights = try MPSFixtures.misalignedTensor(
            rows: n, columns: k, seed: 5, lead: lead)
        let request = try MatrixMultiplyRequest(input: input, weights: weights)
        var produced = MutableTensor(dataType: .float32, shape: request.outputShape)
        try backend.matrixMultiply(request, into: &produced)
        var expected = MutableTensor(dataType: .float32, shape: request.outputShape)
        try ReferenceBackend().matrixMultiply(request, into: &expected)
        let worst = MPSFixtures.backwardError(
            try produced.toFloat32Array(), against: try expected.toFloat32Array(),
            left: MPSFixtures.values(rows: m, columns: k, seed: 1),
            right: MPSFixtures.values(rows: n, columns: k, seed: 5),
            rows: m, columns: n, inner: k)
        #expect(worst < MPSFixtures.tolerance, "backward error \(worst)")
    }

    @Test func `the bias is added to every row and to no column twice`() throws {
        guard let backend = MPSFixtures.matrixBackend() else { return }
        let bias = try MPSFixtures.tensor(rows: 1, columns: 53, seed: 77, name: "b")
        let worst = try MPSFixtures.disagreement(
            backend, rows: 12, columns: 53, inner: 64, bias: bias)
        #expect(worst < MPSFixtures.tolerance, "backward error \(worst)")
    }

    @Test func `an allocation above the single-buffer ceiling is refused by size`() throws {
        guard let backend = MPSFixtures.matrixBackend() else { return }
        #expect(throws: EngineError.self) {
            try backend.checkAllocation(backend.capabilities.maxAllocationBytes + 1)
        }
        // And the ceiling itself is allowed, so the comparison is not off by one.
        try backend.checkAllocation(backend.capabilities.maxAllocationBytes)
    }

    @Test func `the kinds this backend declines are absent from its capabilities`() throws {
        guard let backend = MPSFixtures.matrixBackend() else { return }
        let declined: Set<OperationKind> = [.rmsNorm, .softmax, .rope, .activation, .dequantise]
        #expect(backend.capabilities.supportedKinds.isDisjoint(with: declined))
        let input = try MPSFixtures.tensor(rows: 1, columns: 8, seed: 3)
        var output = MutableTensor(dataType: .float32, shape: input.shape)
        #expect(throws: EngineError.self) {
            try backend.softmax(try SoftmaxRequest(input: input), into: &output)
        }
    }

    @Test func `the cost model refuses dense weights MPS has no MPSDataType for`() throws {
        guard let backend = MPSFixtures.matrixBackend() else { return }
        let base = OperationDescriptor(
            kind: .gemm, rows: 32, columns: 256, inner: 256,
            activationType: .float16, weightQuantisation: .none(.float16),
            accumulatorType: .float32)
        #expect(backend.estimatedCost(of: base) != nil)

        var brain = base
        brain.weightQuantisation = .none(.bfloat16)
        #expect(backend.estimatedCost(of: brain) == nil)

        var packed = base
        packed.weightQuantisation = .q4_0
        #expect(backend.estimatedCost(of: packed) == nil)
    }

    @Test func `a weight tensor is wrapped once and reused across calls`() throws {
        guard let backend = MPSFixtures.matrixBackend() else { return }
        backend.context.weights.removeAll()
        let input = try MPSFixtures.tensor(rows: 4, columns: 4096, seed: 1, name: "x")
        // Larger than a page, so it takes the wrapping path rather than the copy.
        let weights = try MPSFixtures.tensor(rows: 8, columns: 4096, seed: 5, name: "w")
        let request = try MatrixMultiplyRequest(input: input, weights: weights)
        var output = MutableTensor(dataType: .float32, shape: request.outputShape)

        try backend.matrixMultiply(request, into: &output)
        let afterFirst = backend.context.weights.residentBytes
        #expect(afterFirst > 0, "nothing was wrapped")
        for _ in 0 ..< 4 { try backend.matrixMultiply(request, into: &output) }
        #expect(
            backend.context.weights.residentBytes == afterFirst,
            "the same pages were wired again")
    }

    @Test func `discovery registers it without the dispatcher knowing it exists`() {
        let (dispatcher, rejected) = BackendDispatcher.discovering([MPSMatrixBackend.self])
        if MPSFixtures.matrixBackend() != nil {
            #expect(dispatcher.backends.count == 1)
        } else {
            #expect(rejected[MPSMatrixBackend.backendIdentifier] != nil)
        }
    }
}

import BasaltBackends
import BasaltCore
import Foundation
import Testing

@testable import BasaltAMX

/// The backend against ``ReferenceBackend``, and against its own declaration.
///
/// The oracle is the acceptance gate: a fast wrong backend is worth less than no
/// backend, because it is fast enough to be chosen and wrong in a way that reads
/// as the model being bad. Everything else here guards the *declaration*, because
/// the dispatcher believes it and routes on it.
@Suite("AMX backend")
struct AMXBackendTests {
    @Test func `probing answers rather than trapping, whatever this machine has`() {
        // The probe executes a reserved-encoding instruction to find out. The
        // assertion is that it returns at all, and that a part without the
        // coprocessor is reported with a reason somebody could act on.
        switch AMXBackend.probe(calibration: .appleM1) {
            case .available(let backend):
                #expect(backend.identifier == AMXBackend.backendIdentifier)
            case .unavailable(let reason):
                #expect(!reason.isEmpty, "an unavailable backend must say what it checked")
                #expect(reason.contains(HardwareProbe.machineModel))
        }
    }

    @Test func `the identifier matches the calibration entry already on file`() {
        // The coprocessor was measured before this backend existed. If the
        // identifier drifts, the backend silently competes as unmeasured and the
        // dispatcher stops preferring it for prefill.
        #expect(CalibrationProfile.appleM1[AMXBackend.backendIdentifier] != nil)
    }

    @Test(arguments: AMXFixtures.shapes)
    func `every shape agrees with the oracle to within the stated tolerance`(
        shape: (rows: Int, columns: Int, inner: Int)
    ) throws {
        guard
            let worst = try AMXFixtures.disagreement(
                rows: shape.rows, columns: shape.columns, inner: shape.inner)
        else { return }
        #expect(
            worst < AMXFixtures.tolerance,
            "backward error \(worst) at \(shape.rows)x\(shape.columns)x\(shape.inner)")
    }

    @Test func `a shape whose every extent is off a tile boundary still agrees`() throws {
        // 32 wide and 8 deep are the tile and the unroll. This shape is coprime
        // with both in all three extents, so every zero-padded edge case in the
        // packer fires at once.
        guard let worst = try AMXFixtures.disagreement(rows: 33, columns: 65, inner: 129)
        else { return }
        #expect(worst < AMXFixtures.tolerance, "backward error \(worst)")
    }

    @Test func `the bias is added to every row and to no column twice`() throws {
        guard AMXFixtures.backend() != nil else { return }
        let bias = try AMXFixtures.tensor(rows: 1, columns: 48, seed: 77, name: "b")
        guard
            let worst = try AMXFixtures.disagreement(
                rows: 12, columns: 48, inner: 64, bias: bias)
        else { return }
        // The oracle adds the bias too, so this passes only if both do it the
        // same way — which is the failure mode worth catching, since adding it
        // per column instead of per row produces a plausible matrix.
        #expect(worst < AMXFixtures.tolerance, "backward error \(worst)")
    }

    @Test func `the kinds this backend declines are absent from its capabilities`() throws {
        guard let backend = AMXFixtures.backend() else { return }
        let declined: Set<OperationKind> = [.rmsNorm, .softmax, .rope, .activation, .dequantise]
        #expect(backend.capabilities.supportedKinds.isDisjoint(with: declined))
        let input = try AMXFixtures.tensor(rows: 1, columns: 8, seed: 3)
        var output = MutableTensor(dataType: .float32, shape: input.shape)
        #expect(throws: EngineError.self) {
            try backend.softmax(try SoftmaxRequest(input: input), into: &output)
        }
        #expect(throws: EngineError.self) {
            try backend.dequantise(input, into: &output)
        }
    }

    /// The cost model must decline what the capability model cannot.
    ///
    /// Two gaps, both real: ``BackendCapabilities/supports(_:)`` never consults
    /// the quantisation set for *dense* weights, and the roofline prices a GEMV
    /// at its stated `m` when this kernel's tile makes it cost 32 rows. Both are
    /// closed in `estimatedCost`, and this is what says so.
    @Test func `the cost model refuses a GEMV and any weights that are not dense fp16`() throws {
        guard let backend = AMXFixtures.backend() else { return }
        let gemm = OperationDescriptor(
            kind: .gemm, rows: 64, columns: 512, inner: 512,
            activationType: .float16, weightQuantisation: .none(.float16),
            accumulatorType: .float32)
        #expect(backend.estimatedCost(of: gemm) != nil)

        var gemv = gemm
        gemv.kind = .gemv
        gemv.rows = 1
        #expect(backend.estimatedCost(of: gemv) == nil, "a one-row product costs a 32-row one")

        var dense32 = gemm
        dense32.weightQuantisation = .none(.float32)
        dense32.activationType = .float32
        #expect(
            backend.estimatedCost(of: dense32) == nil,
            "fp32 weights would otherwise pass the gate on the activation type alone")

        var packed = gemm
        packed.weightQuantisation = .q4_K
        #expect(backend.estimatedCost(of: packed) == nil)
    }

    /// A caller that reaches past the dispatcher gets a right answer, not a
    /// refusal — even at the shape the cost model declines to quote.
    @Test func `a one-row product is declined by the cost model and still computed`() throws {
        guard let worst = try AMXFixtures.disagreement(rows: 1, columns: 64, inner: 128)
        else { return }
        #expect(worst < AMXFixtures.tolerance, "backward error \(worst)")
    }

    @Test func `weights that are not dense fp16 are refused rather than rounded`() throws {
        guard let backend = AMXFixtures.backend() else { return }
        let input = try AMXFixtures.tensor(rows: 4, columns: 32, seed: 1)
        var bytes = Data(capacity: 8 * 32 * 4)
        for index in 0 ..< (8 * 32) {
            let pattern = Float(index % 5).bitPattern
            for shift in stride(from: 0, to: 32, by: 8) {
                bytes.append(UInt8(truncatingIfNeeded: pattern >> UInt32(shift)))
            }
        }
        let descriptor = try TensorDescriptor(
            name: "w32", shape: try TensorShape([32, 8]), quantisation: .none(.float32),
            dataOffset: 0)
        let weights = try TensorView(descriptor: descriptor, bytes: bytes)
        let request = try MatrixMultiplyRequest(input: input, weights: weights)
        var output = MutableTensor(dataType: .float32, shape: request.outputShape)
        // Narrowing the weights would be a precision claim made on the caller's
        // behalf. Refusing is the answer, and the error names the packing.
        #expect(throws: EngineError.self) {
            try backend.matrixMultiply(request, into: &output)
        }
    }

    @Test func `float activations are refused before narrowing or output mutation`() throws {
        guard let backend = AMXFixtures.backend() else { return }
        var input = MutableTensor(dataType: .float32, shape: try TensorShape([8, 2]))
        input.withMutableSpan(of: Float.self) { span in
            for index in 0 ..< 16 { span[index] = 70000 }
        }
        let weights = try AMXFixtures.tensor(rows: 32, columns: 8, seed: 1)
        let request = try MatrixMultiplyRequest(input: input.view(), weights: weights)
        #expect(!backend.capabilities.supports(request.descriptor))
        #expect(backend.estimatedCost(of: request.descriptor) == nil)
        var output = MutableTensor(dataType: .float32, shape: request.outputShape)
        let original = output.bytes
        #expect(throws: EngineError.self) {
            try backend.matrixMultiply(request, into: &output)
        }
        #expect(output.bytes == original)
    }

    @Test func `discovery registers it without the dispatcher knowing it exists`() {
        let (dispatcher, rejected) = BackendDispatcher.discovering([AMXBackend.self])
        if AMXFixtures.backend() != nil {
            #expect(dispatcher.backends.count == 1)
            #expect(dispatcher.backends.first?.identifier == AMXBackend.backendIdentifier)
        } else {
            #expect(rejected[AMXBackend.backendIdentifier] != nil)
        }
    }
}

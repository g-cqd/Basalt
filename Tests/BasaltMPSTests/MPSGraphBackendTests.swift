import BasaltBackends
import BasaltCore
import Foundation
import Testing

@testable import BasaltMPS
@testable import BasaltMPSGraph

/// MPSGraph against ``ReferenceBackend``, and against the placement it claims.
///
/// This backend has a second thing to get right that no other one here does:
/// *which silicon it ran on*. MPSGraph routes fp16 matrix multiplication to the
/// neural engine unless it is told not to, and the calibration entry that
/// describes a run therefore depends on the placement rather than on the API. So
/// the placement is part of the identity, and this suite checks that as carefully
/// as it checks the arithmetic.
@Suite("MPSGraph backend")
struct MPSGraphBackendTests {
    @Test func `probing answers rather than trapping, whatever this machine has`() {
        switch MPSGraphBackend.probe(calibration: .appleM1) {
            case .available(let backend):
                #expect(backend.identifier == MPSGraphBackend.backendIdentifier)
            case .unavailable(let reason):
                #expect(!reason.isEmpty, "an unavailable backend must say what it checked")
        }
    }

    /// The private property is checked with the runtime before anything is
    /// written to it.
    ///
    /// Writing an unknown key through key-value coding raises
    /// `NSUnknownKeyException`, which Swift cannot catch — so an absent property
    /// would be a crash rather than a fallback. `isSupported` is the read that
    /// makes the write safe, and calling it must itself never trap.
    @Test func `the placement key is probed rather than assumed`() {
        // The assertion is that asking does not trap. On a build that still has
        // the property this is true, and on one that does not, `probe` refuses
        // with a reason instead.
        let supported = MPSGraphPlacement.isSupported
        if !supported {
            guard
                case .unavailable(let reason) = MPSGraphBackend.probe(
                    placement: .gpu, calibration: .appleM1)
            else {
                Issue.record("a placement was accepted with no property to write it to")
                return
            }
            #expect(reason.contains(MPSGraphPlacement.key))
        }
    }

    /// The GPU bit is mandatory, and the type makes the alternative unwritable.
    ///
    /// A mask of 2 alone makes MPSGraph assert, which takes the process down
    /// rather than returning an error. That is why placement is a closed enum and
    /// not an `OptionSet`: every value that can be spelled either sets no mask at
    /// all or sets one with bit 0 in it. This is the property stated as a test so
    /// that adding a case without the bit fails here rather than in production.
    @Test func `every spellable placement either sets no mask or includes the GPU bit`() {
        for placement in MPSGraphPlacement.allCases {
            guard let mask = placement.mask else {
                #expect(placement == .automatic)
                continue
            }
            #expect(mask & 1 == 1, "\(placement) would assert inside MPSGraph")
        }
    }

    /// Placement decides which calibration entry describes the run.
    ///
    /// Not cosmetic: default routing measured 5115 GFLOP/s in fp16 on the neural
    /// engine against 2287 for the same graph pinned to the GPU. Filing both under
    /// one name would hand the dispatcher a number wrong by 2.2x in whichever
    /// direction it guessed.
    @Test func `placement decides the identifier, and both identifiers are on file`() throws {
        #expect(MPSGraphPlacement.gpu.calibrationIdentifier == "gpu.mpsgraph")
        #expect(MPSGraphPlacement.automatic.calibrationIdentifier == "ane.mpsgraph")
        #expect(CalibrationProfile.appleM1["gpu.mpsgraph"] != nil)
        #expect(CalibrationProfile.appleM1["ane.mpsgraph"] != nil)

        guard let pinned = MPSFixtures.graphBackend(.gpu),
            let automatic = MPSFixtures.graphBackend(.automatic)
        else { return }
        #expect(pinned.identifier.rawValue == "gpu.mpsgraph")
        #expect(automatic.identifier.rawValue == "ane.mpsgraph")
        // And they are priced differently, because they are different hardware.
        #expect(pinned.capabilities.performance != automatic.capabilities.performance)
    }

    @Test(arguments: MPSFixtures.shapes)
    func `every fp16 shape agrees with the oracle to within the stated tolerance`(
        shape: (rows: Int, columns: Int, inner: Int)
    ) throws {
        guard let backend = MPSFixtures.graphBackend() else { return }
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
        guard let backend = MPSFixtures.graphBackend() else { return }
        let worst = try MPSFixtures.disagreement(
            backend, rows: shape.rows, columns: shape.columns, inner: shape.inner, type: .float32)
        #expect(
            worst < MPSFixtures.tolerance,
            "backward error \(worst) at \(shape.rows)x\(shape.columns)x\(shape.inner)")
    }

    /// The default routing — which is the neural engine for fp16 — has to be as
    /// right as the GPU one.
    ///
    /// It is the placement a caller reaches for when it wants the fast path, and
    /// it is the placement whose hardware nobody chose explicitly. Judging it by
    /// the same oracle and the same tolerance is the only way to know that
    /// "faster" did not mean "different arithmetic".
    @Test(arguments: MPSFixtures.shapes)
    func `the default routing agrees with the oracle as closely as the pinned one`(
        shape: (rows: Int, columns: Int, inner: Int)
    ) throws {
        guard let backend = MPSFixtures.graphBackend(.automatic) else { return }
        let worst = try MPSFixtures.disagreement(
            backend, rows: shape.rows, columns: shape.columns, inner: shape.inner, type: .float16)
        let label = "\(shape.rows)x\(shape.columns)x\(shape.inner)"
        // Measured on macOS 27.2 (26B5112a), M2 Pro: 2.7e-4 to 4.2e-4 at every
        // shape but 8x8x8 — fp16 epsilon, not fp32 summation order, so this
        // routing no longer keeps the fp32 accumulator the pinned placement
        // does. Production pins `.gpu`; this records the default's arithmetic
        // and turns red the day it changes, since a known issue that stops
        // occurring is reported.
        withKnownIssue("the default fp16 routing rounds at fp16 on macOS 27.2") {
            #expect(
                worst < MPSFixtures.tolerance,
                "default placement: backward error \(worst) at \(label)")
        } when: {
            // Bound to the release it was measured on, and to the shapes it was
            // measured at: an older system is held to the full tolerance, and an
            // 8x8x8 product, too short for the rounding to show, still passes.
            ProcessInfo.processInfo.isOperatingSystemAtLeast(
                OperatingSystemVersion(majorVersion: 27, minorVersion: 2, patchVersion: 0))
                && shape.inner > 8
        }
    }

    /// The cast to fp32 is what keeps the fp16 path's accumulator.
    ///
    /// 4095 is odd and not representable in fp16, so a graph whose output stayed
    /// fp16 would answer 4094 or 4096 however good its accumulator was.
    @Test func `an fp16 graph accumulates in fp32, so a sum fp16 cannot hold survives`() throws {
        guard let backend = MPSFixtures.graphBackend() else { return }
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

    @Test(arguments: [3, 32])
    func `weights that start mid-page are read from the right byte`(lead: Int) throws {
        guard let backend = MPSFixtures.graphBackend() else { return }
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

    /// One executable per shape, and `prewarm` is what buys it before the first
    /// token rather than inside it.
    @Test func `prewarm compiles each shape once and the cache keeps it`() async throws {
        guard let backend = MPSFixtures.graphBackend() else { return }
        #expect(backend.executables.count == 0)
        let shapes = [
            OperationDescriptor(
                kind: .gemm, rows: 4, columns: 32, inner: 64, activationType: .float16,
                weightQuantisation: .none(.float16)),
            OperationDescriptor(
                kind: .gemv, rows: 1, columns: 32, inner: 64, activationType: .float16,
                weightQuantisation: .none(.float16)),
            // Not compilable: no MPSDataType reads a ggml packing. Skipped rather
            // than refused, because `prewarm` is a hint and a hint that throws is
            // one nobody can pass a mixed list to.
            OperationDescriptor(
                kind: .gemm, rows: 4, columns: 32, inner: 64, activationType: .float16,
                weightQuantisation: .q4_K)
        ]
        try await backend.prewarm(shapes)
        #expect(backend.executables.count == 2)
        try await backend.prewarm(shapes)
        #expect(backend.executables.count == 2, "a shape was compiled twice")
    }

    @Test func `the kinds this backend declines are absent from its capabilities`() throws {
        guard let backend = MPSFixtures.graphBackend() else { return }
        let declined: Set<OperationKind> = [.rmsNorm, .softmax, .rope, .activation, .dequantise]
        #expect(backend.capabilities.supportedKinds.isDisjoint(with: declined))
        let input = try MPSFixtures.tensor(rows: 1, columns: 8, seed: 3)
        var output = MutableTensor(dataType: .float32, shape: input.shape)
        #expect(throws: EngineError.self) {
            try backend.rmsNorm(
                try NormalisationRequest(input: input, gain: nil, epsilon: 1e-5), into: &output)
        }
    }

    @Test func `discovery registers it without the dispatcher knowing it exists`() {
        let (dispatcher, rejected) = BackendDispatcher.discovering([MPSGraphBackend.self])
        if MPSFixtures.graphBackend() != nil {
            #expect(dispatcher.backends.count == 1)
        } else {
            #expect(rejected[MPSGraphBackend.backendIdentifier] != nil)
        }
    }
}

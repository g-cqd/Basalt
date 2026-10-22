import BasaltCore
import Foundation
import Testing

@testable import BasaltMetal

/// What the backend says about itself before anybody asks it to compute.
///
/// The probe is the part a machine without a GPU actually runs, so it is checked
/// for the property that matters there: it must answer, not trap. Everything
/// else here guards the capability declaration, because a backend that overstates
/// what it supports is worse than one that understates it — the dispatcher
/// believes the declaration and routes on it.
@Suite("Metal availability")
struct MetalAvailabilityTests {
    @Test func `probing answers rather than trapping, whatever this machine has`() {
        // No `guard let backend` here on purpose: the assertion is that the call
        // returns at all, and that an absent device is reported with a reason
        // somebody could act on rather than as silence.
        switch MetalBackend.probe(calibration: .appleM1) {
            case .available(let backend):
                #expect(backend.identifier == MetalBackend.backendIdentifier)
            case .unavailable(let reason):
                #expect(!reason.isEmpty, "an unavailable backend must say what it checked")
        }
    }

    @Test func `the identifier matches the calibration entry already on file`() {
        // The measurements for this kernel family were recorded before the
        // backend existed. If the identifier drifts, the backend silently
        // competes as unmeasured and the dispatcher stops preferring it.
        #expect(CalibrationProfile.appleM1[MetalBackend.backendIdentifier] != nil)
    }

    @Test func `the device's two memory ceilings are read rather than assumed`() throws {
        guard let backend = MetalFixtures.backend() else { return }
        let capabilities = backend.capabilities
        #expect(capabilities.maxWorkingSetBytes > 0)
        #expect(capabilities.maxAllocationBytes > 0)
        // The point of having both fields: on this machine they are 13.00 GiB
        // and 8.888 GiB, so a weight matrix between them fits in memory and
        // still cannot be one buffer.
        #expect(capabilities.maxAllocationBytes <= capabilities.maxWorkingSetBytes)
    }

    @Test func `an allocation above the single-buffer ceiling is refused by size`() throws {
        guard let backend = MetalFixtures.backend() else { return }
        #expect(throws: EngineError.self) {
            try backend.checkAllocation(backend.capabilities.maxAllocationBytes + 1)
        }
        // And the ceiling itself is allowed, so the comparison is not off by one.
        try backend.checkAllocation(backend.capabilities.maxAllocationBytes)
    }

    @Test func `every declared quantisation has a kernel behind it`() throws {
        guard let backend = MetalFixtures.backend() else { return }
        for scheme in backend.capabilities.supportedQuantisations {
            if case .none = scheme { continue }
            #expect(
                MetalPacking.of(scheme) != nil,
                "\(scheme) is declared supported but no kernel reads it")
        }
    }

    @Test func `the kinds this backend declines are absent from its capabilities`() throws {
        guard let backend = MetalFixtures.backend() else { return }
        let declined: Set<OperationKind> = [.rmsNorm, .softmax, .rope, .activation]
        #expect(backend.capabilities.supportedKinds.isDisjoint(with: declined))
        // And the primitives really do refuse, so a caller that bypasses the
        // dispatcher gets an error rather than a wrong answer.
        let input = try MetalFixtures.tensor(
            shape: [8, 1], scheme: .none(.float32), seed: 3)
        var output = MutableTensor(dataType: .float32, shape: input.shape)
        #expect(throws: EngineError.self) {
            try backend.softmax(try SoftmaxRequest(input: input), into: &output)
        }
    }

    /// The cost model must price a decode step on the memory roof, not the
    /// compute one, or the dispatcher will prefer an arithmetic-heavy backend
    /// for work that is a stream of weights.
    @Test func `a quantised decode step is priced below the same shape dense`() throws {
        guard let backend = MetalFixtures.backend() else { return }
        let dense = OperationDescriptor(
            kind: .gemv, rows: 1, columns: 3072, inner: 3072,
            weightQuantisation: .none(.float32))
        let quantised = OperationDescriptor(
            kind: .gemv, rows: 1, columns: 3072, inner: 3072, weightQuantisation: .q4_K)
        let denseCost = try #require(backend.estimatedCost(of: dense))
        let quantisedCost = try #require(backend.estimatedCost(of: quantised))
        #expect(quantisedCost.estimatedSeconds < denseCost.estimatedSeconds)
    }
}

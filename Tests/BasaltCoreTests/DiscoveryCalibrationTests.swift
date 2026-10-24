import Testing

@testable import BasaltCore

@Suite("Discovery calibration")
struct DiscoveryCalibrationTests {
    private enum Probe: ProbeableBackend {
        static let backendIdentifier: BackendIdentifier = "cpu.amx"

        static func probe(calibration: CalibrationProfile) -> BackendAvailability {
            .available(
                StubBackend(
                    identifier: backendIdentifier,
                    performance: calibration[backendIdentifier]
                        ?? .unmeasured(provenance: "no calibration supplied")))
        }
    }

    private let operation = OperationDescriptor(
        kind: .gemm, rows: 8, columns: 8, inner: 8, activationType: .float16)

    @Test func `default discovery never borrows historical M1 measurements`() throws {
        let (dispatcher, rejected) = BackendDispatcher.discovering([Probe.self])
        #expect(rejected.isEmpty)
        let quote = try #require(dispatcher.quotes(for: operation).first)
        #expect(!quote.isMeasured)
        #expect(quote.estimatedSeconds == .infinity)
        #expect(try dispatcher.backend(for: operation).identifier == Probe.backendIdentifier)
    }

    @Test func `explicit calibration remains an intentional caller choice`() throws {
        let (dispatcher, _) = BackendDispatcher.discovering(
            [Probe.self], calibration: .appleM1)
        let quote = try #require(dispatcher.quotes(for: operation).first)
        #expect(quote.isMeasured)
        #expect(quote.estimatedSeconds.isFinite)
    }
}

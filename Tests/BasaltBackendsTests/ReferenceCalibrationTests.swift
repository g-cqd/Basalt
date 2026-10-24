import BasaltCore
import Testing

@testable import BasaltBackends

@Suite("Reference calibration")
struct ReferenceCalibrationTests {
    @Test func `the fallback does not claim historical measurements by default`() {
        #expect(ReferenceBackend().capabilities.performance.throughputGFLOPS.isEmpty)
        #expect(ReferenceBackend().capabilities.performance.achievedBandwidthGBs == 0)
    }
}

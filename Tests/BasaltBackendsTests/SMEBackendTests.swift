import BasaltCore
import Foundation
import Testing

@testable import BasaltBackends

/// The SME backend is the forward-compatibility test made executable: it must
/// report itself absent on this M1 for the right reason, and it must be
/// registrable without the dispatcher knowing it exists.
@Suite("SMEBackend")
struct SMEBackendTests {
    @Test func `SME is absent on this machine, and says which sysctl it checked`() {
        // M1 has the AMX coprocessor, which SME replaced on M4. The two are
        // mutually exclusive, so this must be unavailable here and available
        // there, decided at runtime.
        let availability = SMEBackend.probe(calibration: .appleM1)
        guard case .unavailable(let reason) = availability else {
            Issue.record("SME reported available on \(HardwareProbe.cpuBrand)")
            return
        }
        #expect(reason.contains("hw.optional.arm.FEAT_SME"))
        #expect(reason.contains(HardwareProbe.machineModel))
    }

    @Test func `the sysctl probe agrees with the system on a flag that does exist`() throws {
        // Guards against a probe that returns nil for everything and so would
        // report every feature absent regardless of the hardware. Compared with
        // what Foundation reads by another route rather than with one machine's
        // numbers: the suite first ran on an M1 and asserted 8 cores and 16 GiB,
        // which failed on every other Mac without the probe being wrong.
        let cores = try #require(HardwareProbe.integer("hw.physicalcpu"))
        #expect(cores == ProcessInfo.processInfo.processorCount)
        #expect(HardwareProbe.performanceCoreCount + HardwareProbe.efficiencyCoreCount == cores)
        #expect(HardwareProbe.cpuBrand.hasPrefix("Apple M"))
        #expect(HardwareProbe.integer("hw.optional.arm.definitely_not_a_feature") == nil)
        #expect(HardwareProbe.physicalMemoryBytes == Int(ProcessInfo.processInfo.physicalMemory))
    }

    @Test func `discovery drops it and reports why, without the dispatcher knowing it`() {
        let (dispatcher, rejected) = BackendDispatcher.discovering([SMEBackend.self])
        #expect(dispatcher.backends.isEmpty)
        #expect(rejected[SMEBackend.backendIdentifier] != nil)
    }
}

import Foundation

extension CalibrationProfile {
    /// An empty profile for this host/build: discovery can use capabilities but cannot claim
    /// measured prices. Supply an explicit profile when calibrated selection is wanted.
    public static var unmeasured: CalibrationProfile {
        CalibrationProfile(
            machine: HardwareProbe.machineModel,
            osBuild: HardwareProbe.string("kern.osversion") ?? "unknown",
            capturedAt: Date().ISO8601Format(), backends: [:])
    }
}

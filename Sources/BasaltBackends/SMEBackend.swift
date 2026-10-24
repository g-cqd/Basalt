public import BasaltCore

/// Reserved discovery name, not a compute implementation. Hardware feature flags alone cannot
/// make this provider usable; a real port needs implemented and validated streaming-mode kernels.
public enum SMEBackend: ProbeableBackend {
    public static let backendIdentifier: BackendIdentifier = "cpu.sme"
    public static let baseFeatureName = "FEAT_SME"
    public static let extendedFeatureName = "FEAT_SME2"

    public static func probe(calibration: CalibrationProfile) -> BackendAvailability {
        let name = "hw.optional.arm.\(baseFeatureName)"
        let value = HardwareProbe.integer(name).map { String($0) } ?? "absent"
        return .unavailable(
            reason: "SME kernels are not implemented; \(name)=\(value) on "
                + "\(HardwareProbe.machineModel) (\(HardwareProbe.cpuBrand))")
    }
}

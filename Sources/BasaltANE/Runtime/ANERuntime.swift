import BasaltCore
import CBasaltANE

import func Darwin.sysctlbyname

/// Every path into the private framework goes through this check first: an absent framework, a renamed class, or a fused-off engine reports itself as an unavailable backend instead of crashing on a message send to nil.
public enum ANERuntime {
    public enum Availability: Sendable, Equatable {
        case available

        case frameworkUnavailable(String)

        /// It loaded, but a class this bridge drives is missing — how an OS update that renamed a private class presents itself.
        case interfaceChanged(String)

        case deviceAbsent(String)

        public var reason: String? {
            switch self {
                case .available: nil
                case .frameworkUnavailable(let detail): "framework unavailable: \(detail)"
                case .interfaceChanged(let detail): "interface changed: \(detail)"
                case .deviceAbsent(let detail): "device absent: \(detail)"
            }
        }
    }

    /// Cheap after the first call: only the first `dlopen`s the framework and matches an IO service,
    /// and verifies the private Objective-C bridge selectors & type encodings once through `Abysm`
    /// (roadmap 0005 / ADR-0002 drift canary).
    public static var availability: Availability {
        let code = basalt_ane_probe()
        guard code != 0 else {
            let report = cachedContractAudit
            guard report.coreBridgeValid else {
                return .interfaceChanged(report.failures.joined(separator: "; "))
            }
            return .available
        }
        let detail = unsafe String(cString: basalt_ane_probe_detail())
        switch code {
            case 1: return .frameworkUnavailable(detail)
            case 2: return .interfaceChanged(detail)
            default: return .deviceAbsent(detail)
        }
    }

    private static let cachedContractAudit: ANERuntimeContract.AuditReport = ANERuntimeContract.audit()

    public static var isAvailable: Bool { availability == .available }

    /// Deliberately not a refusal: constraints are what one compiler accepted on one build, so the honest response to a mismatch is to try and say so in the provenance — a compile failure is a clean, early, legible error.
    public static var osBuild: String { sysctlString("kern.osversion") ?? "unknown" }

    public static var buildWarning: String? {
        let build = osBuild
        guard build != ANEGraphConstraints.verifiedBuild else { return nil }
        return "constraints verified on \(ANEGraphConstraints.verifiedBuild), running \(build)"
    }
}

private func sysctlString(_ name: String) -> String? {
    var size = 0
    guard unsafe sysctlbyname(name, nil, &size, nil, 0) == 0, size > 0 else { return nil }
    var buffer = [UInt8](repeating: 0, count: size)
    guard unsafe sysctlbyname(name, &buffer, &size, nil, 0) == 0 else { return nil }
    // `sysctl` counts the trailing NUL inside the size it reports.
    return String(decoding: buffer.prefix(while: { $0 != 0 }), as: UTF8.self)
}

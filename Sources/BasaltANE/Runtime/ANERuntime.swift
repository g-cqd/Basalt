import BasaltCore
import CBasaltANE

/// Whether this machine can run a compiled region, and why not when it cannot.
///
/// Every path into the private framework goes through this check first, so a
/// machine without it — a build where the classes were renamed, a part whose
/// neural engine is fused off, a future OS that removed the entry point — gets
/// an unavailable backend and a sentence explaining it, rather than a crash on
/// the first message send to nil.
///
/// The probe is the reason this package builds and its tests pass on hardware
/// that cannot run any of it.
public enum ANERuntime {
    /// What the probe found.
    public enum Availability: Sendable, Equatable {
        case available

        /// `AppleNeuralEngine.framework` could not be loaded.
        case frameworkUnavailable(String)

        /// It loaded, but a class this bridge drives is not in it — which is how
        /// an OS update that renamed them will present itself.
        case interfaceChanged(String)

        /// No neural engine in the IO registry.
        case deviceAbsent(String)

        /// The sentence to put in a log or a capability provenance string.
        public var reason: String? {
            switch self {
            case .available: nil
            case .frameworkUnavailable(let detail): "framework unavailable: \(detail)"
            case .interfaceChanged(let detail): "interface changed: \(detail)"
            case .deviceAbsent(let detail): "device absent: \(detail)"
            }
        }
    }

    /// Asks the machine, once per process.
    ///
    /// - Complexity: O(1) after the first call; the first `dlopen`s the
    ///   framework and matches an IO service.
    public static var availability: Availability {
        let code = basalt_ane_probe()
        guard code != 0 else { return .available }
        let detail = unsafe String(cString: basalt_ane_probe_detail())
        switch code {
        case 1: return .frameworkUnavailable(detail)
        case 2: return .interfaceChanged(detail)
        default: return .deviceAbsent(detail)
        }
    }

    /// Whether a compiled region can be run here at all.
    public static var isAvailable: Bool { availability == .available }

    /// The running OS build, so a mismatch against the build these constraints
    /// were verified on can be reported rather than assumed away.
    ///
    /// Deliberately not a reason to refuse. The constraints are what one
    /// compiler accepted on one build; a later one will accept more or fewer,
    /// and the honest response to a mismatch is to try and to say so in the
    /// provenance, because a compile failure is a clean, early, legible error.
    public static var osBuild: String { sysctlString("kern.osversion") ?? "unknown" }

    /// A note for a capability provenance string when the build has moved on.
    public static var buildWarning: String? {
        let build = osBuild
        guard build != ANEGraphConstraints.verifiedBuild else { return nil }
        return "constraints verified on \(ANEGraphConstraints.verifiedBuild), running \(build)"
    }
}

/// Reads a string `sysctl`.
///
/// `BasaltBackends.HardwareProbe` already does this, and this target
/// deliberately does not depend on that one: it is the package guaranteed free
/// of private API, and an edge from here to there would put this target's name
/// in its graph. Six lines are cheaper than the coupling, and duplicating them
/// is the smaller of the two mistakes available.
private func sysctlString(_ name: String) -> String? {
    var size = 0
    guard unsafe sysctlbyname(name, nil, &size, nil, 0) == 0, size > 0 else { return nil }
    var buffer = [UInt8](repeating: 0, count: size)
    guard unsafe sysctlbyname(name, &buffer, &size, nil, 0) == 0 else { return nil }
    // `sysctl` counts the trailing NUL inside the size it reports.
    return String(decoding: buffer.prefix(while: { $0 != 0 }), as: UTF8.self)
}

import func Darwin.sysctlbyname

import Darwin

/// Runtime answers about the machine, read from `sysctl`.
///
/// Backends probe rather than assume, because the assumptions do not survive
/// one hardware generation. M4 removed the AMX coprocessor and added SME, and
/// the two are mutually exclusive: a binary that assumes AMX because it is
/// arm64 traps on an M4, and a binary that assumes SME because it is Apple
/// silicon never runs on the M1 this engine was measured on.
///
/// **Why this lives in the core rather than beside a backend.** It answers
/// questions ``BackendCapabilities`` is made of — how much memory may be
/// resident, how many independent units there are — and every backend target
/// that is not the GPU has to ask them. Keeping it here means a matrix or BLAS
/// backend does not have to link the correctness oracle to find out what machine
/// it is on.
public enum HardwareProbe {
    /// Reads an integer `sysctl`.
    ///
    /// - Returns: `nil` when the name does not exist, which for a
    ///   `hw.optional.*` feature flag is itself the answer: an OS that has never
    ///   heard of the feature is running on hardware that does not have it.
    ///
    /// The two-call form is the documented contract for `sysctlbyname` — first
    /// to learn the size, then to read — and the size check exists because a
    /// name can exist with a width this function cannot represent.
    public static func integer(_ name: String) -> Int? {
        var size = 0
        guard unsafe sysctlbyname(name, nil, &size, nil, 0) == 0, size > 0, size <= 8 else {
            return nil
        }
        var value: UInt64 = 0
        guard unsafe sysctlbyname(name, &value, &size, nil, 0) == 0 else { return nil }
        return Int(bitPattern: UInt(value))
    }

    /// Reads a string `sysctl`.
    public static func string(_ name: String) -> String? {
        var size = 0
        guard unsafe sysctlbyname(name, nil, &size, nil, 0) == 0, size > 0 else { return nil }
        var buffer = [UInt8](repeating: 0, count: size)
        guard unsafe sysctlbyname(name, &buffer, &size, nil, 0) == 0 else { return nil }
        // `sysctl` returns the trailing NUL inside the reported size; keeping it
        // would put a U+0000 on the end of every model string.
        return String(decoding: buffer.prefix(while: { $0 != 0 }), as: UTF8.self)
    }

    /// Whether an optional ARM feature is present.
    ///
    /// `hw.optional.*` flags report 1 when present, 0 when the OS knows the
    /// feature but the silicon lacks it, and are absent entirely on older
    /// systems. All three cases mean the same thing to a caller, so they
    /// collapse to a Bool here.
    public static func hasARMFeature(_ feature: String) -> Bool {
        integer("hw.optional.arm.\(feature)") == 1
    }

    /// Marketing-ish model string, e.g. `Apple M1`.
    public static var cpuBrand: String { string("machdep.cpu.brand_string") ?? "unknown" }

    /// Machine identifier, e.g. `MacBookPro17,1`.
    public static var machineModel: String { string("hw.model") ?? "unknown" }

    /// Physical cores in the highest-performance cluster.
    ///
    /// `perflevel0` is the fastest level; on this machine it is the four
    /// P-cores. A backend pinned to the matrix coprocessor cares about this
    /// number even though it will only use one thread of it, because the
    /// coprocessor is per-cluster.
    public static var performanceCoreCount: Int { integer("hw.perflevel0.physicalcpu") ?? 1 }

    /// Independent clusters at `perflevel0`, at least 1.
    ///
    /// Derived rather than assumed, because it is the number that decides how
    /// many matrix workers a machine can profitably run: the coprocessor block
    /// is shared per cluster, so a part with two performance clusters has two
    /// blocks and a part with one has one. `cpusperl2` is the cores that share
    /// an L2, which on every Apple part so far is exactly a cluster.
    ///
    /// This machine reports 4 physical cores and 4 per L2, so: one cluster.
    /// An M1 Ultra reports 16 and 4, so: four.
    public static var performanceClusterCount: Int {
        let cores = performanceCoreCount
        guard let perCluster = integer("hw.perflevel0.cpusperl2"), perCluster > 0 else { return 1 }
        return Swift.max(1, cores / perCluster)
    }

    /// Physical cores in the efficiency cluster, 0 on a machine without one.
    ///
    /// Recorded, and deliberately not used for matrix work: the E-cluster's
    /// coprocessor block measured about 8.9x weaker than the P-cluster's, so
    /// spilling matrix work onto it costs more in scheduling than it returns.
    public static var efficiencyCoreCount: Int { integer("hw.perflevel1.physicalcpu") ?? 0 }

    /// Total physical cores.
    public static var physicalCoreCount: Int { integer("hw.physicalcpu") ?? 1 }

    /// Installed memory in bytes.
    public static var physicalMemoryBytes: Int { integer("hw.memsize") ?? 0 }
}

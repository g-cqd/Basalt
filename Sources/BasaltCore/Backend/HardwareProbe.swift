import Darwin

public enum HardwareProbe {
    /// `nil` means the sysctl doesn't exist — for `hw.optional.*` flags, that itself means the hardware lacks the feature. Two-call form (size, then value) is `sysctlbyname`'s documented contract.
    public static func integer(_ name: String) -> Int? {
        var size = 0
        guard unsafe sysctlbyname(name, nil, &size, nil, 0) == 0, size > 0, size <= 8 else {
            return nil
        }
        var value: UInt64 = 0
        guard unsafe sysctlbyname(name, &value, &size, nil, 0) == 0 else { return nil }
        return Int(bitPattern: UInt(value))
    }

    public static func string(_ name: String) -> String? {
        var size = 0
        guard unsafe sysctlbyname(name, nil, &size, nil, 0) == 0, size > 0 else { return nil }
        var buffer = [UInt8](repeating: 0, count: size)
        guard unsafe sysctlbyname(name, &buffer, &size, nil, 0) == 0 else { return nil }
        // `sysctl` includes the trailing NUL in its reported size — dropped here, or every string would end in U+0000.
        return String(decoding: buffer.prefix(while: { $0 != 0 }), as: UTF8.self)
    }

    /// `hw.optional.*` flags report 1 (present), 0 (OS knows it, silicon doesn't have it), or are absent (older OS) — all three collapse to `false` here.
    public static func hasARMFeature(_ feature: String) -> Bool {
        integer("hw.optional.arm.\(feature)") == 1
    }

    public static var cpuBrand: String { string("machdep.cpu.brand_string") ?? "unknown" }

    public static var machineModel: String { string("hw.model") ?? "unknown" }

    public static var performanceCoreCount: Int { integer("hw.perflevel0.physicalcpu") ?? 1 }

    /// `cpusperl2` (cores sharing an L2) has, on every Apple part so far, been exactly one cluster — that equivalence is what this division assumes.
    public static var performanceClusterCount: Int {
        let cores = performanceCoreCount
        guard let perCluster = integer("hw.perflevel0.cpusperl2"), perCluster > 0 else { return 1 }
        return Swift.max(1, cores / perCluster)
    }

    public static var efficiencyCoreCount: Int { integer("hw.perflevel1.physicalcpu") ?? 0 }

    public static var physicalCoreCount: Int { integer("hw.physicalcpu") ?? 1 }

    public static var physicalMemoryBytes: Int { integer("hw.memsize") ?? 0 }
}

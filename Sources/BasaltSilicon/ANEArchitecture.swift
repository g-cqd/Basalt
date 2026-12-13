/// MIL opset version targeted across Apple Neural Engine generations (`docs/domain/ane/0012`).
public enum ANEMILOpset: String, Sendable, Equatable, Hashable, Comparable {
    case ios15
    case ios16
    case ios17
    case ios18
    case ios19

    private var order: Int {
        switch self {
            case .ios15: 15
            case .ios16: 16
            case .ios17: 17
            case .ios18: 18
            case .ios19: 19
        }
    }

    public static func < (lhs: Self, rhs: Self) -> Bool { lhs.order < rhs.order }
}

/// Complete Apple Neural Engine hardware ISA lineage from A11 (2017) through M6 / A20 / Watch S11+
/// (`docs/domain/ane/0012`).
public enum ANEISAGeneration: String, Sendable, Equatable, Hashable {
    case legacyA11 = "ane-h10-a11"
    case legacyA12 = "ane-h11-a12"
    case legacyA13 = "ane-h12-a13"
    case watchM10 = "ane-m10"
    case gen13 = "ane-h13"
    case gen14 = "ane-h14"
    case gen15 = "ane-h15"
    case gen16 = "ane-h16"
    case watchM11 = "ane-m11"
    case gen17 = "ane-h17"
    case gen18Phone = "ane-h18"
    case gen18Mac19 = "ane-h18g-h19"
    case watchM12 = "ane-m12"
    case unknown

    /// Classifies an empirically observed `0xBEEFFACE` HWX `cpusubtype` (`cputype == 0x80`).
    public static func classify(hwxSubtype: UInt32) -> Self {
        switch hwxSubtype {
            case 0x00: .watchM10
            case 0x04: .gen13
            case 0x05: .gen14
            case 0x06: .gen15
            case 0x07: .gen16
            case 0x08: .watchM11
            case 0x09: .gen17
            case 0x0a: .gen18Phone
            case 0x0b: .gen18Mac19
            case 0x11: .watchM12
            default: .unknown
        }
    }
}

/// Hardware specification for an Apple Neural Engine target from A11 (`h10`, 2017) through M6 (`h18g`),
/// A20 (`h19`), and Apple Watch S11+ (`m12`).
public struct ANEArchitecture: Sendable, Equatable, Hashable {
    public let name: String
    public let canonicalTarget: String
    public let hwxSubtype: UInt32?
    public let isaGeneration: ANEISAGeneration
    public let cores: Int
    public let recommendedOpset: ANEMILOpset
    public let supportsNativeSiLU: Bool
    public let supportsNativeINT8: Bool
    public let supportsNativeINT4: Bool
    public let supportsDirectPrecompiledHWX: Bool

    public var supportsOfflineANECCompile: Bool { hwxSubtype != nil }

    private static func legacy(_ name: String, _ gen: ANEISAGeneration, cores: Int) -> Self {
        Self(
            name: name, canonicalTarget: name, hwxSubtype: nil, isaGeneration: gen, cores: cores,
            recommendedOpset: .ios15, supportsNativeSiLU: false, supportsNativeINT8: false,
            supportsNativeINT4: false, supportsDirectPrecompiledHWX: false
        )
    }

    private static func modern(
        _ name: String,
        canon: String? = nil,
        sub: UInt32,
        gen: ANEISAGeneration,
        cores: Int = 16,
        opset: ANEMILOpset = .ios18
    ) -> Self {
        let isWatch = gen == .watchM10 || gen == .watchM11 || gen == .watchM12
        let hasQuant = gen != .watchM10
        let directHWX = !isWatch && gen != .gen13
        return Self(
            name: name, canonicalTarget: canon ?? name, hwxSubtype: sub, isaGeneration: gen,
            cores: cores, recommendedOpset: opset, supportsNativeSiLU: true,
            supportsNativeINT8: hasQuant, supportsNativeINT4: hasQuant, supportsDirectPrecompiledHWX: directHWX
        )
    }

    public static let known: [Self] = [
        legacy("h10", .legacyA11, cores: 2),
        legacy("h11", .legacyA12, cores: 8),
        legacy("h12", .legacyA13, cores: 8),
        modern("m10", sub: 0x00, gen: .watchM10, cores: 2, opset: .ios16),
        modern("h13", sub: 0x04, gen: .gen13),
        modern("h13g", sub: 0x04, gen: .gen13),
        modern("h13s", canon: "h13g", sub: 0x04, gen: .gen13),
        modern("h13d", canon: "h13g", sub: 0x04, gen: .gen13),
        modern("h13c", canon: "h13g", sub: 0x04, gen: .gen13, cores: 32),
        modern("h14", sub: 0x05, gen: .gen14),
        modern("h14g", sub: 0x05, gen: .gen14),
        modern("h14s", canon: "h14g", sub: 0x05, gen: .gen14),
        modern("h14d", canon: "h14g", sub: 0x05, gen: .gen14),
        modern("h14c", sub: 0x05, gen: .gen14, cores: 32),
        modern("h15", sub: 0x06, gen: .gen15),
        modern("h15g", sub: 0x06, gen: .gen15),
        modern("h15s", canon: "h15g", sub: 0x06, gen: .gen15),
        modern("h15d", canon: "h15g", sub: 0x06, gen: .gen15),
        modern("h15c", sub: 0x06, gen: .gen15, cores: 32),
        modern("h16", sub: 0x07, gen: .gen16),
        modern("h16g", sub: 0x07, gen: .gen16),
        modern("h16s", sub: 0x07, gen: .gen16),
        modern("h16c", sub: 0x07, gen: .gen16, cores: 32),
        modern("m11", sub: 0x08, gen: .watchM11, cores: 4),
        modern("h17", sub: 0x09, gen: .gen17, opset: .ios19),
        modern("h17g", sub: 0x09, gen: .gen17, opset: .ios19),
        modern("h17s", sub: 0x09, gen: .gen17, opset: .ios19),
        modern("h17d", sub: 0x09, gen: .gen17, opset: .ios19),
        modern("h17c", sub: 0x09, gen: .gen17, cores: 32, opset: .ios19),
        modern("h18", sub: 0x0a, gen: .gen18Phone, opset: .ios19),
        modern("h18g", sub: 0x0b, gen: .gen18Mac19, opset: .ios19),
        modern("h19", sub: 0x0b, gen: .gen18Mac19, opset: .ios19),
        modern("m12", sub: 0x11, gen: .watchM12, cores: 4, opset: .ios19)
    ]

    public static func named(_ name: String) -> Self? {
        known.first { $0.name == name.lowercased() }
    }
}

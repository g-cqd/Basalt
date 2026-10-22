import BasaltCore

public import struct Foundation.Data

public struct MILProgram: Sendable, Equatable {
    public let text: String

    public let weights: Data

    /// In surface-index order — ASCII byte order of the MIL identifier, not declaration order: main(zulu, alpha) computing zulu - alpha with 5 on surface 0 and 2 on surface 1 returns -3, because alpha sorts first.
    public let inputs: [MILBinding]

    public let outputs: [MILBinding]

    public init(text: String, weights: Data, inputs: [MILBinding], outputs: [MILBinding]) {
        self.text = text
        self.weights = weights
        self.inputs = inputs
        self.outputs = outputs
    }

    public var constantByteCount: Int { weights.count }
}

public struct MILBinding: Sendable, Equatable {
    public let name: String

    /// Decides the surface index (ASCII sort of this string, not `name`) — two names whose mangling collides could swap surfaces, so mangling guarantees uniqueness, not just legality.
    public let milIdentifier: String

    public let layout: ANETensorLayout

    public var byteCount: Int { layout.elementCount * 2 }

    /// Larger than `byteCount` whenever the innermost extent isn't a multiple of 32 fp16 elements — true for every single-token decode step.
    public var surfaceByteCount: Int { layout.surfaceByteCount }

    public init(name: String, milIdentifier: String, layout: ANETensorLayout) {
        self.name = name
        self.milIdentifier = milIdentifier
        self.layout = layout
    }

    /// UTF-8 byte order, not String's `<` (Unicode-aware) — must match the compiler's C-style sort exactly, verified with Zb/_a/aC/B1 sorting to B1/Zb/_a/aC.
    static func precedes(_ first: MILBinding, _ second: MILBinding) -> Bool {
        var left = first.milIdentifier.utf8.makeIterator()
        var right = second.milIdentifier.utf8.makeIterator()
        while true {
            switch (left.next(), right.next()) {
                case (nil, nil): return false
                case (nil, _): return true
                case (_, nil): return false
                case (let leftByte?, let rightByte?):
                    if leftByte != rightByte { return leftByte < rightByte }
            }
        }
    }
}

struct MILSymbolTable {
    private var assigned: [String: String] = [:]
    private var taken: Set<String> = []

    init(reserving reserved: [String]) {
        taken = Set(reserved)
    }

    mutating func identifier(for name: String) -> String {
        if let existing = assigned[name] { return existing }
        var candidate = Self.sanitise(name)
        if taken.contains(candidate) {
            var suffix = 2
            while taken.contains("\(candidate)_\(suffix)") { suffix += 1 }
            candidate = "\(candidate)_\(suffix)"
        }
        taken.insert(candidate)
        assigned[name] = candidate
        return candidate
    }

    mutating func temporary(_ stem: String) -> String {
        var candidate = Self.sanitise(stem)
        var suffix = 0
        while taken.contains(candidate) {
            suffix += 1
            candidate = "\(Self.sanitise(stem))_\(suffix)"
        }
        taken.insert(candidate)
        return candidate
    }

    private static func sanitise(_ name: String) -> String {
        var result = ""
        result.reserveCapacity(name.count + 1)
        for character in name.unicodeScalars {
            let isLegal =
                (character >= "a" && character <= "z") || (character >= "A" && character <= "Z")
                || (character >= "0" && character <= "9") || character == "_"
            result.unicodeScalars.append(isLegal ? character : "_")
        }
        if result.isEmpty { return "v" }
        let first = result.unicodeScalars[result.unicodeScalars.startIndex]
        if first >= "0" && first <= "9" { return "v" + result }
        return result
    }
}

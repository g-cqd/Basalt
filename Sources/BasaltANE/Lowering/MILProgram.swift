import BasaltCore

import struct Foundation.Data

/// A lowered region: the MIL text, the packed constants, and the order the
/// runtime must bind buffers in.
///
/// Produced entirely without touching the accelerator, which is the point — the
/// hard part of this backend is the lowering, and a lowering that can only be
/// tested by running it is a lowering nobody will change. Every rule in
/// ``MILLowering`` is checked against a golden string in the test target, on a
/// machine that may have no accelerator at all.
public struct MILProgram: Sendable, Equatable {
    /// The program text, as the compiler will see it.
    public let text: String

    /// Constants, packed in the layout ``ANEWeightsBlob`` documents.
    public let weights: Data

    /// Graph input names in the order the procedure's signature declares them.
    ///
    /// The runtime binds buffers by index, so this array *is* the calling
    /// convention. Keeping it beside the text means the two cannot drift.
    public let inputs: [MILBinding]

    /// Graph output names in the order the procedure returns them.
    public let outputs: [MILBinding]

    public init(text: String, weights: Data, inputs: [MILBinding], outputs: [MILBinding]) {
        self.text = text
        self.weights = weights
        self.inputs = inputs
        self.outputs = outputs
    }

    /// Bytes of resident constant this region compiles in.
    public var constantByteCount: Int { weights.count }
}

/// One edge of a compiled region, and how many bytes the runtime must give it.
public struct MILBinding: Sendable, Equatable {
    /// The name the graph used, not the mangled MIL identifier — callers bind by
    /// the name they wrote.
    public let name: String

    /// The accepted layout this edge was classified as.
    public let layout: ANETensorLayout

    /// Bytes of fp16 storage this edge needs.
    ///
    /// Boundary tensors are fp16 and nothing else compiles, so this is exactly
    /// two per element rather than a lookup on a data type.
    public var byteCount: Int { layout.elementCount * 2 }

    public init(name: String, layout: ANETensorLayout) {
        self.name = name
        self.layout = layout
    }
}

/// Assigns each graph value a legal, unique MIL identifier.
///
/// Model tensor names are `blk.0.attn_q.weight`; MIL identifiers are not. The
/// mangling is deterministic and order-dependent, so the same graph always
/// lowers to the same text — which is what makes a golden test meaningful and
/// what lets a compiled region be cached by the hash of its text.
struct MILSymbolTable {
    private var assigned: [String: String] = [:]
    private var taken: Set<String> = []

    /// Identifiers MIL itself uses for the small literal constants this lowering
    /// emits, reserved so a graph value named `pt` cannot collide with one.
    init(reserving reserved: [String]) {
        taken = Set(reserved)
    }

    /// The MIL identifier for a graph value, assigning one on first sight.
    ///
    /// - Complexity: O(*name length*) amortised; the collision loop runs at most
    ///   once per already-taken candidate and candidates are unique by suffix.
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

    /// A fresh identifier not tied to any graph value, for an intermediate a
    /// multi-statement lowering needs.
    ///
    /// - Complexity: O(1) amortised.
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

    /// Reduces a name to the characters a MIL identifier may contain.
    ///
    /// Everything outside `[A-Za-z0-9_]` becomes `_`, and a name that would
    /// start with a digit gains a leading `v`. Lossy by design — uniqueness is
    /// restored by the collision suffix, not by the mangling.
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

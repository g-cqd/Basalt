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

    /// Graph inputs **in surface-index order**, which is ASCII byte order of
    /// their MIL identifier — *not* the order the signature declares them.
    ///
    /// This is the calling convention, and it is not the one the text suggests.
    /// Measured: a procedure `main(zulu, alpha)` computing `zulu - alpha`, given
    /// 5 on surface 0 and 2 on surface 1, returns **-3**. The compiler binds
    /// `alpha` to surface 0 because `alpha` sorts first, and the declaration
    /// order is decoration.
    ///
    /// Nothing says so, and a region with one input and one output — which is
    /// every example anyone publishes — cannot reveal it. The first thing it
    /// breaks is an attention block returning `q`, `k` and `v`, which come back
    /// as `k`, `q`, `v` and produce output that is wrong in a way no shape check
    /// can catch.
    public let inputs: [MILBinding]

    /// Graph outputs in surface-index order. Same rule, same reason.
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
    /// The name the graph used. Callers bind by the name they wrote.
    public let name: String

    /// The mangled identifier in the emitted text.
    ///
    /// Carried because it, not ``name``, decides which surface index this edge
    /// gets: the compiler sorts liveins and liveouts into ASCII byte order of
    /// this string. Two graph values whose names differ only in a character the
    /// mangling flattens can therefore swap surfaces, which is why the mangling
    /// guarantees uniqueness rather than merely legality.
    public let milIdentifier: String

    /// The accepted layout this edge was classified as.
    public let layout: ANETensorLayout

    /// Bytes the caller's densely-packed tensor occupies.
    ///
    /// Boundary tensors are fp16 and nothing else compiles, so this is exactly
    /// two per element rather than a lookup on a data type.
    public var byteCount: Int { layout.elementCount * 2 }

    /// Bytes the IOSurface behind this edge must be allocated with.
    ///
    /// Larger than ``byteCount`` whenever the innermost extent is not a multiple
    /// of 32 fp16 elements, because the hardware pads each row to 64 bytes. A
    /// decode step is one token wide and is therefore always in that case.
    public var surfaceByteCount: Int { layout.surfaceByteCount }

    public init(name: String, milIdentifier: String, layout: ANETensorLayout) {
        self.name = name
        self.milIdentifier = milIdentifier
        self.layout = layout
    }

    /// Orders bindings the way the compiler assigns surface indices.
    ///
    /// ASCII byte order, established by feeding it four names chosen so that
    /// byte order and case-insensitive order disagree — `Zb`, `_a`, `aC`, `B1`
    /// come back as `B1`, `Zb`, `_a`, `aC`, which is byte order and nothing
    /// else. Spelled over UTF-8 bytes rather than with `String`'s `<`, because
    /// that one is Unicode-aware and this one must match a C sort exactly.
    ///
    /// - Complexity: O(*shorter name*).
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

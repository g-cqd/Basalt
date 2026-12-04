public import AemiRegex
public import BasaltCore

/// Byte-level regex grammar powered by `AemiRegex`'s POPL 2025 RE# symbolic derivative engine
/// (Varatalu, Veanes & Ernits, 2025: intersection `&`, complement `~`, and lookarounds in linear time).
///
/// Conforms to `ByteGrammar`, plugging straight into `GrammarConstraint<RegexGrammar>` (XGrammar 64-bit
/// bitset masking) AND `GrammarDrafter<RegexGrammar>` (zero-bandwidth GaaD speculative drafting) so any
/// regex constraint — including intersection/complement rules — enforces exact byte-level output with
/// zero backtracking and zero ReDoS risk.
public struct RegexGrammar: ByteGrammar, Hashable, Sendable {
    public let root: SymbolicRegex

    public init(_ regex: SymbolicRegex) {
        self.root = regex.eliminatingLookaheads()
    }

    /// Convenience builder matching an exact UTF-8 literal.
    public static func literal(_ text: String) -> Self { Self(.literal(text)) }

    /// Convenience builder matching a single ASCII digit `[0-9]`.
    public static var digit: Self {
        Self(.byteSet(SymbolicRegex.ByteMask256(bytes: Array(UInt8(ascii: "0") ... UInt8(ascii: "9")))))
    }

    public var initialState: SymbolicRegex { root }

    public func step(_ state: SymbolicRegex, _ byte: UInt8) -> SymbolicRegex? {
        let next = state.derivative(by: byte)
        return next == .emptySet ? nil : next
    }

    public func isComplete(_ state: SymbolicRegex) -> Bool {
        state.isNullable
    }
}

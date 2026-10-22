/// Decides which token identifiers may legally follow what a generation has already emitted, as a mask over the logits. Applied last in the decode loop, after penalties — applying a bonus after the mask could resurrect a forbidden token.
public protocol DecodingConstraint: Sendable {
    /// Not a filter: forbidden entries become `-infinity`, others keep their value. Throws (not all-`-infinity`) when nothing is allowed.
    func mask(_ logits: inout [Float]) throws(EngineError)

    /// Throws if `token` wasn't allowed — the caller sampled from an unmasked row.
    mutating func advance(to token: Int) throws(EngineError)

    var isComplete: Bool { get }

    /// A non-`nil` answer promises `mask` sets exactly these identifiers to `-infinity` (and nothing else), `advance` never changes the set, and `isComplete` never becomes true.
    var invariantlyForbidden: Set<Int>? { get }
}

extension DecodingConstraint {
    public var invariantlyForbidden: Set<Int>? { nil }
}

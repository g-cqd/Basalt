// What `--ignore-eos` has to mean for two engines to be doing the same work.
//
// Split from `BasaltRun.swift` because it is not a feature of the engine; it is
// a term this driver needs in order to be comparable to the one it is measured
// against.
import BasaltCore

/// Forbids a fixed set of token identifiers for the whole generation.
///
/// **The asymmetry this removes, and how it hid.** `bench.py` passes
/// `--ignore-eos` to both engines so that each does the same fixed amount of
/// work — a terminator that ends one run early would otherwise leave the two
/// runs incomparable. But the flag meant two different things. llama.cpp's
/// `--ignore-eos` *suppresses* the token: it is documented as implying
/// `--logit-bias EOS-inf`, so end-of-sequence is never chosen and the model
/// continues with its second choice. This driver's meant only "do not stop
/// here", so end-of-sequence stayed samplable, and a greedy decode that reached
/// it emitted it and then emitted it again for every remaining step.
///
/// On the one architecture the harness used to cover that never came up:
/// SmolLM2 on a 795-token prompt does not reach end-of-sequence inside 64
/// tokens, so six MATCH lines never touched it. The first checkpoint that did —
/// a `gemma-2b-it` on the same prompt, whose greedy answer *is* end-of-sequence
/// at that point — reported DIVERGES with 64 `<eos>` on one side and ordinary
/// prose on the other. Both engines were right; the flag was not. Worse than
/// the false alarm is the direction it can fail in: a divergence caused by an
/// engine reaching end-of-sequence for a *wrong* reason would have been read
/// the same way and blamed on this.
///
/// Implemented as a ``DecodingConstraint`` rather than as a change to
/// ``GenerationOptions`` because the decode loop already applies a mask, applies
/// it last, and guarantees nothing downstream can lift a masked token back —
/// which is exactly the guarantee a logit bias of negative infinity gives.
struct SuppressedTokens: DecodingConstraint {
    private let forbidden: Set<Int>

    init(_ forbidden: Set<Int>) {
        self.forbidden = forbidden
    }

    /// Never. A constraint that completed would stop the generation, which is
    /// the opposite of what suppressing a terminator is for.
    var isComplete: Bool { false }

    /// - Throws: ``EngineError/malformedField(_:)`` if suppression would leave
    ///   nothing to sample, which is a dead end the caller has to hear about
    ///   rather than a row of negative infinities to take an argmax over.
    /// - Complexity: O(*suppressed*), not O(*vocabulary*).
    func mask(_ logits: inout [Float]) throws(EngineError) {
        guard forbidden.count < logits.count else {
            throw EngineError.malformedField("every token is suppressed")
        }
        for token in forbidden where logits.indices.contains(token) {
            logits[token] = -.infinity
        }
    }

    /// Nothing to advance: the set does not depend on what has been emitted.
    mutating func advance(to token: Int) throws(EngineError) {}

    /// The set, unchanging — which is the whole of what this constraint is, and
    /// what lets a chained decode skip these identifiers on the device instead
    /// of flattening them on the host several steps after it would have to.
    var invariantlyForbidden: Set<Int>? { forbidden }
}

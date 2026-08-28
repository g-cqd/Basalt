/// Where a token run begins; a decoder cannot infer this from ids alone, so the caller states it — llama.cpp's own distinction, unified here.
public enum DecodingPosition: Sendable, Hashable {
    /// llama.cpp `detokenize` (commit `c060ca9`): `bool remove_space = add_space_prefix` is handed to `token_to_piece` as `lstrip` and cleared after the first token, so at most one leading 0x20 is removed, only from the run's first token — the inverse of `tokenize` prefixing one space at document start and after every special token.
    case documentStart

    /// llama.cpp's incremental path (`common_token_to_piece`, used by llama-cli/llama-server) always calls with `lstrip = 0`: a generated token never carries the tokenizer's prefix space, so nothing is ever removed.
    case continuation
}

/// Implements llama.cpp's `remove_space`, gated by `add_space_prefix` (this type's `vocabularyPrefixesSpace`): a one-shot budget, not a per-call flag, spent on the first token and never refilled — shared by both decode paths so they cannot drift apart.
struct PrefixSpaceBudget: Sendable {
    private var unspent: Bool

    init(_ position: DecodingPosition, vocabularyPrefixesSpace: Bool) {
        unspent = vocabularyPrefixesSpace && position == .documentStart
    }

    /// Spent unconditionally on the run's first call, even when that token contributed no bytes — skipping the spend when suppressed would leave the budget for the next token, which is wrong.
    mutating func spend(on bytes: inout [UInt8]) {
        guard unspent else { return }
        if bytes.first == 0x20 { bytes.removeFirst() }
        unspent = false
    }
}

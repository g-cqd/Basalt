/// Where in a document a run of tokens begins.
///
/// **The one thing a decoder cannot infer from its input.** A SentencePiece
/// vocabulary spells a space `▁` and the space is *part of the piece*, so the
/// bytes of `▁Hello` are ` Hello` wherever that token appears. Exactly one of
/// those spaces is not the model's: the one the tokenizer put in front of the
/// text before encoding it. Whether the first token handed to a decoder carries
/// that space or a space the model itself chose depends on where the run starts
/// in the document, and nothing about the ids says which.
///
/// So the caller states it. That is not a Basalt invention — it is llama.cpp's
/// own shape, unified. See ``DecodingPosition/documentStart`` for the rule and
/// the source it was settled against.
public enum DecodingPosition: Sendable, Hashable {
    /// These tokens begin a document, so the first leading space among them is
    /// the tokenizer's and comes back off.
    ///
    /// **llama.cpp's rule, at `c060ca9`.** `llama_vocab::impl::detokenize`
    /// opens with
    ///
    /// ```c
    /// // remove the leading space
    /// bool remove_space = add_space_prefix;
    /// ```
    ///
    /// hands `remove_space` to `token_to_piece` as its `lstrip` argument, and
    /// clears it after the first token of the call — whatever that token turns
    /// out to be. `lstrip` removes *at most one* 0x20 from the front of the
    /// already-unescaped piece. So: **the first token of a decode may lose one
    /// leading space; no other token may.**
    ///
    /// It is the exact inverse of what the tokenizer did. `llama_vocab::impl::
    /// tokenize` runs the SentencePiece path with
    ///
    /// ```c
    /// bool is_prev_special = true;  // prefix with space if first token
    /// ...
    /// // prefix with space if previous is special
    /// if (add_space_prefix && is_prev_special) { text = ' '; }
    /// ```
    ///
    /// — one space at the start of the document, and one after every special
    /// token. The detokenizer takes back only the first, which is why
    /// `detokenize` spends its budget on the token at index zero even when that
    /// token is a suppressed control token: a space that follows a special token
    /// is one the tokenizer would also have inserted mid-document, so it belongs
    /// to the text. The `remove_special` branch makes the same choice explicitly
    /// — dropping a leading BOS sets `remove_space = false` rather than moving
    /// the budget onto the piece behind it.
    ///
    /// This is the default because it is what `llama_detokenize` does, and
    /// because it is what makes `decode(encode(text))` return `text`: the space
    /// was added by *encoding* and is not in the caller's text.
    case documentStart

    /// These tokens resume a document that has already been decoded, so every
    /// space in them is the model's and all of them are kept.
    ///
    /// **This is the case that ships.** llama.cpp's own incremental path —
    /// `common_token_to_piece`, which is what `llama-cli` and `llama-server`
    /// print generated tokens with — calls
    /// `llama_token_to_piece(vocab, token, buf, size, 0 /* lstrip */, special)`.
    /// The budget is zero, always: a generated token continues the prompt, so
    /// none of its spaces are the tokenizer's.
    ///
    /// A chat UI is entirely made of this case. Every reply the model streams
    /// follows a rendered prompt, so treating it as a document start eats the
    /// first space of the first piece — invisible on a byte-level-BPE
    /// vocabulary, which spells its own spaces, and wrong on every
    /// SentencePiece one.
    case continuation
}

/// llama.cpp's `remove_space`: permission to remove one leading space, spent on
/// the first token of a decode and never refilled.
///
/// A budget rather than a flag because that is what the original is — it is
/// cleared unconditionally after the first `token_to_piece`, not after the first
/// token that produced bytes. Written once here and used by both decoders, so
/// the whole-sequence path and the incremental path cannot drift: the failure
/// this type exists to prevent is precisely two implementations of one rule.
struct PrefixSpaceBudget: Sendable {
    /// Whether the allowance is still to be spent.
    private var unspent: Bool

    /// - Parameters:
    ///   - position: where the run begins.
    ///   - vocabularyPrefixesSpace: ``TextTokenizer/prefixesSpace``, which is
    ///     llama.cpp's `add_space_prefix`. A vocabulary that never adds a space
    ///     has none to take back, whatever the position.
    init(_ position: DecodingPosition, vocabularyPrefixesSpace: Bool) {
        unspent = vocabularyPrefixesSpace && position == .documentStart
    }

    /// Spends the allowance against `bytes`, which must hold nothing but the
    /// run's first token.
    ///
    /// Call once per token from the front of the run: it is a no-op after the
    /// first call and after a vocabulary that prefixes nothing, and it is
    /// deliberately spent even when the first token contributed no bytes at all.
    ///
    /// - Complexity: O(*n*) in `bytes` on the one call that spends it, from the
    ///   shift; O(1) on every other.
    mutating func spend(on bytes: inout [UInt8]) {
        guard unspent else { return }
        if bytes.first == 0x20 { bytes.removeFirst() }
        unspent = false
    }
}

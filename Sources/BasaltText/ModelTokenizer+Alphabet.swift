public import BasaltCore

extension ModelTokenizer {
    /// What every ordinary token writes, as bytes, for a decoding constraint.
    ///
    /// These are the tokenizer's own pieces, decoded the way its model decodes them: a byte-level vocabulary's
    /// `Ġ` is a space and its byte tokens are single bytes, and a SentencePiece `▁` is a space. A checkpoint
    /// header's token strings used as UTF-8 get none of that right, which left every token containing a space, and
    /// every byte token, unreachable under a constraint.
    ///
    /// Control tokens are left out on purpose. A token absent from an alphabet is never allowed by any
    /// constraint, so a constrained run cannot write `<|endoftext|>` into the middle of a document, or stop
    /// early on a terminator the grammar did not ask for.
    ///
    /// - Parameter logitWidth: How many logits the model produces, when that exceeds the vocabulary: embedding
    ///   tables are often padded to a round number, and the extra rows have no spelling.
    /// - Returns: The spelling of every ordinary token, over a vocabulary as wide as the model's logits.
    /// - Throws: ``EngineError`` if the spellings do not form a valid alphabet.
    public func tokenAlphabet(logitWidth: Int? = nil) throws(EngineError) -> TokenAlphabet {
        let width = Swift.max(logitWidth ?? vocabularySize, vocabularySize)
        var spellings: [Int: [UInt8]] = [:]
        spellings.reserveCapacity(vocabularySize)
        var bytes: [UInt8] = []
        for identifier in 0 ..< vocabularySize where !specialTokens.control.contains(identifier) {
            bytes.removeAll(keepingCapacity: true)
            appendBytes(of: identifier, to: &bytes)
            if !bytes.isEmpty { spellings[identifier] = bytes }
        }
        return try TokenAlphabet(spellings: spellings, vocabularySize: width)
    }
}

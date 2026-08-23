/// Every token's exact bytes, in one buffer.
///
/// Detokenisation is a byte problem wearing a string costume. A vocabulary
/// entry is a `String`, but what the token *stands for* is a byte sequence that
/// may be half a character — a three-byte CJK scalar routinely arrives as two
/// tokens — so any decoder that turns each token into a `String` on its own has
/// already substituted U+FFFD before the caller can join them. This holds the
/// bytes and never the intermediate strings, which is what makes
/// ``TokenStreamDecoder`` able to be exactly right.
///
/// One flat `[UInt8]` with an offset table rather than 49,152 arrays: the whole
/// SmolLM2 vocabulary is 330 KB of bytes here against roughly 2 MB as separate
/// allocations, it is contiguous so a decode walks cache lines instead of
/// chasing pointers, and it is built once at load.
struct TokenPieces: Sendable {
    /// Every piece, concatenated.
    private let storage: [UInt8]

    /// `count + 1` offsets into ``storage``; token *i* is
    /// `storage[bounds[i]..<bounds[i + 1]]`.
    private let bounds: [Int]

    /// Tokens in the vocabulary.
    var count: Int { bounds.count - 1 }

    /// Decodes every token once.
    ///
    /// - Parameters:
    ///   - tokens: The vocabulary, in id order.
    ///   - encoding: How ``tokens`` spell bytes.
    ///   - literals: Ids whose text is itself and not encoded — control and
    ///     user-defined tokens such as `<|im_start|>`. Left out of `encoding`
    ///     because a byte-level alphabet has no spelling for them and a
    ///     SentencePiece one would turn the `▁` in `<start▁of▁turn>` into
    ///     spaces.
    /// - Throws: ``TokenizerError/malformedVocabulary(_:)`` naming the token
    ///   that does not decode.
    /// - Complexity: O(*n*) in vocabulary bytes.
    init(
        tokens: [String], encoding: PieceEncoding, literals: Set<Int>
    ) throws(TokenizerError) {
        var storage: [UInt8] = []
        // Vocabulary entries average six or seven bytes across every checkpoint
        // this reads; reserving eight makes the build one allocation.
        storage.reserveCapacity(tokens.count * 8)
        var bounds: [Int] = [0]
        bounds.reserveCapacity(tokens.count + 1)
        for (identifier, token) in tokens.enumerated() {
            if literals.contains(identifier) {
                storage.append(contentsOf: token.utf8)
            } else {
                try encoding.appendBytes(of: token, to: &storage)
            }
            bounds.append(storage.count)
        }
        self.storage = storage
        self.bounds = bounds
    }

    /// Appends the bytes token `identifier` stands for.
    ///
    /// An id outside the vocabulary appends nothing. A sampler that produces
    /// one is a bug elsewhere, and emitting a replacement character for it
    /// would put that bug in the model's output rather than in a log.
    ///
    /// - Complexity: O(*n*) in the token's bytes.
    func appendBytes(of identifier: Int, to bytes: inout [UInt8]) {
        guard identifier >= 0, identifier < count else { return }
        // A slice, not a copy: the bytes are read straight out of the flat
        // buffer and the only allocation in a decode is the caller's.
        bytes.append(contentsOf: storage[bounds[identifier]..<bounds[identifier + 1]])
    }
}

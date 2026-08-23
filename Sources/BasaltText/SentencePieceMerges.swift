/// Recovers a ranked merge table from a SentencePiece vocabulary that ships
/// only scores.
///
/// Two conversion routes produce a GGUF `llama` vocabulary and they carry
/// different things. A file converted from a Hugging Face `tokenizer.json`
/// keeps the merge table verbatim; a file converted from a `tokenizer.model`
/// protobuf keeps the per-piece scores and no merges at all, because
/// SentencePiece's own encoder does not use a merge table — it repeatedly joins
/// the adjacent pair with the best score.
///
/// The second kind still has to be encodable. The route taken here is the one
/// `transformers` takes when it converts a slow SentencePiece tokenizer into a
/// fast one: every piece that can be split into two pieces that are themselves
/// in the vocabulary contributes a merge, and the merges are ranked by the
/// score of the piece they build. That is not an approximation of the merge
/// table Hugging Face ships — it is the function that *produced* it, so a
/// vocabulary run through this and a vocabulary whose merges were shipped agree.
///
/// - Note: Checked against `TinyLlama-1.1B-Chat-v1.0`, whose GGUF carries both:
///   the recovered table and the shipped one hold exactly the same 61,249 pairs.
enum SentencePieceMerges {
    /// Derives ranked merges from a scored vocabulary.
    ///
    /// Everything here works on bytes rather than on `String`, for two reasons
    /// that both produce a wrong table rather than a crash. Swift compares
    /// strings by canonical equivalence, so a precomposed `é` and a decomposed
    /// `é` — which are *different vocabulary entries* — would look up as one.
    /// And a split has to fall between code points, not between grapheme
    /// clusters: `transformers` splits `"▁ह ै"`-shaped pieces between the
    /// consonant and the combining vowel sign, and Swift's `Character` view has
    /// no index there.
    ///
    /// - Parameters:
    ///   - tokens: The vocabulary, in id order.
    ///   - scores: One score per token. Higher wins.
    ///   - excluding: Ids that are not text — control, byte and unknown tokens
    ///     — which must not become merge operands. Without this the byte
    ///     tokens `<0x3C>`…`<0x3E>` would let `<0x…>` be built by merging, and
    ///     any piece containing `<` would tokenise differently.
    /// - Returns: Merges best-first.
    /// - Complexity: O(*n* · *L*²) for *n* pieces of average byte length *L*:
    ///   every split point of every piece is looked up, and a lookup hashes the
    ///   piece. Roughly two million byte-hashes for a 32,000-piece vocabulary.
    static func derive(
        tokens: [String], scores: [Float], excluding excluded: Set<Int>
    ) -> [(String, String)] {
        let pieces = tokens.map { Array($0.utf8) }
        var identifiers: [ArraySlice<UInt8>: Int] = [:]
        identifiers.reserveCapacity(pieces.count)
        for (identifier, piece) in pieces.enumerated() where !excluded.contains(identifier) {
            identifiers[piece[...]] = identifier
        }

        var candidates: [Candidate] = []
        candidates.reserveCapacity(pieces.count * 8)
        for (identifier, piece) in pieces.enumerated() where !excluded.contains(identifier) {
            let start = candidates.count
            for split in piece.indices.dropFirst() where !Self.isContinuation(piece[split]) {
                guard let left = identifiers[piece[..<split]],
                    let right = identifiers[piece[split...]]
                else { continue }
                candidates.append(
                    Candidate(
                        split: split, score: scores[identifier], built: identifier,
                        left: left, right: right, rank: 0))
            }
            // Within one built piece the operand ids order the merges, and the
            // position after that ordering makes the final comparator total —
            // so the result does not depend on whether `sort` is stable.
            candidates[start...].sort { ($0.left, $0.right) < ($1.left, $1.right) }
            for offset in start..<candidates.count { candidates[offset].rank = offset - start }
        }

        // Best score first; ties by the id of the piece built, which is
        // ascending frequency order in every SentencePiece vocabulary and the
        // only ordering available when a converter has flattened the scores to
        // zero.
        candidates.sort {
            if $0.score != $1.score { return $0.score > $1.score }
            if $0.built != $1.built { return $0.built < $1.built }
            return $0.rank < $1.rank
        }
        return candidates.map { candidate in
            let piece = pieces[candidate.built]
            return (
                String(decoding: piece[..<candidate.split], as: UTF8.self),
                String(decoding: piece[candidate.split...], as: UTF8.self)
            )
        }
    }

    /// One merge, with everything needed to rank it deterministically.
    ///
    /// The pieces are referred to by id and split offset rather than carried as
    /// strings: a 32,000-piece vocabulary yields sixty thousand candidates, and
    /// materialising two strings for each before the sort would allocate a
    /// hundred and twenty thousand times to throw most of them away.
    private struct Candidate {
        let split: Int
        let score: Float
        /// The id of the piece this builds, so that two pieces with equal
        /// scores — which is every piece in a file whose converter flattened
        /// them — still rank in vocabulary order.
        let built: Int
        let left: Int
        let right: Int
        var rank: Int
    }

    /// Whether `byte` continues a scalar rather than starting one, and so is
    /// not a place a piece may be cut.
    ///
    /// - Complexity: O(1).
    private static func isContinuation(_ byte: UInt8) -> Bool {
        byte & 0b1100_0000 == 0b1000_0000
    }
}

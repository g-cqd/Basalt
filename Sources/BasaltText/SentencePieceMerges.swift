/// A tokenizer.model-converted GGUF keeps only per-piece scores, not merges (SentencePiece's own encoder has no merge table — it repeatedly joins the best-scoring adjacent pair), unlike a tokenizer.json-converted one, which keeps the merge table verbatim.
/// This is transformers' own slow-to-fast conversion algorithm, not an approximation of it: every piece splittable into two in-vocabulary pieces contributes a merge ranked by the built piece's score — verified against TinyLlama-1.1B-Chat-v1.0, where the recovered and shipped tables hold exactly the same 61,249 pairs.
enum SentencePieceMerges {
    /// Works on bytes, not String: Swift compares strings by canonical equivalence, so precomposed and decomposed é (different vocabulary entries) would look up as one, and a split must fall between code points, not grapheme clusters — transformers splits "▁ह ै"-shaped pieces between the consonant and its combining vowel sign, where Swift's Character view has no index.
    /// `excluding` keeps byte/control/unknown ids out of merge operands: without it, byte tokens `<0x3C>`…`<0x3E>` would let `<0x…>` be built by merging, changing how any piece containing `<` tokenizes.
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
            // Within one built piece, operand ids order the merges, and the position after that ordering makes the final comparator total, so the result doesn't depend on whether sort is stable.
            candidates[start...].sort { ($0.left, $0.right) < ($1.left, $1.right) }
            for offset in start ..< candidates.count { candidates[offset].rank = offset - start }
        }

        // Best score first, ties by built-piece id: ascending id is ascending frequency order in every SentencePiece vocabulary, and the only ordering available when a converter has flattened all scores to zero.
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

    private struct Candidate {
        let split: Int
        let score: Float
        let built: Int
        let left: Int
        let right: Int
        var rank: Int
    }

    private static func isContinuation(_ byte: UInt8) -> Bool {
        byte & 0b1100_0000 == 0b1000_0000
    }
}

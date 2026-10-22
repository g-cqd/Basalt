import BasaltCore
import BasaltFormats
import Testing

@testable import BasaltText

/// The recovery path, checked against a table that was not recovered.
///
/// A GGUF file converted from a `tokenizer.model` protobuf ships scores and no
/// merges, and this module rebuilds the merges from the scores. That is only
/// safe if the rebuild is the same function that produced the merge tables
/// Hugging Face publishes — so it is checked against one.
@Suite("SentencePiece merge recovery")
struct SentencePieceMergesTests {
    @Test func `a recovered table holds exactly the pairs the shipped one holds`() throws {
        let url = try ModelFixtures.require(
            ModelFixtures.sentencePieceGGUF, "the SentencePiece fixture; see ModelFixtures")
        let vocabulary = try GGUFVocabulary(metadata: try GGUFFormat.load(at: url).metadata)
        #expect(!vocabulary.merges.isEmpty, "the fixture must ship a table to compare against")

        // This checkpoint's converter flattened every score to zero, so the
        // ordering the pieces themselves carry stands in: a SentencePiece
        // vocabulary is written best-piece-first, which makes the id the rank.
        let scores = (0 ..< vocabulary.tokens.count).map { -Float($0) }
        let recovered = SentencePieceMerges.derive(
            tokens: vocabulary.tokens, scores: scores,
            excluding: vocabulary.literalIdentifiers.union(
                Self.byteIdentifiers(of: vocabulary)))

        #expect(recovered.count == vocabulary.merges.count)
        #expect(
            Set(recovered.map { "\($0.0)\u{0}\($0.1)" })
                == Set(vocabulary.merges.map { "\($0.0)\u{0}\($0.1)" }))
    }

    @Test func `a piece that cannot be split from two other pieces contributes nothing`() {
        // "ab" splits into "a" and "b"; "xy" cannot, because neither half is in
        // the vocabulary. Only the first is a merge.
        let merges = SentencePieceMerges.derive(
            tokens: ["a", "b", "ab", "xy"], scores: [3, 2, 1, 0], excluding: [])
        #expect(merges.count == 1)
        #expect(merges.first?.0 == "a")
        #expect(merges.first?.1 == "b")
    }

    @Test func `merges rank by the score of the piece they build, best first`() {
        let merges = SentencePieceMerges.derive(
            tokens: ["a", "b", "c", "bc", "abc"], scores: [0, 0, 0, -9, -1], excluding: [])
        // "abc" scores higher than "bc", so it merges first even though it is
        // built out of the piece that merges second.
        #expect(merges.map(\.0) == ["a", "b"])
        #expect(merges.map(\.1) == ["bc", "c"])
    }

    @Test func `excluded ids never become merge operands`() {
        // Without the exclusion, the byte token `<0x3C>` spelling `<` would let
        // `<unk>` be built by merging, and every angle bracket in a prompt
        // would tokenise differently.
        let tokens = ["<unk>", "<", "unk>", "a"]
        let unrestricted = SentencePieceMerges.derive(
            tokens: tokens, scores: [0, 0, 0, 0], excluding: [])
        #expect(unrestricted.count == 1)

        let restricted = SentencePieceMerges.derive(
            tokens: tokens, scores: [0, 0, 0, 0], excluding: [0])
        #expect(restricted.isEmpty)
    }

    @Test func `the same vocabulary always recovers the same order`() {
        // Ties are broken to a total order rather than left to the sort, so two
        // runs cannot disagree about a rank.
        let tokens = ["a", "b", "c", "ab", "bc", "abc", "aab", "aa"]
        let scores = [Float](repeating: 0, count: tokens.count)
        let first = SentencePieceMerges.derive(tokens: tokens, scores: scores, excluding: [])
        let second = SentencePieceMerges.derive(tokens: tokens, scores: scores, excluding: [])
        #expect(first.map(\.0) == second.map(\.0))
        #expect(first.map(\.1) == second.map(\.1))
    }

    static func byteIdentifiers(of vocabulary: GGUFVocabulary) -> Set<Int> {
        var identifiers: Set<Int> = []
        for (identifier, type) in vocabulary.tokenTypes.enumerated() where type == .byte {
            identifiers.insert(identifier)
        }
        return identifiers
    }
}

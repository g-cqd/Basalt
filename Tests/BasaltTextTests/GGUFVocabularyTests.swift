import BasaltCore
import BasaltFormats
import Foundation
import Testing

@testable import BasaltText

@Suite("GGUF vocabularies")
struct GGUFVocabularyTests {
    // MARK: - Refusing rather than approximating

    @Test(arguments: [
        ("bert", "bert (WordPiece)"),
        ("t5", "t5 (Unigram)"),
        ("rwkv", "rwkv (trie)"),
        ("plamo2", "plamo2 (Aho-Corasick)"),
        ("no_vocab", "no_vocab (no vocabulary)"),
        ("something-new", "something-new")
    ])
    func `a vocabulary model this module does not implement is refused by name`(
        declared: String, reported: String
    ) {
        var metadata = ModelMetadata()
        metadata[GGUFVocabulary.Key.model] = .string(declared)
        metadata[GGUFVocabulary.Key.tokens] = .array([.string("a")])

        #expect(throws: TokenizerError.unsupportedVocabularyModel(reported)) {
            try GGUFVocabulary(metadata: metadata)
        }
    }

    #if HuggingFaceTokenizers
        @Test(arguments: ["some-new-family", "olmo", "falcon", "phi-2"])
        func `an unknown split rule is refused, because guessing it changes every id`(
            declared: String
        ) throws {
            // The tokens and merges could be word-perfect and the ids would still
            // be wrong, so this refuses at the point where the information is
            // missing rather than at the point where the output is bad. `olmo` and
            // `falcon` are in the list because they *look* like families already
            // covered and are not: OLMo 2 spells Llama 3's regex with `Removed`
            // and `invert` instead of `Isolated`, and Falcon runs four stages.
            #expect(throws: TokenizerError.unsupportedPreTokenizer(declared)) {
                try ModelTokenizer(ggufMetadata: Self.byteLevelMetadata(pre: declared))
            }
        }

        @Test func `a byte-level file that states no split at all is refused, not defaulted`() throws {
            // llama.cpp selects a fallback here and prints that generation quality
            // will be degraded. A vocabulary that cannot say how it splits cannot
            // be tokenised correctly by anyone.
            var metadata = Self.byteLevelMetadata(pre: nil)
            #expect(throws: TokenizerError.unsupportedPreTokenizer(GGUFPreTokenizer.defaultName)) {
                try ModelTokenizer(ggufMetadata: metadata)
            }
            // And a file that does state one builds.
            metadata[GGUFVocabulary.Key.pre] = .string("gpt-2")
            #expect(throws: Never.self) { try ModelTokenizer(ggufMetadata: metadata) }
        }

        static func byteLevelMetadata(pre: String?) -> ModelMetadata {
            var metadata = ModelMetadata()
            metadata[GGUFVocabulary.Key.model] = .string("gpt2")
            if let pre { metadata[GGUFVocabulary.Key.pre] = .string(pre) }
            metadata[GGUFVocabulary.Key.tokens] = .array([.string("a"), .string("b")])
            metadata[GGUFVocabulary.Key.merges] = .array([.string("a b")])
            return metadata
        }

    #endif

    @Test func `a header with no tokenizer names the key it wanted`() {
        #expect(throws: TokenizerError.missingVocabulary(key: GGUFVocabulary.Key.model)) {
            try GGUFVocabulary(metadata: ModelMetadata())
        }
    }

    @Test func `a merge that names no pair is dropped and counted, as llama_cpp does`() throws {
        // llama.cpp stores such an entry as the pair `("", "")`, which never
        // matches; dropping it is the same behaviour and keeps the remaining
        // merges in the same relative order, which is all a rank is. Counted
        // rather than ignored so a file full of them is visible.
        var metadata = ModelMetadata()
        metadata[GGUFVocabulary.Key.model] = .string("gpt2")
        metadata[GGUFVocabulary.Key.tokens] = .array([.string("a"), .string("b")])
        metadata[GGUFVocabulary.Key.merges] = .array([
            .string("ab"), .string("a b"), .string("b a")
        ])

        let vocabulary = try GGUFVocabulary(metadata: metadata)
        #expect(vocabulary.degenerateMergeCount == 1)
        #expect(vocabulary.merges.map(\.0) == ["a", "b"])
        #expect(vocabulary.merges.map(\.1) == ["b", "a"])
    }

    @Test func `a score table of the wrong length is refused, not truncated`() {
        var metadata = ModelMetadata()
        metadata[GGUFVocabulary.Key.model] = .string("llama")
        metadata[GGUFVocabulary.Key.tokens] = .array([.string("a"), .string("b")])
        metadata[GGUFVocabulary.Key.scores] = .array([.float(1)])

        #expect(throws: TokenizerError.self) { try GGUFVocabulary(metadata: metadata) }
    }

    @Test func `a merge whose left piece is a space still splits correctly`() throws {
        // The separator is found from index 1, so `"  x"` is `" "` + `"x"` and
        // not `""` + `" x"`.
        var metadata = ModelMetadata()
        metadata[GGUFVocabulary.Key.model] = .string("gpt2")
        metadata[GGUFVocabulary.Key.tokens] = .array([.string(" "), .string("x")])
        metadata[GGUFVocabulary.Key.merges] = .array([.string("  x")])

        let vocabulary = try GGUFVocabulary(metadata: metadata)
        #expect(vocabulary.merges.count == 1)
        #expect(vocabulary.merges.first?.0 == " ")
        #expect(vocabulary.merges.first?.1 == "x")
    }

    #if HuggingFaceTokenizers
        // MARK: - A byte-level checkpoint, read out of a real file

        @Test func `SmolLM2's embedded vocabulary builds a tokenizer of the stated size`() throws {
            let tokenizer = try Self.smolLM2()
            #expect(tokenizer.vocabularySize == 49_152)
            // Every id in range has bytes, and the width matches the model's own
            // output layer, so a logits vector and the vocabulary agree.
            let weights = try GGUFFormat.load(
                at: try ModelFixtures.require(ModelFixtures.gguf("Q4_0"), "run the fixture download"))
            #expect(weights.architecture.vocabularySize == tokenizer.vocabularySize)
        }

        @Test func `the special ids come from the header rather than from a guess`() throws {
            let tokenizer = try Self.smolLM2()
            let special = tokenizer.specialTokens
            #expect(special.beginOfSequence == 1)
            #expect(special.endOfSequence == 2)
            #expect(special.unknown == 0)
            #expect(special.padding == 2)
            #expect(tokenizer.token(for: 1) == "<|im_start|>")
            #expect(tokenizer.token(for: 2) == "<|im_end|>")
            // SmolLM2 sets `add_bos_token` false, and a tokenizer that ignored that
            // would put `<|im_start|>` in front of every prompt.
            #expect(!special.prependsBeginOfSequence)
        }

        @Test func `the terminator set holds the ids that end a turn, not only the declared one`()
            throws
        {
            let tokenizer = try Self.smolLM2()
            // `<|im_end|>` ends the turn and is declared; `<|endoftext|>` ends the
            // document and is not declared anywhere as an EOS, so a loop that
            // trusted `eos_token_id` alone would run past it.
            #expect(tokenizer.specialTokens.terminates(2))
            #expect(tokenizer.specialTokens.terminates(0))
            #expect(!tokenizer.specialTokens.terminates(3))
        }

        @Test func `control tokens are classified as markup and ordinary tokens are not`() throws {
            let tokenizer = try Self.smolLM2()
            #expect(tokenizer.specialTokens.control.contains(1))
            #expect(tokenizer.specialTokens.control.contains(2))
            // 17 added tokens in this checkpoint, all of them special.
            #expect(tokenizer.specialTokens.control.count == 17)
        }

        // MARK: - A SentencePiece checkpoint

        @Test func `TinyLlama's SentencePiece vocabulary decodes metaspace and byte fallback`() throws {
            let tokenizer = try Self.tinyLlama()
            #expect(tokenizer.vocabularySize == 32_000)
            #expect(tokenizer.specialTokens.beginOfSequence == 1)
            #expect(tokenizer.specialTokens.endOfSequence == 2)
            #expect(tokenizer.specialTokens.unknown == 0)
            // A SentencePiece checkpoint that does not say otherwise begins a
            // sequence with BOS, which llama.cpp also assumes.
            #expect(tokenizer.specialTokens.prependsBeginOfSequence)

            // `▁` is a space and `<0xNN>` is one byte, and both are properties of
            // the pieces rather than of the merge table. Checked on the bytes and
            // not through `decode`, which also takes the metaspace prefix back off
            // and would hide a piece that decoded to nothing.
            #expect(Self.bytes(of: "▁the", in: tokenizer) == Array(" the".utf8))
            #expect(Self.bytes(of: "<0x0A>", in: tokenizer) == [0x0A])
            #expect(Self.bytes(of: "<0x41>", in: tokenizer) == [0x41])
            #expect(Self.bytes(of: "<s>", in: tokenizer) == Array("<s>".utf8))
        }

        @Test func `a SentencePiece byte token decodes to its byte, not to its spelling`() throws {
            let tokenizer = try Self.tinyLlama()
            // Text outside the vocabulary is spelled byte by byte, and the bytes
            // must reassemble into the character rather than into six-character
            // escape sequences.
            let text = "🜁"
            let identifiers = tokenizer.encode(text, addingSpecialTokens: false)
            #expect(identifiers.count > 1)
            #expect(tokenizer.decode(identifiers) == text)
        }

        // MARK: - A SentencePiece checkpoint that adds no space

        @Test func `a vocabulary that turns off the space prefix does not get one anyway`() throws {
            // Gemma sets `add_space_prefix` false. Encoding it through the path
            // Llama needs shifts the first token of every string — plausibly, and
            // permanently, because the ids are still valid and the text still
            // decodes.
            let tokenizer = try Self.gemma()
            #expect(tokenizer.vocabularySize == 262_144)
            #expect(!tokenizer.prefixesSpace)
            #expect(tokenizer.decode(tokenizer.encode("Hello", addingSpecialTokens: false)) == "Hello")
        }

        @Test func `a vocabulary this large states an end-of-turn its own types miss`() throws {
            let tokenizer = try Self.gemma()
            // The file types `<eos>` as ordinary text and names only
            // `<end_of_turn>` as its EOS, so a terminator set built from the
            // declared id and the control tokens would let generation run past it.
            #expect(tokenizer.specialTokens.endOfSequence == 106)
            let endOfSequence = try #require(tokenizer.identifier(for: "<eos>"))
            #expect(tokenizer.specialTokens.terminates(endOfSequence))
        }

    #endif

    @Test func `merges the file cannot express are dropped, not fatal`() throws {
        // Four of this checkpoint's 514,906 merges carry no separator. llama.cpp
        // records them as an empty pair that never matches; refusing instead
        // would reject the whole model.
        let url = try ModelFixtures.require(
            ModelFixtures.largeSentencePieceGGUF, "the large SentencePiece fixture")
        let vocabulary = try GGUFVocabulary(metadata: try GGUFFormat.load(at: url).metadata)
        #expect(vocabulary.degenerateMergeCount == 4)
        #expect(vocabulary.merges.count == 514_902)
    }

    // MARK: - Helpers

    /// The bytes the vocabulary entry spelled `token` stands for.
    static func bytes(of token: String, in tokenizer: some TextTokenizer) -> [UInt8] {
        guard let identifier = tokenizer.identifier(for: token) else { return [] }
        var bytes: [UInt8] = []
        tokenizer.appendBytes(of: identifier, to: &bytes)
        return bytes
    }

    #if HuggingFaceTokenizers
        static func smolLM2(_ quantisation: String = "Q4_0") throws -> ModelTokenizer {
            let url = try ModelFixtures.require(
                ModelFixtures.gguf(quantisation), "run the fixture download")
            return try ModelTokenizer(weights: try GGUFFormat.load(at: url))
        }

        static func gemma() throws -> ModelTokenizer {
            let url = try ModelFixtures.require(
                ModelFixtures.largeSentencePieceGGUF, "the large SentencePiece fixture")
            return try ModelTokenizer(weights: try GGUFFormat.load(at: url))
        }

        static func tinyLlama() throws -> ModelTokenizer {
            let url = try ModelFixtures.require(
                ModelFixtures.sentencePieceGGUF, "the SentencePiece fixture; see ModelFixtures")
            return try ModelTokenizer(weights: try GGUFFormat.load(at: url))
        }
    #endif
}

#if HuggingFaceTokenizers
    import BasaltCore
    import Foundation
    import Testing

    @testable import BasaltText

    /// A decoding constraint is only as good as its idea of what each token writes. These check the alphabet the
    /// tokenizer hands it against the tokenizer's own encoder, which is the only independent witness there is.
    @Suite("Token alphabet")
    struct TokenAlphabetTests {
        /// Text that has broken byte-level tokenizers: spaces, runs of them, newlines and tabs, non-ASCII at two,
        /// three and four bytes, digits, and punctuation that a pre-tokenizer splits on.
        private static let samples = [
            "hello world", "  two  spaces ", "line\nbreak\ttab", "naïve café", "日本語のテキスト", "😀 emoji 🎉",
            "{\"name\": \"Ada\", \"age\": 36}", "x = a + b * (c - d)", "3.14159 and 1e-9", "don't stop", "", " "
        ]

        /// Joined, the alphabet's spellings of the ids an encoder produces are exactly the text's bytes. This is the
        /// property a constraint relies on: that the tokens it allows spell what the model will have written.
        @Test func `the spellings of an encoded text are that text's bytes`() throws {
            let tokenizer = try GGUFVocabularyTests.smolLM2()
            let alphabet = try tokenizer.tokenAlphabet()
            for text in Self.samples {
                let identifiers = tokenizer.encode(text, addingSpecialTokens: false)
                let written = identifiers.flatMap { alphabet.spelling(of: $0) }
                #expect(written == Array(text.utf8), "\(text.debugDescription) round-trips to \(written.count) bytes")
            }
        }

        @Test func `a token that starts with a space is reachable, which the header's strings could not spell`() throws
        {
            let tokenizer = try GGUFVocabularyTests.smolLM2()
            let alphabet = try tokenizer.tokenAlphabet()
            let spaced = (0 ..< tokenizer.vocabularySize).filter { alphabet.spelling(of: $0).first == 0x20 }
            #expect(spaced.count > 1000, "only \(spaced.count) tokens begin with a space")
            let the = try #require(tokenizer.encode(" the", addingSpecialTokens: false).first)
            #expect(alphabet.spelling(of: the) == Array(" the".utf8))
            // And the raw header string is not that: a byte-level vocabulary spells its space as `Ġ`.
            #expect(tokenizer.token(for: the)?.hasPrefix(" ") == false, "the fixture's strings already spell a space")
        }

        @Test func `no control token is ever allowed by any constraint`() throws {
            let tokenizer = try GGUFVocabularyTests.smolLM2()
            let alphabet = try tokenizer.tokenAlphabet()
            #expect(!tokenizer.specialTokens.control.isEmpty)
            for identifier in tokenizer.specialTokens.control {
                #expect(alphabet.spelling(of: identifier).isEmpty, "control token \(identifier) has a spelling")
            }
            for terminator in tokenizer.specialTokens.terminators {
                #expect(alphabet.spelling(of: terminator).isEmpty, "terminator \(terminator) has a spelling")
            }
        }

        @Test func `padded embedding rows have no spelling and the width is the model's`() throws {
            let tokenizer = try GGUFVocabularyTests.smolLM2()
            let padded = tokenizer.vocabularySize + 64
            let alphabet = try tokenizer.tokenAlphabet(logitWidth: padded)
            #expect(alphabet.vocabularySize == padded)
            #expect((tokenizer.vocabularySize ..< padded).allSatisfy { alphabet.spelling(of: $0).isEmpty })
            // A width below the vocabulary is raised to it rather than dropping real tokens.
            #expect(try tokenizer.tokenAlphabet(logitWidth: 10).vocabularySize == tokenizer.vocabularySize)
        }

        @Test func `a SentencePiece vocabulary spells its word-start marker as a space`() throws {
            let tokenizer = try GGUFVocabularyTests.tinyLlama()
            let alphabet = try tokenizer.tokenAlphabet()
            let spaced = (0 ..< tokenizer.vocabularySize).filter { alphabet.spelling(of: $0).first == 0x20 }
            #expect(spaced.count > 1000, "only \(spaced.count) tokens begin with a space")
            for identifier in tokenizer.specialTokens.control {
                #expect(alphabet.spelling(of: identifier).isEmpty)
            }
        }
    }

#endif

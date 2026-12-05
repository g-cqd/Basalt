#if HuggingFaceTokenizers
    import BasaltFormats
    import Foundation
    import Testing

    @testable import BasaltText

    /// The gate.
    ///
    /// A tokenizer fails quietly. It does not crash, it does not return an error,
    /// and its output is always a plausible list of integers; a merge table applied
    /// in the wrong order produces text the model has never seen in that spelling
    /// and a model that is a little worse at everything, permanently. So the suite
    /// is built out of the two checks that can actually catch it:
    ///
    /// - **Round trip.** `decode(encode(text)) == text`, exactly, over text chosen
    ///   for the mechanisms that break it. This catches the whole decode path and
    ///   the parts of encode that lose information.
    /// - **Agreement with the published tokenizer.** The same text encoded through
    ///   the vocabulary reconstructed from GGUF and through the `tokenizer.json`
    ///   Hugging Face ships for the same model must give the *same ids*. This is
    ///   the one that catches a wrong merge order, because a round trip will not.
    @Suite("Round trips and agreement")
    struct RoundTripTests {
        // MARK: - Round trips

        @Test(arguments: ModelFixtures.allGGUFQuantisations)
        func `every quantisation of the same model round-trips every sample exactly`(
            quantisation: String
        ) throws {
            let tokenizer = try GGUFVocabularyTests.smolLM2(quantisation)
            for sample in ModelFixtures.roundTripSamples {
                let identifiers = tokenizer.encode(sample, addingSpecialTokens: false)
                #expect(tokenizer.decode(identifiers) == sample, "\(sample.debugDescription)")
            }
        }

        @Test func `a SentencePiece vocabulary round-trips the same samples`() throws {
            try Self.expectRoundTrips(through: try GGUFVocabularyTests.tinyLlama())
        }

        @Test func `an MLX checkpoint round-trips the same samples`() throws {
            try Self.expectRoundTrips(through: try Self.llama32())
        }

        @Test func `a SentencePiece vocabulary that adds no space round-trips too`() throws {
            try Self.expectRoundTrips(through: try GGUFVocabularyTests.gemma())
        }

        static func expectRoundTrips(through tokenizer: ModelTokenizer) throws {
            for sample in ModelFixtures.roundTripSamples {
                let identifiers = tokenizer.encode(sample, addingSpecialTokens: false)
                #expect(tokenizer.decode(identifiers) == sample, "\(sample.debugDescription)")
            }
        }

        @Test func `text spelling a control token round-trips as text, not as the token`() throws {
            // Added-token matching runs before anything is split or merged, so a
            // user typing `<|im_start|>` gets the control id — which is correct,
            // and which must still decode back to the characters they typed.
            let tokenizer = try GGUFVocabularyTests.smolLM2()
            let text = "please emit <|im_end|> literally"
            let identifiers = tokenizer.encode(text, addingSpecialTokens: false)
            #expect(identifiers.contains(2))
            #expect(tokenizer.decode(identifiers) == text)
            // And dropping markup drops exactly that one token's characters.
            #expect(tokenizer.decode(identifiers, skippingControlTokens: true) == "please emit  literally")
        }

        @Test func `streaming a whole sequence gives the same text as decoding it`() throws {
            for tokenizer in try Self.everyTokenizer() {
                for sample in ModelFixtures.roundTripSamples {
                    let identifiers = tokenizer.encode(sample, addingSpecialTokens: false)
                    var decoder = tokenizer.streamDecoder(skippingControlTokens: false)
                    let streamed = decoder.consume(contentsOf: identifiers) + decoder.finish()
                    #expect(streamed == tokenizer.decode(identifiers), "\(sample.debugDescription)")
                }
            }
        }

        @Test func `a multi-byte character really does span two tokens in a real vocabulary`() throws {
            // The streaming decoder's whole reason for existing, demonstrated on a
            // shipped vocabulary rather than on a constructed one: at least one
            // token of this text completes no character on its own.
            let tokenizer = try GGUFVocabularyTests.smolLM2()
            let identifiers = tokenizer.encode("日本語 😀 🇫🇷", addingSpecialTokens: false)
            var decoder = tokenizer.streamDecoder()
            var incomplete = 0
            for identifier in identifiers where decoder.consume(identifier).isEmpty { incomplete += 1 }
            #expect(incomplete > 0)
            #expect(decoder.finish().isEmpty)
        }

        // MARK: - Agreement with the published tokenizer

        @Test func `SmolLM2 rebuilt from GGUF encodes identically to its published tokenizer`() throws {
            try Self.expectAgreement(
                embedded: try GGUFVocabularyTests.smolLM2(),
                published: "SmolLM2-135M-Instruct")
        }

        @Test func `TinyLlama rebuilt from GGUF encodes identically to its published tokenizer`()
            throws
        {
            try Self.expectAgreement(
                embedded: try GGUFVocabularyTests.tinyLlama(),
                published: "TinyLlama-1.1B-Chat-v1.0")
        }

        /// Both tokenizers must agree on ids, on the vocabulary's own spelling of
        /// them, and on the special ids.
        static func expectAgreement(embedded: ModelTokenizer, published name: String) throws {
            let directory = try ModelFixtures.require(
                ModelFixtures.reference(name), "the published tokenizer; see ModelFixtures.reference")
            let reference = try ModelTokenizer(huggingFaceDirectory: directory)

            #expect(embedded.vocabularySize == reference.vocabularySize)
            #expect(embedded.specialTokens.beginOfSequence == reference.specialTokens.beginOfSequence)
            #expect(embedded.specialTokens.endOfSequence == reference.specialTokens.endOfSequence)
            #expect(embedded.specialTokens.control == reference.specialTokens.control)
            #expect(embedded.prefixesSpace == reference.prefixesSpace)

            for sample in ModelFixtures.roundTripSamples {
                let mine = embedded.encode(sample, addingSpecialTokens: false)
                let theirs = reference.encode(sample, addingSpecialTokens: false)
                #expect(mine == theirs, "\(sample.debugDescription)")
            }

            // Spot-check the tables themselves rather than only their behaviour on
            // the samples: a vocabulary can agree on twenty strings and disagree on
            // the entry that matters.
            for identifier in stride(from: 0, to: embedded.vocabularySize, by: 97) {
                #expect(embedded.token(for: identifier) == reference.token(for: identifier))
            }
        }

        // MARK: - Helpers

        static func llama32() throws -> ModelTokenizer {
            let directory = try ModelFixtures.requireMLX("fixture missing: mlx-community/Llama-3.2-3B-Instruct-4bit")
            return try ModelTokenizer(huggingFaceDirectory: directory)
        }

        /// Every fixture that is present, so a check that should hold for all of
        /// them is written once.
        static func everyTokenizer() throws -> [ModelTokenizer] {
            var tokenizers: [ModelTokenizer] = []
            if FileManager.default.fileExists(atPath: ModelFixtures.gguf("Q4_0").path) {
                tokenizers.append(try GGUFVocabularyTests.smolLM2())
            }
            if FileManager.default.fileExists(atPath: ModelFixtures.sentencePieceGGUF.path) {
                tokenizers.append(try GGUFVocabularyTests.tinyLlama())
            }
            if FileManager.default.fileExists(atPath: ModelFixtures.largeSentencePieceGGUF.path) {
                tokenizers.append(try GGUFVocabularyTests.gemma())
            }
            if ModelFixtures.mlxDirectory != nil {
                tokenizers.append(try llama32())
            }
            guard !tokenizers.isEmpty else {
                try Test.cancel("fixture missing: no tokenizer checkpoint present; run the fixture download")
            }
            return tokenizers
        }
    }

#endif

#if HuggingFaceTokenizers
    import BasaltCore
    import Foundation
    import Hub
    import Testing

    @testable import BasaltText

    /// The GGUF path's own answer to the bug that ate six Greek token ids.
    ///
    /// **The bug, stated once.** Swift compares `String`s by *canonical
    /// equivalence*, so `U+03AF` (Greek iota with tonos) and `U+1F77` (the same
    /// letter with oxia) are `==` and hash alike, while being different code points
    /// and therefore different vocabulary entries. TinyLlama's vocabulary holds six
    /// such pairs. Any dictionary keyed by `String` collapses each pair to one
    /// entry, so six ids decode to nothing, Greek text comes back with characters
    /// missing, and no error is raised anywhere.
    ///
    /// **Why this suite exists beside the one that already covers it.**
    /// `HuggingFaceConfigurationTests` pins the fix for the `tokenizer.json` route,
    /// which parses bytes into `BinaryDistinctString` keys. A GGUF checkpoint takes
    /// a *different* route: ``GGUFTokenizerConfiguration`` synthesises the same
    /// structures from `tokenizer.ggml.tokens`, and it builds its own vocabulary
    /// dictionary. That dictionary is `[BinaryDistinctString: Config]` today, for
    /// exactly this reason, and nothing was checking that it stays so. A change to
    /// `[String: Config]` compiles, passes every other test in this module, and
    /// silently loses one entry of every canonically equivalent pair in every GGUF
    /// model the engine loads.
    @Suite("GGUF vocabulary distinctness")
    struct GGUFVocabularyDistinctnessTests {
        /// The six pairs TinyLlama actually contains, tonos first.
        ///
        /// Written out rather than generated: the point is that these are real
        /// entries in a shipped vocabulary, and a generated pair would only prove
        /// that Unicode works.
        static let equivalentPairs: [(tonos: String, oxia: String)] = [
            ("\u{03AC}", "\u{1F71}"), ("\u{03AD}", "\u{1F73}"), ("\u{03AE}", "\u{1F75}"),
            ("\u{03AF}", "\u{1F77}"), ("\u{03CC}", "\u{1F79}"), ("\u{03CD}", "\u{1F7B}")
        ]

        @Test func `the pairs this suite uses really are equal as Swift strings`() {
            // The premise, asserted rather than assumed. If Swift ever stopped
            // comparing by canonical equivalence, every test below would pass for
            // the wrong reason and would have to be re-aimed rather than deleted.
            for (tonos, oxia) in Self.equivalentPairs {
                #expect(tonos == oxia, "\(tonos.debugDescription) is not \(oxia.debugDescription)")
                #expect(
                    Array(tonos.unicodeScalars) != Array(oxia.unicodeScalars),
                    "\(tonos.debugDescription) and \(oxia.debugDescription) are the same scalars")
            }
        }

        /// A SentencePiece vocabulary holding both halves of every pair, plus the
        /// scores it needs to derive merges.
        private static func metadata() -> ModelMetadata {
            var tokens = ["<unk>", "<s>", "</s>"]
            for (tonos, oxia) in equivalentPairs { tokens += [tonos, oxia] }
            var metadata = ModelMetadata()
            metadata[GGUFVocabulary.Key.model] = .string("llama")
            metadata[GGUFVocabulary.Key.tokens] = .array(tokens.map { .string($0) })
            metadata[GGUFVocabulary.Key.scores] = .array(
                tokens.indices.map { .float(-Double($0)) })
            metadata[GGUFVocabulary.Key.tokenTypes] = .array(
                tokens.indices.map { .integer($0 < 3 ? 3 : 1) })
            metadata[GGUFVocabulary.Key.unknown] = .integer(0)
            metadata[GGUFVocabulary.Key.beginOfSequence] = .integer(1)
            metadata[GGUFVocabulary.Key.endOfSequence] = .integer(2)
            return metadata
        }

        @Test func `both halves of every equivalent pair survive into the vocabulary`() throws {
            // The table itself is an array indexed by id, so this cannot collapse —
            // and saying so is worth one line, because it fixes where the collapse
            // *can* happen: in whatever is keyed by the token's text.
            let vocabulary = try GGUFVocabulary(metadata: Self.metadata())
            #expect(vocabulary.tokens.count == 3 + Self.equivalentPairs.count * 2)
            for (tonos, oxia) in Self.equivalentPairs {
                let matching = vocabulary.tokens.filter { Array($0.unicodeScalars) == Array(tonos.unicodeScalars) }
                let others = vocabulary.tokens.filter { Array($0.unicodeScalars) == Array(oxia.unicodeScalars) }
                #expect(matching.count == 1)
                #expect(others.count == 1)
            }
        }

        @Test func `the synthesised tokenizer keeps one entry per id, not one per equivalence class`()
            throws
        {
            // The assertion that would have caught the original bug on this route.
            // Twelve distinct tokens go in; a `String`-keyed vocabulary yields six.
            let vocabulary = try GGUFVocabulary(metadata: Self.metadata())
            let (_, data) = try GGUFTokenizerConfiguration.configurations(for: vocabulary)
            let vocab = try #require(data["model"]["vocab"].dictionary())
            #expect(
                vocab.count == vocabulary.tokens.count,
                "\(vocabulary.tokens.count) tokens became \(vocab.count) entries")
        }

        @Test func `each half of a pair keeps its own id`() throws {
            let vocabulary = try GGUFVocabulary(metadata: Self.metadata())
            let (_, data) = try GGUFTokenizerConfiguration.configurations(for: vocabulary)
            let vocab = data["model"]["vocab"]
            for (tonos, oxia) in Self.equivalentPairs {
                let first = try #require(vocab[BinaryDistinctString(tonos)].integer())
                let second = try #require(vocab[BinaryDistinctString(oxia)].integer())
                #expect(first != second, "\(tonos.debugDescription) shares an id with its twin")
                #expect(vocabulary.tokens[first] == tonos)
                #expect(vocabulary.tokens[second] == oxia)
            }
        }

        @Test func `each half of a pair decodes to its own bytes`() throws {
            // The end of the chain, and what the reader actually sees: an id whose
            // entry was collapsed decodes to nothing, so Greek text comes back with
            // characters missing rather than with an error.
            let vocabulary = try GGUFVocabulary(metadata: Self.metadata())
            let pieces = try TokenPieces(
                tokens: vocabulary.tokens, encoding: .sentencePiece,
                literals: vocabulary.literalIdentifiers)
            for identifier in vocabulary.tokens.indices where identifier >= 3 {
                var bytes: [UInt8] = []
                pieces.appendBytes(of: identifier, to: &bytes)
                #expect(
                    bytes == Array(vocabulary.tokens[identifier].utf8),
                    "id \(identifier) decoded to \(bytes)")
                #expect(!bytes.isEmpty, "id \(identifier) decoded to nothing")
            }
        }

        @Test func `merge derivation over an equivalent pair does not fuse the two`() throws {
            // ``SentencePieceMerges`` works on bytes for this reason, and this is
            // the check: a piece built from a tonos and a piece built from an oxia
            // are different pieces, and a `String`-keyed lookup inside the
            // derivation would rank one merge for both.
            var tokens = ["<unk>", "<s>", "</s>", "\u{03AF}", "\u{1F77}", "x"]
            tokens += ["\u{03AF}x", "\u{1F77}x"]
            var metadata = ModelMetadata()
            metadata[GGUFVocabulary.Key.model] = .string("llama")
            metadata[GGUFVocabulary.Key.tokens] = .array(tokens.map { .string($0) })
            metadata[GGUFVocabulary.Key.scores] = .array(tokens.indices.map { .float(-Double($0)) })
            metadata[GGUFVocabulary.Key.tokenTypes] = .array(
                tokens.indices.map { .integer($0 < 3 ? 3 : 1) })

            let vocabulary = try GGUFVocabulary(metadata: metadata)
            let derived = SentencePieceMerges.derive(
                tokens: vocabulary.tokens, scores: try #require(vocabulary.scores),
                excluding: vocabulary.controlIdentifiers)
            // Two composites, each splitting one way, so two merges — and their
            // left-hand pieces are different byte sequences even though Swift calls
            // the strings equal.
            #expect(derived.count == 2)
            let lefts = derived.map { Array($0.0.utf8) }
            #expect(Set(lefts).count == 2, "the two composites derived the same merge")
        }
    }

#endif

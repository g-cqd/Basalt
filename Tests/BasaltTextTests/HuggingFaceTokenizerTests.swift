#if HuggingFaceTokenizers
    import BasaltCore
    import BasaltFormats
    import Foundation
    import Hub
    import Testing

    @testable import BasaltText

    @Suite("Hugging Face sidecar vocabularies")
    struct HuggingFaceTokenizerTests {
        // MARK: - The MLX path, end to end

        @Test func `an MLX export's tokenizer is built from the files beside its weights`() throws {
            let directory = try ModelFixtures.requireMLX("fixture missing: MLX Llama 3.2")
            let weights = try MLXFormat.load(at: directory)
            // Loading the model and asking it for its tokenizer must reach the same
            // place as naming the directory, or the reference is decorative.
            let viaWeights = try ModelTokenizer(weights: weights)
            let viaDirectory = try ModelTokenizer(huggingFaceDirectory: directory)

            #expect(viaWeights.vocabularySize == viaDirectory.vocabularySize)
            #expect(viaWeights.specialTokens == viaDirectory.specialTokens)
            #expect(viaWeights.vocabularySize == 128_256)
        }

        @Test func `the end-of-sequence set comes from config json, which is the only place it is a set`()
            throws
        {
            let tokenizer = try RoundTripTests.llama32()
            // `tokenizer_config.json` names one EOS, `<|eot_id|>`. `config.json`
            // declares three, and a loop that stopped only on the named one would
            // run past `<|end_of_text|>` and `<|eom_id|>`.
            #expect(tokenizer.specialTokens.endOfSequence == 128_009)
            #expect(tokenizer.specialTokens.terminators.isSuperset(of: [128_001, 128_008, 128_009]))
            #expect(!tokenizer.specialTokens.terminates(128_006))
        }

        @Test func `added tokens above the merged vocabulary still have bytes`() throws {
            // Llama 3.2 has 128,000 merged tokens and 256 added ones on top. A
            // vocabulary sized by counting the merge table would leave every
            // control token decoding to nothing.
            let tokenizer = try RoundTripTests.llama32()
            #expect(tokenizer.token(for: 128_000) == "<|begin_of_text|>")
            #expect(tokenizer.decode([128_000]) == "<|begin_of_text|>")
            #expect(tokenizer.decode([128_000], skippingControlTokens: true) == "")
            #expect(tokenizer.specialTokens.beginOfSequence == 128_000)
        }

        @Test func `a byte-level sidecar vocabulary reports that it adds no space`() throws {
            #expect(!(try RoundTripTests.llama32()).prefixesSpace)
        }

        @Test func `a SentencePiece sidecar vocabulary reports that it adds one`() throws {
            let directory = try ModelFixtures.require(
                ModelFixtures.reference("TinyLlama-1.1B-Chat-v1.0"), "the published tokenizer")
            #expect(try ModelTokenizer(huggingFaceDirectory: directory).prefixesSpace)
        }

        @Test func `canonically equivalent tokens keep separate ids and separate bytes`() throws {
            // TinyLlama's vocabulary holds six pairs of distinct code points that
            // Unicode considers canonically equivalent — Greek tonos against Greek
            // oxia. Read through a `String`-keyed decoder, one of each pair
            // overwrites the other and six ids decode to nothing, so Greek text
            // comes back with characters missing and no error anywhere.
            let directory = try ModelFixtures.require(
                ModelFixtures.reference("TinyLlama-1.1B-Chat-v1.0"), "the published tokenizer")
            let tokenizer = try ModelTokenizer(huggingFaceDirectory: directory)

            for (tonos, oxia) in [
                ("\u{03AF}", "\u{1F77}"), ("\u{03AC}", "\u{1F71}"), ("\u{03CC}", "\u{1F79}"),
                ("\u{03AD}", "\u{1F73}"), ("\u{03AE}", "\u{1F75}"), ("\u{03CD}", "\u{1F7B}")
            ] {
                let first = try #require(tokenizer.identifier(for: tonos))
                let second = try #require(tokenizer.identifier(for: oxia))
                #expect(first != second)
                // And both decode to their own character rather than one to nothing.
                #expect(tokenizer.decode([first]) == tonos)
                #expect(tokenizer.decode([second]) == oxia)
            }
        }

        // MARK: - Where the chat template is read from

        @Test(arguments: [
            (sidecar: String?(nil), expected: "from-json"),
            (sidecar: "from-sidecar", expected: "from-sidecar")
        ])
        func `a sidecar jinja file wins over the template embedded in JSON`(
            sidecar: String?, expected: String
        ) throws {
            // `transformers` now writes templates to `chat_template.jinja`, because
            // a multi-page Jinja program embedded in a JSON string is unreadable and
            // unmergeable. A checkpoint caught mid-migration carries both, and the
            // file is the newer of the two.
            let directory = try Self.minimalVocabularyDirectory(
                chatTemplate: "{{ 'from-json' }}",
                sidecar: sidecar.map { "{{ '\($0)' }}" })
            defer { try? FileManager.default.removeItem(at: directory) }

            let tokenizer = try ModelTokenizer(huggingFaceDirectory: directory)
            let template = try #require(tokenizer.chatTemplate)
            #expect(try template.render([.user("hi")]) == expected)
        }

        /// The smallest byte-level vocabulary that builds, so a test about template
        /// resolution does not need a checkpoint.
        static func minimalVocabularyDirectory(
            chatTemplate: String, sidecar: String?
        ) throws -> URL {
            let directory = FileManager.default.temporaryDirectory
                .appendingPathComponent("hf-template-\(UUID().uuidString)")
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            let vocabulary = #"""
                {"version": "1.0", "added_tokens": [],
                 "pre_tokenizer": {"type": "ByteLevel", "use_regex": true},
                 "decoder": {"type": "ByteLevel"},
                 "model": {"type": "BPE", "vocab": {"a": 0, "b": 1}, "merges": [["a", "b"]]}}
                """#
            try Data(vocabulary.utf8).write(to: directory.appendingPathComponent("tokenizer.json"))
            try Data(#"{"tokenizer_class": "GPT2Tokenizer", "chat_template": "\#(chatTemplate)"}"#.utf8)
                .write(to: directory.appendingPathComponent("tokenizer_config.json"))
            if let sidecar {
                try Data(sidecar.utf8)
                    .write(to: directory.appendingPathComponent("chat_template.jinja"))
            }
            return directory
        }

        // MARK: - Refusing

        @Test func `a directory without a tokenizer names the file it wanted`() throws {
            let directory = FileManager.default.temporaryDirectory
                .appendingPathComponent("empty-\(UUID().uuidString)")
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: directory) }

            #expect(
                throws: TokenizerError.missingTokenizerFile(
                    path: directory.appendingPathComponent("tokenizer.json").path)
            ) {
                try ModelTokenizer(huggingFaceDirectory: directory)
            }
        }

        @Test func `a tokenizer file that does not parse is refused with what went wrong`() throws {
            let directory = FileManager.default.temporaryDirectory
                .appendingPathComponent("broken-\(UUID().uuidString)")
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: directory) }
            try Data("{not json".utf8)
                .write(to: directory.appendingPathComponent("tokenizer.json"))

            #expect(throws: TokenizerError.self) {
                try ModelTokenizer(huggingFaceDirectory: directory)
            }
        }

        @Test func `a model that names no tokenizer at all is an absence, not a crash`() {
            #expect(throws: TokenizerError.noTokenizer) {
                try ModelTokenizer(
                    weights: ModelWeights(
                        format: "test", sourcePath: "/dev/null",
                        architecture: Self.architecture, tokenizer: .absent,
                        metadata: ModelMetadata(), placements: []))
            }
        }

        @Test(arguments: [
            (decoder: #"{"type": "WordPiece"}"#, reported: "WordPiece"),
            (decoder: #"{"type": "Sequence", "decoders": [{"type": "Fuse"}]}"#, reported: "Sequence+Fuse")
        ])
        func `a decoder naming neither byte scheme is refused rather than guessed`(
            decoder: String, reported: String
        ) throws {
            #expect(
                throws: TokenizerError.unsupportedVocabularyModel("tokenizer.json decoder \(reported)")
            ) {
                try ModelTokenizer.pieceEncoding(ofDecoder: try Self.configuration(decoder))
            }
        }

        @Test func `a byte-fallback decoder is recognised through a sequence`() throws {
            let decoder = #"""
                {"type": "Sequence", "decoders": [
                    {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
                    {"type": "ByteFallback"}, {"type": "Fuse"}]}
                """#
            #expect(
                try ModelTokenizer.pieceEncoding(ofDecoder: try Self.configuration(decoder))
                    == .sentencePiece)
        }

        // MARK: - Helpers

        static func configuration(_ json: String) throws -> Config {
            try JSONDecoder().decode(Config.self, from: Data(json.utf8))
        }

        static let architecture = ArchitectureMetadata(
            architecture: "llama", layerCount: 1, embeddingDimension: 8, feedForwardDimension: 8,
            headCount: 1, keyValueHeadCount: 1, headDimension: 8, vocabularySize: 8,
            contextLength: 8, normEpsilon: 1e-5, ropeTheta: 10_000, ropePairing: .interleaved,
            activation: .silu, tiesWordEmbeddings: false)
    }

#endif

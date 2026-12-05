#if HuggingFaceTokenizers
    import Foundation
    import Hub
    import Testing

    @testable import BasaltText

    /// The tape reader is checked against the decoder it replaces.
    ///
    /// Swapping the JSON path under a tokenizer is exactly the kind of change that
    /// looks harmless and is not: every merge rank, every added token's `special`
    /// flag and every pre-tokenizer boolean comes through here, and getting one
    /// wrong produces a tokenizer that still works and is quietly different. So the
    /// old `Decodable` path stays in the tests as an oracle even though it is gone
    /// from the module.
    @Suite("Tokenizer JSON reading")
    struct HuggingFaceConfigurationTests {
        /// What `HuggingFaceConfiguration` replaced.
        static func viaDecodable(_ data: Data) throws -> Config {
            try JSONDecoder().decode(Config.self, from: data)
        }

        static func viaTape(_ json: String) throws -> Config {
            try HuggingFaceConfiguration.configuration(parsing: json)
        }

        // MARK: - Agreement on real vocabularies

        @Test(arguments: ["SmolLM2-135M-Instruct", "TinyLlama-1.1B-Chat-v1.0"])
        func `a published tokenizer reads the same both ways, except where the decoder lost entries`(
            model: String
        ) throws {
            let directory = try ModelFixtures.require(
                ModelFixtures.reference(model), "the published tokenizer")
            for name in ["tokenizer.json", "tokenizer_config.json"] {
                let url = directory.appendingPathComponent(name)
                guard FileManager.default.fileExists(atPath: url.path) else { continue }
                let expected = try Self.viaDecodable(try Data(contentsOf: url))
                let actual = try HuggingFaceConfiguration.read(at: url)

                var disagreements: [String] = []
                var lostByDecoder: [String] = []
                Self.compare(actual, expected, path: "\(model)/\(name)") { kind, message in
                    switch kind {
                        case .disagreement: disagreements.append(message)
                        case .absentFromDecoder: lostByDecoder.append(message)
                        case .absentFromTape: disagreements.append(message)
                    }
                }
                #expect(disagreements.isEmpty, "\(disagreements.prefix(5))")
                // The tape may hold *more* than the decoder did. See the next test.
                #expect(lostByDecoder.count == (name == "tokenizer.json" ? expectedLosses[model] ?? 0 : 0))
            }
        }

        /// How many vocabulary entries `JSONDecoder` drops from each fixture.
        let expectedLosses = ["SmolLM2-135M-Instruct": 0, "TinyLlama-1.1B-Chat-v1.0": 6]

        @Test func `the decoder it replaces silently merged distinct vocabulary entries`() throws {
            // Foundation's `JSONDecoder` hands a keyed container's names out as
            // Swift `String`s, and Swift compares strings by canonical equivalence.
            // TinyLlama's vocabulary contains six pairs of *distinct* code points
            // that are canonically equivalent — Greek tonos against Greek oxia,
            // U+03AF against U+1F77 and five more — so one entry of each pair
            // overwrote the other and six ids became unreachable. `BinaryDistinctString`
            // exists to prevent exactly this and never got the chance.
            let directory = try ModelFixtures.require(
                ModelFixtures.reference("TinyLlama-1.1B-Chat-v1.0"), "the published tokenizer")
            let url = directory.appendingPathComponent("tokenizer.json")
            let viaDecoder = try Self.viaDecodable(try Data(contentsOf: url))
            let viaTape = try HuggingFaceConfiguration.read(at: url)

            for (tonos, oxia) in [("\u{03AF}", "\u{1F77}"), ("\u{03AC}", "\u{1F71}")] {
                let decoderVocabulary = viaDecoder["model"]["vocab"]
                let tapeVocabulary = viaTape["model"]["vocab"]
                // Both spellings are real, separate tokens with separate ids.
                #expect(tapeVocabulary[BinaryDistinctString(tonos)].integer() != nil)
                #expect(tapeVocabulary[BinaryDistinctString(oxia)].integer() != nil)
                #expect(
                    tapeVocabulary[BinaryDistinctString(tonos)].integer()
                        != tapeVocabulary[BinaryDistinctString(oxia)].integer())
                // The decoder kept only one of them.
                #expect(
                    decoderVocabulary[BinaryDistinctString(tonos)].integer() == nil
                        || decoderVocabulary[BinaryDistinctString(oxia)].integer() == nil)
            }
        }

        /// What a mismatch between the two readers is.
        enum Mismatch {
            /// Both hold the path and disagree about the value.
            case disagreement
            /// The tape holds it and the decoder does not.
            case absentFromDecoder
            /// The decoder holds it and the tape does not, which is never expected.
            case absentFromTape
        }

        /// Walks two configurations together, reporting every path they differ on.
        static func compare(
            _ tape: Config, _ decodable: Config, path: String,
            report: (Mismatch, String) -> Void
        ) {
            if let left = tape.dictionary(), let right = decodable.dictionary() {
                for key in Set(left.keys).union(right.keys) {
                    switch (left[key], right[key]) {
                        case (let l?, let r?):
                            compare(l, r, path: "\(path)/\(key.string)", report: report)
                        case (nil, _): report(.absentFromTape, "\(path)/\(key.string)")
                        case (_, nil): report(.absentFromDecoder, "\(path)/\(key.string)")
                    }
                }
                return
            }
            if let left = tape.array(), let right = decodable.array() {
                guard left.count == right.count else {
                    report(.disagreement, "\(path) counts \(left.count) vs \(right.count)")
                    return
                }
                for index in left.indices {
                    compare(left[index], right[index], path: "\(path)[\(index)]", report: report)
                }
                return
            }
            if tape != decodable { report(.disagreement, path) }
        }

        // MARK: - The distinctions that must survive

        @Test func `a boolean stays a boolean rather than becoming one`() throws {
            // `Config`'s own `Any`-based initialiser asks `as Int` before `as Bool`,
            // so a bridged `NSNumber` boolean becomes 1 and every added token reads
            // as not-special. This is the check that the tape reader does not.
            let config = try Self.viaTape(#"{"t": true, "f": false, "one": 1, "zero": 0}"#)
            #expect(config["t"].boolean() == true)
            #expect(config["f"].boolean() == false)
            #expect(config["one"].integer() == 1)
            #expect(config["zero"].integer() == 0)
            // `Config` itself reads an integer 1 as true, so a reader that turned
            // booleans into integers would not be caught by `boolean()`. It would be
            // caught here: the kinds stay distinct.
            #expect(config["t"].integer() == nil)
            #expect(config["one"].integer() == 1)
        }

        @Test func `an integer stays an integer and a decimal stays a decimal`() throws {
            // `model_max_length` must not become a float, and `rms_norm_eps` must
            // not become an integer.
            let config = try Self.viaTape(#"{"len": 131072, "eps": 1e-05, "whole": 1.0}"#)
            #expect(config["len"].integer() == 131_072)
            #expect(config["eps"].integer() == nil)
            #expect(config["eps"].floating() == Float(1e-05))
            // Written with a decimal point, so it is a decimal, as the decoder it
            // replaces also concluded.
            #expect(config["whole"].integer() == nil)
            #expect(config["whole"].floating() == 1.0)
        }

        @Test func `a null is null rather than an empty string`() throws {
            let config = try Self.viaTape(#"{"normalizer": null, "dropout": null}"#)
            #expect(config["normalizer"].isNull())
            #expect(config["dropout"].string() == nil)
            // And a key that was never there reads the same way, which is what the
            // tokenizer's own branches assume.
            #expect(config["absent"].isNull())
        }

        @Test func `nesting, arrays and unicode keys survive`() throws {
            let config = try Self.viaTape(
                #"{"a": {"b": [1, "two", {"c": true}]}, "▁key": "▁value", "emoji": "😀"}"#)
            #expect(config["a"]["b"][0].integer() == 1)
            #expect(config["a"]["b"][1].string() == "two")
            #expect(config["a"]["b"][2]["c"].boolean() == true)
            #expect(config["▁key"].string() == "▁value")
            #expect(config["emoji"].string() == "😀")
        }

        @Test func `a merge pair reads as a pair of strings, not as a token tuple`() throws {
            // `Config`'s decoder turns a two-element array into a `(UInt, String)`
            // token when the first element parses as an unsigned integer. Merges are
            // two strings, so they must not take that path — and neither reader may
            // disagree with the other about it.
            let json = #"{"merges": [["▁", "t"], ["e", "r"]]}"#
            let tape = try Self.viaTape(json)
            let decodable = try Self.viaDecodable(Data(json.utf8))
            #expect(tape == decodable)
            #expect(tape["merges"][0][0].string() == "▁")
            #expect(tape["merges"][0][1].string() == "t")
        }

        @Test func `a file that is not JSON is refused with the path that failed`() throws {
            let url = FileManager.default.temporaryDirectory
                .appendingPathComponent("bad-\(UUID().uuidString).json")
            defer { try? FileManager.default.removeItem(at: url) }
            try Data("{not json".utf8).write(to: url)

            #expect(throws: TokenizerError.self) { try HuggingFaceConfiguration.read(at: url) }
        }
    }

#endif

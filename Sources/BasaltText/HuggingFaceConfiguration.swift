#if HuggingFaceTokenizers
    import AemiJSON
    import AemiJSONCore
    import Foundation
    import Hub

    /// Hand-rolled because Config's own Decodable init loses entries: JSONDecoder's String-keyed containers compare by canonical equivalence, and TinyLlama's vocabulary has six canonically-equivalent code-point pairs (Greek tonos/oxia, U+03AF/U+1F77, +4) that collided silently, decoding six ids to nothing with no error raised.
    enum HuggingFaceConfiguration {
        static func read(at url: URL) throws(TokenizerError) -> Config {
            let data: Data
            do {
                data = try Data(contentsOf: url)
            } catch {
                throw TokenizerError.unreadableTokenizerFile(
                    path: url.path, reason: String(describing: error))
            }
            // Copies into [UInt8] rather than taking the zero-copy Data overload, which lives in the umbrella product and would pull in Foundation interop, Codable, Schema and the macro plugin; the copy costs ~2ms against the 13s this replaces.
            return try parse(Array(data), from: url.path)
        }

        static func configuration(parsing json: String) throws(TokenizerError) -> Config {
            try parse(Array(json.utf8), from: "<memory>")
        }

        private static func parse(
            _ bytes: [UInt8], from path: String
        ) throws(TokenizerError) -> Config {
            do {
                return configuration(from: try AemiJSON.parse(bytes).root)
            } catch {
                throw TokenizerError.unreadableTokenizerFile(
                    path: path, reason: String(describing: error))
            }
        }

        /// Kinds are checked explicitly, booleans before Int: Config's own Any-based initializer asks "as Int" before "as Bool" and turns every bridged boolean into 1, which would make added_tokens[].special false for all 256 of Llama 3.2's control tokens, leaving generation with nothing to stop on.
        /// Integers are taken before floats to match Config's own decoder — model_max_length must stay Int, rms_norm_eps must stay Float — using AemiJSON's tape, which records which lexeme a number was written as so 1 and 1.0 stay distinguishable without re-reading the digits.
        static func configuration(from json: JSON) -> Config {
            if json.isObject {
                var fields: [BinaryDistinctString: Config] = [:]
                fields.reserveCapacity(json.count)
                json.forEachMember { key, value in
                    fields[BinaryDistinctString(key)] = configuration(from: value)
                }
                return Config(fields)
            }
            if json.isArray {
                var elements: [Config] = []
                elements.reserveCapacity(json.count)
                json.forEachElement { elements.append(configuration(from: $0)) }
                return Config(elements)
            }
            if let value = json.bool { return Config(value) }
            if let value = json.int { return Config(value) }
            if let value = json.float { return Config(value) }
            if let value = json.string { return Config(value) }
            return null
        }

        /// Config's null initializer is internal to its own module, so decoding "null" once (four bytes, once per process) is the only way to name one from outside; JSON null is common here (normalizer, dropout) and the tokenizer branches on isNull().
        /// The unreachable fallback is an empty object, not an empty string: an empty object also decodes to null, where Config("") would answer "" to string() instead.
        private static let null: Config =
            (try? AemiJSON.JSONDecoder().decode(Config.self, from: Array("null".utf8)))
            ?? Config([BinaryDistinctString: Config]())
    }

#endif

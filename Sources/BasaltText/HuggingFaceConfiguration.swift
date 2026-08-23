import ADJSONCore
import Foundation
import Hub

/// Reads a Hugging Face tokenizer JSON file into the configuration tree the
/// tokenizer implementation consumes.
///
/// Two reasons, and the smaller one is the speed.
///
/// **It keeps entries a `String`-keyed decoder loses.** `Config` is `Decodable`,
/// and `JSONDecoder` hands a keyed container's names out as Swift `String`s,
/// which compare by *canonical equivalence*. TinyLlama's vocabulary holds six
/// pairs of distinct code points that are canonically equivalent — Greek tonos
/// against Greek oxia, U+03AF against U+1F77 and five more — so one of each pair
/// overwrote the other, six ids decoded to nothing, and Greek text came back
/// short with no error raised anywhere. `BinaryDistinctString` exists to prevent
/// that and never got the chance: the collision happened inside Foundation,
/// before any key reached it. Reading the bytes here is what keeps them apart.
///
/// **It is twenty times faster.** `Config.init(from:)` tries `Int`, then
/// `Float`, then `Bool` before `String`, so each of ~128,000 vocabulary entries
/// pays three thrown-and-caught Swift errors. Same run, release, on Llama 3.2's
/// 17.2 MB file: 6.87 s through the decoder against 0.32 s through the tape,
/// taking a whole tokenizer build from about fourteen seconds to 1.03 s.
///
/// The laziness ADJSON is built around does *not* help here — a tokenizer needs
/// every entry, so nothing can be left unmaterialised. It is the parse itself
/// that pays.
enum HuggingFaceConfiguration {
    /// - Throws: ``TokenizerError/unreadableTokenizerFile(path:reason:)`` when
    ///   the file cannot be read or does not parse.
    /// - Complexity: O(*n*) in the file's bytes.
    static func read(at url: URL) throws(TokenizerError) -> Config {
        let data: Data
        do {
            data = try Data(contentsOf: url)
        } catch {
            throw TokenizerError.unreadableTokenizerFile(
                path: url.path, reason: String(describing: error))
        }
        // One copy into `[UInt8]`, because the zero-copy `Data` overload lives
        // in the umbrella product and taking it would pull Foundation interop,
        // Codable, Schema and the macro plugin in behind it. The copy is about
        // two milliseconds against the thirteen seconds this replaces.
        return try parse(Array(data), from: url.path)
    }

    /// Reads JSON already in memory. The same path as ``read(at:)`` without the
    /// file, so a test can exercise the reader on a literal.
    ///
    /// - Complexity: O(*n*) in the text's bytes.
    static func configuration(parsing json: String) throws(TokenizerError) -> Config {
        try parse(Array(json.utf8), from: "<memory>")
    }

    /// - Throws: ``TokenizerError/unreadableTokenizerFile(path:reason:)`` naming
    ///   `path`, so a malformed vocabulary says which file it came from.
    private static func parse(
        _ bytes: [UInt8], from path: String
    ) throws(TokenizerError) -> Config {
        do {
            return configuration(from: try ADJSON.parse(bytes).root)
        } catch {
            throw TokenizerError.unreadableTokenizerFile(
                path: path, reason: String(describing: error))
        }
    }

    /// Walks a parsed document into the tokenizer's configuration tree.
    ///
    /// The order of the checks is the whole reason this is written by hand
    /// rather than delegated. `Config`'s own `Any`-based initialiser asks
    /// `as Int` before `as Bool`, which turns every bridged boolean into 1; the
    /// same mistake here would make `added_tokens[].special` false for all 256
    /// of Llama 3.2's control tokens and leave a generation loop with nothing
    /// to stop on. Kinds are checked explicitly, booleans first, so the question
    /// cannot arise.
    ///
    /// Integers are taken before floats to match what `Config`'s own decoder
    /// does, and it matters in both directions: `model_max_length` must stay an
    /// integer and `rms_norm_eps` must stay a float. ADJSON's tape records which
    /// lexeme a number was written as, so `1` and `1.0` stay distinguishable
    /// without re-reading the digits.
    ///
    /// - Complexity: O(*n*) in nodes beneath `json`.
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

    /// A null configuration value.
    ///
    /// `Config`'s null initialiser is internal to its own module, so the only
    /// way to name one from outside is to decode one. Four bytes, once per
    /// process, rather than a value that merely behaves like null: a JSON null
    /// is common in these files — `"normalizer": null`, `"dropout": null` — and
    /// the tokenizer branches on `isNull()`.
    ///
    /// The fallback cannot be reached, and is an empty object rather than an
    /// empty string because every read of an empty object also returns null,
    /// where `Config("")` would answer `""` to `string()`.
    private static let null: Config =
        (try? JSONDecoder().decode(Config.self, from: Data("null".utf8)))
        ?? Config([BinaryDistinctString: Config]())
}

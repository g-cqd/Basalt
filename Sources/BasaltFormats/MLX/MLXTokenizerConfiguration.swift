import Foundation
import BasaltCore

/// The tokenizer settings that sit beside an MLX checkpoint's weights, lifted
/// into the same metadata a GGUF file carries in its own header.
///
/// The asymmetry this removes is real. A GGUF file states its chat template at
/// `tokenizer.chat_template` inside the weights, so a caller can ask a loaded
/// model how to frame a conversation without opening anything else. An MLX
/// export states the same Jinja program in a sibling `tokenizer_config.json`
/// that this loader, until now, never opened — so the same question had a
/// different answer depending on which format the model happened to ship in.
/// Reading it here puts the template under *the same key* for both.
///
/// Only the small scalar fields are lifted. The vocabulary itself stays in
/// `tokenizer.json` and is read by whatever builds a tokenizer: it is tens of
/// megabytes of strings, and the whole reason ``TokenizerReference`` is a
/// reference is that a caller asking for a model's shape should not pay for it.
struct MLXTokenizerConfiguration {
    /// The fields worth carrying, as `tokenizer_config.json` spells them.
    private struct Payload: Decodable {
        let tokenizer_class: String?
        let bos_token: Token?
        let eos_token: Token?
        let unk_token: Token?
        let pad_token: Token?
        let add_bos_token: Bool?
        let add_eos_token: Bool?
        let chat_template: Template?

        /// A special token, which is a bare string in most exports and an
        /// object with a `content` field in the ones written by an older
        /// `transformers`. Both spellings are current, and a decoder that
        /// accepts only one silently loses the model's BOS.
        enum Token: Decodable {
            case text(String)
            case object(content: String)

            var text: String {
                switch self {
                case .text(let value): value
                case .object(let content): content
                }
            }

            init(from decoder: any Decoder) throws {
                if let value = try? decoder.singleValueContainer().decode(String.self) {
                    self = .text(value)
                    return
                }
                let container = try decoder.container(keyedBy: CodingKeys.self)
                self = .object(content: try container.decode(String.self, forKey: .content))
            }

            private enum CodingKeys: String, CodingKey { case content }
        }

        /// The template, which is a string in most exports and a named list in
        /// the few that ship a tool-calling variant alongside the default.
        enum Template: Decodable {
            case single(String)
            case named([String: String])

            var defaultTemplate: String? {
                switch self {
                case .single(let source): source
                case .named(let templates): templates["default"]
                }
            }

            init(from decoder: any Decoder) throws {
                if let source = try? decoder.singleValueContainer().decode(String.self) {
                    self = .single(source)
                    return
                }
                let entries = try decoder.singleValueContainer().decode([Entry].self)
                self = .named(
                    Dictionary(entries.map { ($0.name, $0.template) }) { _, later in later })
            }

            private struct Entry: Decodable {
                let name: String
                let template: String
            }
        }
    }

    private let payload: Payload

    /// The chat template, from the sidecar `chat_template.jinja` if the export
    /// has one and from `tokenizer_config.json` otherwise.
    ///
    /// The separate file is where `transformers` now writes templates, because
    /// a multi-line Jinja program embedded in JSON is unreadable and unmergeable.
    /// Both are read, newest first.
    private let chatTemplate: String?

    /// - Returns: `nil` when the directory has no `tokenizer_config.json`,
    ///   which is legal — a `tokenizer.json` alone is a usable vocabulary.
    /// - Complexity: O(*n*) in the file's length.
    init?(directory: URL) {
        let templateURL = directory.appendingPathComponent("chat_template.jinja")
        let sidecarTemplate = try? String(contentsOf: templateURL, encoding: .utf8)

        let url = directory.appendingPathComponent("tokenizer_config.json")
        guard let data = try? Data(contentsOf: url),
            let payload = try? JSONDecoder().decode(Payload.self, from: data)
        else {
            guard let sidecarTemplate else { return nil }
            self.payload = Payload(
                tokenizer_class: nil, bos_token: nil, eos_token: nil, unk_token: nil,
                pad_token: nil, add_bos_token: nil, add_eos_token: nil, chat_template: nil)
            chatTemplate = sidecarTemplate
            return
        }
        self.payload = payload
        chatTemplate = sidecarTemplate ?? payload.chat_template?.defaultTemplate
    }

    /// Adds what was read to `metadata`, leaving keys the file did not state
    /// absent rather than defaulted.
    ///
    /// - Complexity: O(1).
    func contribute(to metadata: inout ModelMetadata) {
        // The one key shared verbatim with GGUF, because it is the same Jinja
        // program serving the same purpose and a caller should not have to know
        // which format a model arrived in to find it.
        if let chatTemplate { metadata[Key.chatTemplate] = .string(chatTemplate) }
        if let value = payload.tokenizer_class { metadata[Key.tokenizerClass] = .string(value) }
        if let value = payload.bos_token { metadata[Key.beginOfSequence] = .string(value.text) }
        if let value = payload.eos_token { metadata[Key.endOfSequence] = .string(value.text) }
        if let value = payload.unk_token { metadata[Key.unknown] = .string(value.text) }
        if let value = payload.pad_token { metadata[Key.padding] = .string(value.text) }
        if let value = payload.add_bos_token { metadata[Key.addBeginOfSequence] = .boolean(value) }
        if let value = payload.add_eos_token { metadata[Key.addEndOfSequence] = .boolean(value) }
    }

    /// Where the lifted settings land.
    ///
    /// `tokenizer.chat_template` is GGUF's own key. The rest sit under
    /// `tokenizer.hf.` rather than under GGUF's `tokenizer.ggml.` because they
    /// are *not* the same thing: GGUF states its special tokens as ids into its
    /// embedded vocabulary and Hugging Face states them as text, and filing the
    /// text under a key that has always held an integer would be worse than
    /// filing it somewhere new.
    enum Key {
        static let chatTemplate = "tokenizer.chat_template"
        static let tokenizerClass = "tokenizer.hf.tokenizer_class"
        static let beginOfSequence = "tokenizer.hf.bos_token"
        static let endOfSequence = "tokenizer.hf.eos_token"
        static let unknown = "tokenizer.hf.unk_token"
        static let padding = "tokenizer.hf.pad_token"
        static let addBeginOfSequence = "tokenizer.hf.add_bos_token"
        static let addEndOfSequence = "tokenizer.hf.add_eos_token"
    }
}

import AemiJSON
import BasaltCore
import Foundation

struct MLXTokenizerConfiguration {
    private struct Payload: Decodable {
        let tokenizer_class: String?
        let bos_token: Token?
        let eos_token: Token?
        let unk_token: Token?
        let pad_token: Token?
        let add_bos_token: Bool?
        let add_eos_token: Bool?
        let chat_template: Template?

        /// A special token is a bare string in most exports, or an object with a `content` field from older `transformers` — both are current; accepting only one would silently lose the model's BOS/EOS.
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

        /// The chat template is a bare string in most exports, or a named list (keyed by variant, e.g. tool-calling) in a few — `defaultTemplate` reads the "default" key from the latter.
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

    private let chatTemplate: String?

    init?(directory: URL) {
        let templateURL = directory.appendingPathComponent("chat_template.jinja")
        let sidecarTemplate = try? String(contentsOf: templateURL, encoding: .utf8)

        let url = directory.appendingPathComponent("tokenizer_config.json")
        guard let data = try? Data(contentsOf: url),
            let payload = try? AemiJSON.JSONDecoder().decode(Payload.self, from: [UInt8](data))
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

    func contribute(to metadata: inout ModelMetadata) {
        if let chatTemplate { metadata[Key.chatTemplate] = .string(chatTemplate) }
        if let value = payload.tokenizer_class { metadata[Key.tokenizerClass] = .string(value) }
        if let value = payload.bos_token { metadata[Key.beginOfSequence] = .string(value.text) }
        if let value = payload.eos_token { metadata[Key.endOfSequence] = .string(value.text) }
        if let value = payload.unk_token { metadata[Key.unknown] = .string(value.text) }
        if let value = payload.pad_token { metadata[Key.padding] = .string(value.text) }
        if let value = payload.add_bos_token { metadata[Key.addBeginOfSequence] = .boolean(value) }
        if let value = payload.add_eos_token { metadata[Key.addEndOfSequence] = .boolean(value) }
    }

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

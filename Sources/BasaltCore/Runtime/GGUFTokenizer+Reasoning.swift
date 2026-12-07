import Foundation

extension GGUFTokenizer {
    /// The vocabulary entry for `id`, as stored (byte-level vocabularies store bytes as their mapped characters).
    public func tokenString(of id: Int) -> String? {
        tokens.indices.contains(id) ? tokens[id] : nil
    }

    /// Whether encoding a prompt from scratch begins with the BOS token.
    public var addsBOSToken: Bool { addBOSToken }

    /// Entries spelled like control tokens, `<|…|>`: the added tokens of a vocabulary whose types were not recorded.
    public var controlLikeTokens: [String] {
        tokens.filter { $0.count > 4 && $0.hasPrefix("<|") && $0.hasSuffix("|>") }
    }

    /// `text` encoded with every occurrence of `tags` mapped to its single vocabulary id.
    ///
    /// Plain ``encode(_:addBOS:)`` runs merges over the text, and an added token like `<think>` is not
    /// reachable by merges: it comes out as `<`, `think`, `>`, a sequence the model never saw where the tag
    /// belongs. Tags the vocabulary does not carry stay text. Where tags overlap, the longest wins, as in
    /// `tokenizers`' added-token matching.
    ///
    /// One pass over the bytes, looking up candidates only where a tag's first byte occurs, so mapping every
    /// added token of a vocabulary over a long conversation costs about what encoding it does.
    public func encode(_ text: String, mappingAddedTokens tags: [String], addBOS: Bool = false) -> [Int] {
        var byFirstByte: [UInt8: [(bytes: [UInt8], id: Int)]] = [:]
        for tag in tags {
            guard let id = tokenToId[tag], let first = tag.utf8.first else { continue }
            byFirstByte[first, default: []].append((Array(tag.utf8), id))
        }
        guard !byFirstByte.isEmpty else { return encode(text, addBOS: addBOS) }
        for key in byFirstByte.keys { byFirstByte[key]?.sort { $0.bytes.count > $1.bytes.count } }
        var ids: [Int] = []
        if addBOS, let bos = bosToken { ids.append(bos) }
        let bytes = Array(text.utf8)
        var segmentStart = 0
        var index = 0
        while index < bytes.count {
            let hit = byFirstByte[bytes[index]]?
                .first { candidate in
                    index + candidate.bytes.count <= bytes.count
                        && bytes[index ..< index + candidate.bytes.count].elementsEqual(candidate.bytes)
                }
            guard let hit else {
                index += 1
                continue
            }
            if segmentStart < index {
                ids.append(contentsOf: encode(String(decoding: bytes[segmentStart ..< index], as: UTF8.self)))
            }
            ids.append(hit.id)
            index += hit.bytes.count
            segmentStart = index
        }
        if segmentStart < bytes.count {
            ids.append(contentsOf: encode(String(decoding: bytes[segmentStart...], as: UTF8.self)))
        }
        return ids
    }

    /// ``formatChat(_:continueFinalMessage:mappingAddedTokens:)`` for a model that reasons: past assistant
    /// turns rendered as its template renders them, and the generation prompt ended where `thinking` wants
    /// the model to start — inside an opened block, after an empty one, or at the bare header.
    ///
    /// `reasoning == nil` is the plain prompt. A continued final message is left exactly as given.
    public func formatChat(
        _ messages: [(role: String, content: String)], continueFinalMessage: Bool = false,
        reasoning: ReasoningFormat?, thinking: Bool
    ) -> [Int] {
        guard let reasoning else {
            return formatChat(messages, continueFinalMessage: continueFinalMessage)
        }
        let continued = continueFinalMessage && !messages.isEmpty
        let rendered = messages.enumerated()
            .map { index, message in
                guard message.role == "assistant", !(continued && index == messages.count - 1) else {
                    return message
                }
                return (role: message.role, content: reasoning.historyContent(message.content))
            }
        var ids = formatChat(
            rendered, continueFinalMessage: continueFinalMessage, mappingAddedTokens: reasoning.tags)
        if !continued {
            ids.append(
                contentsOf: encode(
                    reasoning.generationPrompt(thinking: thinking), mappingAddedTokens: reasoning.tags))
        }
        return ids
    }
}

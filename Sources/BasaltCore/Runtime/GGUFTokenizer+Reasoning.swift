import Foundation

extension GGUFTokenizer {
    /// `text` encoded with every occurrence of `tags` mapped to its single vocabulary id.
    ///
    /// Plain ``encode(_:addBOS:)`` runs merges over the text, and an added token like `<think>` is not
    /// reachable by merges: it comes out as `<`, `think`, `>`, a sequence the model never saw where the tag
    /// belongs. Tags the vocabulary does not carry stay text.
    public func encode(_ text: String, mappingAddedTokens tags: [String], addBOS: Bool = false) -> [Int] {
        let known = tags.compactMap { tag in tokenToId[tag].map { (tag: tag, id: $0) } }
        guard !known.isEmpty else { return encode(text, addBOS: addBOS) }
        var ids: [Int] = []
        if addBOS, let bos = bosToken { ids.append(bos) }
        var rest = Substring(text)
        while !rest.isEmpty {
            var earliest: (range: Range<Substring.Index>, id: Int)?
            for candidate in known {
                guard let range = rest.range(of: candidate.tag) else { continue }
                if let found = earliest, found.range.lowerBound <= range.lowerBound { continue }
                earliest = (range, candidate.id)
            }
            guard let hit = earliest else {
                ids.append(contentsOf: encode(String(rest)))
                break
            }
            if hit.range.lowerBound > rest.startIndex {
                ids.append(contentsOf: encode(String(rest[..<hit.range.lowerBound])))
            }
            ids.append(hit.id)
            rest = rest[hit.range.upperBound...]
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

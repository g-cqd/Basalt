import AemiJSON
public import Foundation

extension GGUFTokenizer {
    /// Loads a Hugging Face / MLX `tokenizer.json` directly without requiring `swift-transformers`.
    public init(
        huggingFaceTokenizerFile url: URL, metadata: ModelMetadata = ModelMetadata()
    ) throws(EngineError) {
        let data: Data
        do {
            data = try Data(contentsOf: url)
        } catch {
            throw EngineError.unreadableFile(path: url.path, errno: Int32((error as NSError).code))
        }
        let doc: JSONDocument
        do {
            doc = try AemiJSON.parse([UInt8](data))
        } catch {
            throw EngineError.malformedField("tokenizer.json: \(error)")
        }
        let root = doc.root
        let list = try Self.parseHuggingFaceVocabulary(root: root)
        let ranks = Self.parseHuggingFaceMerges(root: root)
        let byteLevel = Self.detectDecoderType(root["decoder"]) == .byteLevel
        let addSpace = Self.detectPrependSpace(root["normalizer"])
        let specials = Self.resolveHuggingFaceSpecials(
            tokens: list, metadata: metadata, byteLevel: byteLevel)

        self.init(
            tokens: list,
            mergeRanks: ranks,
            isByteLevel: byteLevel,
            addSpacePrefix: addSpace,
            addBOSToken: specials.addBOS,
            bosToken: specials.bos,
            eosToken: specials.eos,
            extraStopTokens: specials.extraStops)
    }

    /// Detected chat-template family inferred from the checkpoint's special tokens.
    public var chatTemplateFamily: String {
        if tokenToId["<|turn>"] != nil, tokenToId["<turn|>"] != nil { return "gemma4" }
        if tokenToId["<start_of_turn>"] != nil, tokenToId["<end_of_turn>"] != nil { return "gemma" }
        if tokenToId["<|im_start|>"] != nil, tokenToId["<|im_end|>"] != nil { return "chatml" }
        if tokenToId["<|start_header_id|>"] != nil, tokenToId["<|end_header_id|>"] != nil,
            tokenToId["<|eot_id|>"] != nil
        {
            return "llama3"
        }
        return "plain"
    }

    /// Formats role/content chat turns using the checkpoint's native special-token framing:
    /// - Gemma 4 (`<|turn>role\ncontent<turn|>\n`)
    /// - Gemma 2 / 3 (`<start_of_turn>role\ncontent<end_of_turn>\n`)
    /// - ChatML / Qwen / SmolLM (`<|im_start|>role\ncontent<|im_end|>\n`)
    /// - Llama 3 (`<|start_header_id|>role<|end_header_id|>\n\ncontent<|eot_id|>`)
    /// - Fallback: clean `role: content` framing.
    ///
    /// - Parameters:
    ///   - messages: Ordered `(role, content)` conversation turns.
    ///   - continueFinalMessage: When `true` (and `messages` is non-empty), leaves the final message
    ///     open without emitting an end-of-turn terminator or starting a fresh assistant/model turn
    ///     so generation continues that final message verbatim (vLLM / OpenAI
    ///     `continue_final_message: true` semantics).
    ///   - tags: Added tokens to map to their vocabulary ids wherever they appear in message text
    ///     (see ``encode(_:mappingAddedTokens:addBOS:)``); empty encodes the text as before.
    /// - Returns: Encoded prompt token IDs ready for prefill.
    public func formatChat(
        _ messages: [(role: String, content: String)],
        continueFinalMessage: Bool = false,
        mappingAddedTokens tags: [String] = []
    ) -> [Int] {
        let keepOpen = continueFinalMessage && !messages.isEmpty
        if let turnStart = tokenToId["<|turn>"], let turnEnd = tokenToId["<turn|>"] {
            return formatGemma4Chat(
                messages, turnStart: turnStart, turnEnd: turnEnd, keepFinalOpen: keepOpen, tags: tags)
        }
        if let sot = tokenToId["<start_of_turn>"], let eot = tokenToId["<end_of_turn>"] {
            return formatGemma23Chat(
                messages, startOfTurn: sot, endOfTurn: eot, keepFinalOpen: keepOpen, tags: tags)
        }
        if let imStart = tokenToId["<|im_start|>"], let imEnd = tokenToId["<|im_end|>"] {
            return formatChatML(
                messages, imStart: imStart, imEnd: imEnd, keepFinalOpen: keepOpen, tags: tags)
        }
        if let startHdr = tokenToId["<|start_header_id|>"],
            let endHdr = tokenToId["<|end_header_id|>"],
            let eot = tokenToId["<|eot_id|>"]
        {
            return formatLlama3Chat(
                messages, startHeader: startHdr, endHeader: endHdr, eot: eot,
                keepFinalOpen: keepOpen, tags: tags)
        }
        var joined = ""
        for (idx, m) in messages.enumerated() {
            let isFinalOpen = keepOpen && idx == messages.count - 1
            joined += isFinalOpen ? "\(m.role): \(m.content)" : "\(m.role): \(m.content)\n"
        }
        if !keepOpen { joined += "assistant:" }
        return encode(joined, mappingAddedTokens: tags, addBOS: addBOSToken || bosToken != nil)
    }

    private func formatGemma4Chat(
        _ messages: [(role: String, content: String)], turnStart: Int, turnEnd: Int,
        keepFinalOpen: Bool, tags: [String]
    ) -> [Int] {
        var ids: [Int] = []
        if let bos = bosToken { ids.append(bos) }
        for (idx, m) in messages.enumerated() {
            let role = m.role == "assistant" ? "model" : m.role
            let isFinalOpen = keepFinalOpen && idx == messages.count - 1
            ids.append(turnStart)
            ids.append(contentsOf: encode("\(role)\n\(m.content)", mappingAddedTokens: tags))
            if !isFinalOpen {
                ids.append(turnEnd)
                ids.append(contentsOf: encode("\n"))
            }
        }
        if !keepFinalOpen {
            ids.append(turnStart)
            ids.append(contentsOf: encode("model\n"))
        }
        return ids
    }

    private func formatGemma23Chat(
        _ messages: [(role: String, content: String)], startOfTurn: Int, endOfTurn: Int,
        keepFinalOpen: Bool, tags: [String]
    ) -> [Int] {
        var ids: [Int] = []
        if let bos = bosToken { ids.append(bos) }
        var systemPrefix = ""
        let nonSystemIndices = messages.indices.filter { messages[$0].role != "system" }
        let lastNonSystem = nonSystemIndices.last
        for (idx, m) in messages.enumerated() {
            if m.role == "system" {
                systemPrefix += systemPrefix.isEmpty ? m.content : "\n\n\(m.content)"
                continue
            }
            let role = m.role == "assistant" ? "model" : m.role
            let body: String
            if role == "user", !systemPrefix.isEmpty {
                body = "\(systemPrefix)\n\n\(m.content)"
                systemPrefix = ""
            } else {
                body = m.content
            }
            let isFinalOpen = keepFinalOpen && idx == lastNonSystem
            ids.append(startOfTurn)
            ids.append(contentsOf: encode("\(role)\n\(body)", mappingAddedTokens: tags))
            if !isFinalOpen {
                ids.append(endOfTurn)
                ids.append(contentsOf: encode("\n"))
            }
        }
        if !keepFinalOpen || lastNonSystem == nil {
            ids.append(startOfTurn)
            ids.append(contentsOf: encode("model\n"))
        }
        return ids
    }

    private func formatChatML(
        _ messages: [(role: String, content: String)], imStart: Int, imEnd: Int,
        keepFinalOpen: Bool, tags: [String]
    ) -> [Int] {
        var ids: [Int] = []
        for (idx, m) in messages.enumerated() {
            let isFinalOpen = keepFinalOpen && idx == messages.count - 1
            ids.append(imStart)
            ids.append(contentsOf: encode("\(m.role)\n\(m.content)", mappingAddedTokens: tags))
            if !isFinalOpen {
                ids.append(imEnd)
                ids.append(contentsOf: encode("\n"))
            }
        }
        if !keepFinalOpen {
            ids.append(imStart)
            ids.append(contentsOf: encode("assistant\n"))
        }
        return ids
    }

    private func formatLlama3Chat(
        _ messages: [(role: String, content: String)],
        startHeader: Int, endHeader: Int, eot: Int, keepFinalOpen: Bool, tags: [String]
    ) -> [Int] {
        var ids: [Int] = []
        if let bos = bosToken { ids.append(bos) }
        for (idx, m) in messages.enumerated() {
            let isFinalOpen = keepFinalOpen && idx == messages.count - 1
            ids.append(startHeader)
            ids.append(contentsOf: encode(m.role))
            ids.append(endHeader)
            ids.append(contentsOf: encode("\n\n\(m.content)", mappingAddedTokens: tags))
            if !isFinalOpen { ids.append(eot) }
        }
        if !keepFinalOpen {
            ids.append(startHeader)
            ids.append(contentsOf: encode("assistant"))
            ids.append(endHeader)
            ids.append(contentsOf: encode("\n\n"))
        }
        return ids
    }

    private enum DecoderKind {
        case byteLevel
        case sentencePiece
    }

    private static func parseHuggingFaceVocabulary(root: JSON) throws(EngineError) -> [String] {
        let vocabObj = root["model"]["vocab"]
        let addedArr = root["added_tokens"].array ?? []
        var maxID = -1
        vocabObj.forEachMember { _, value in
            if let id = value.int, id > maxID { maxID = id }
        }
        for item in addedArr {
            if let id = item["id"].int, id > maxID { maxID = id }
        }
        guard maxID >= 0 else {
            throw EngineError.malformedField("tokenizer.json: model.vocab is empty")
        }
        var list = [String](repeating: "", count: maxID + 1)
        vocabObj.forEachMember { piece, value in
            if let id = value.int, id >= 0, id < list.count { list[id] = piece }
        }
        for item in addedArr {
            if let id = item["id"].int, let content = item["content"].string,
                id >= 0, id < list.count
            {
                list[id] = content
            }
        }
        return list
    }

    private static func parseHuggingFaceMerges(root: JSON) -> [String: Int] {
        var ranks: [String: Int] = [:]
        let mergesArr = root["model"]["merges"].array ?? []
        ranks.reserveCapacity(mergesArr.count)
        for (rank, entry) in mergesArr.enumerated() {
            if let line = entry.string {
                ranks[line] = rank
            } else if let pair = entry.array, pair.count == 2,
                let a = pair[0].string, let b = pair[1].string
            {
                ranks["\(a) \(b)"] = rank
            }
        }
        return ranks
    }

    private struct HFSpecialTokens {
        let bos: Int?
        let eos: Int?
        let addBOS: Bool
        let extraStops: Set<Int>
    }

    private static func resolveHuggingFaceSpecials(
        tokens: [String], metadata: ModelMetadata, byteLevel: Bool
    ) -> HFSpecialTokens {
        var tokenMap: [String: Int] = [:]
        tokenMap.reserveCapacity(tokens.count)
        for (i, t) in tokens.enumerated() where tokenMap[t] == nil { tokenMap[t] = i }

        let bosStr = metadata["tokenizer.hf.bos_token"]?.stringValue
        let eosStr = metadata["tokenizer.hf.eos_token"]?.stringValue
        let bos = bosStr.flatMap { tokenMap[$0] } ?? metadata["bos_token_id"]?.intValue
        var extraStops: Set<Int> = []
        if let eosSingle = metadata["eos_token_id"]?.intValue { extraStops.insert(eosSingle) }
        if let eosArr = metadata["eos_token_id"]?.intArrayValue {
            for id in eosArr { extraStops.insert(id) }
        }
        let eos = eosStr.flatMap { tokenMap[$0] } ?? extraStops.first
        let addBOS = metadata["tokenizer.hf.add_bos_token"]?.boolValue ?? (bos != nil && !byteLevel)
        return HFSpecialTokens(bos: bos, eos: eos, addBOS: addBOS, extraStops: extraStops)
    }

    private static func detectDecoderType(_ node: JSON) -> DecoderKind {
        var stack = [node]
        while let current = stack.popLast() {
            if let kind = current["type"].string {
                if kind == "ByteLevel" { return .byteLevel }
                if kind == "ByteFallback" || kind == "Metaspace" { return .sentencePiece }
                if kind == "Sequence", let children = current["decoders"].array {
                    stack.append(contentsOf: children)
                }
            }
        }
        return .byteLevel
    }

    private static func detectPrependSpace(_ node: JSON) -> Bool {
        var stack = [node]
        while let current = stack.popLast() {
            if let kind = current["type"].string {
                if kind == "Prepend", current["prepend"].string == "▁" { return true }
                if kind == "Sequence", let children = current["normalizers"].array {
                    stack.append(contentsOf: children)
                }
            }
        }
        return false
    }
}

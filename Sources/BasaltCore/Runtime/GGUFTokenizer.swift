import Foundation

/// Lightweight, zero-dependency BPE/SentencePiece tokenizer built from either embedded GGUF
/// `ModelMetadata` or a Hugging Face / MLX sidecar `tokenizer.json`.
///
/// Supports GPT-2 byte-level BPE (`tokenizer.ggml.model == "gpt2"`), SentencePiece (`▁` + `<0xNN>`,
/// respecting `tokenizer.ggml.add_space_prefix`), ChatML / Gemma 2-3 / Gemma 4 / Llama 3 chat
/// formatting, and builds a `TokenAlphabet` for byte-level `JSONGrammar` constrained decoding
/// without requiring `swift-transformers`.
public struct GGUFTokenizer: Sendable {
    public let vocabularySize: Int
    public let bosToken: Int?
    public let eosToken: Int?
    public let stopTokens: Set<Int>
    let tokens: [String]
    let tokenToId: [String: Int]
    let mergeRanks: [String: Int]
    let isByteLevel: Bool
    let addSpacePrefix: Bool
    let addBOSToken: Bool
    let preTokenizerName: String?
    let byteEncoder: [UInt8: Character]
    let byteDecoder: [Character: UInt8]

    /// Creates a tokenizer from either an embedded GGUF vocabulary or an MLX/HuggingFace sidecar
    /// `tokenizer.json` referenced by `weights`.
    public init(weights: ModelWeights) throws(EngineError) {
        switch weights.tokenizer {
            case .embedded:
                try self.init(metadata: weights.metadata)
            case .sidecarFile(let path):
                try self.init(
                    huggingFaceTokenizerFile: URL(fileURLWithPath: path),
                    metadata: weights.metadata)
            case .absent:
                try self.init(metadata: weights.metadata)
        }
    }

    public init(metadata: ModelMetadata) throws(EngineError) {
        guard let list = metadata["tokenizer.ggml.tokens"]?.stringArrayValue, !list.isEmpty else {
            throw EngineError.missingMetadata(key: "tokenizer.ggml.tokens")
        }
        var ranks: [String: Int] = [:]
        if let merges = metadata["tokenizer.ggml.merges"]?.stringArrayValue {
            ranks.reserveCapacity(merges.count)
            for (rank, line) in merges.enumerated() { ranks[line] = rank }
        }
        let modelKind = metadata["tokenizer.ggml.model"]?.stringValue ?? "gpt2"
        let byteLevel = (modelKind == "gpt2")
        let addSpace = metadata["tokenizer.ggml.add_space_prefix"]?.boolValue ?? !byteLevel
        let addBOS = metadata["tokenizer.ggml.add_bos_token"]?.boolValue ?? !byteLevel
        let preName = metadata["tokenizer.ggml.pre"]?.stringValue
        let bos = metadata["tokenizer.ggml.bos_token_id"]?.intValue
        let eos = metadata["tokenizer.ggml.eos_token_id"]?.intValue
        var extraStops: Set<Int> = []
        if let eot = metadata["tokenizer.ggml.eot_token_id"]?.intValue { extraStops.insert(eot) }
        self.init(
            tokens: list,
            mergeRanks: ranks,
            isByteLevel: byteLevel,
            addSpacePrefix: addSpace,
            addBOSToken: addBOS,
            bosToken: bos,
            eosToken: eos,
            extraStopTokens: extraStops,
            preTokenizerName: preName)
    }

    init(
        tokens list: [String],
        mergeRanks: [String: Int],
        isByteLevel: Bool,
        addSpacePrefix: Bool,
        addBOSToken: Bool,
        bosToken: Int?,
        eosToken: Int?,
        extraStopTokens: Set<Int>,
        preTokenizerName: String? = nil
    ) {
        self.tokens = list
        self.vocabularySize = list.count
        var map: [String: Int] = [:]
        map.reserveCapacity(list.count)
        for (i, t) in list.enumerated() where map[t] == nil { map[t] = i }
        self.tokenToId = map
        self.mergeRanks = mergeRanks
        self.isByteLevel = isByteLevel
        self.addSpacePrefix = addSpacePrefix
        self.addBOSToken = addBOSToken
        self.preTokenizerName = preTokenizerName
        self.bosToken = bosToken
        self.eosToken = eosToken

        var stops = extraStopTokens
        if let eos = eosToken { stops.insert(eos) }
        let knownTerminators: Set<String> = [
            "<|im_end|>", "<|eot_id|>", "<|eom_id|>", "<|end_of_text|>", "<|end|>",
            "<end_of_turn>", "<turn|>", "<end_of_utterance>", "<|endoftext|>",
            "<EOT>", "<｜end▁of▁sentence｜>", "<eos>"
        ]
        for (i, t) in list.enumerated() where knownTerminators.contains(t) {
            stops.insert(i)
        }
        self.stopTokens = stops

        let (enc, dec) = Self.gpt2ByteTables()
        self.byteEncoder = enc
        self.byteDecoder = dec
    }

    /// `true` when SentencePiece `add_space_prefix` is enabled and leading space should be stripped once at start of decode.
    public var stripsLeadingSpaceOnDecode: Bool { !isByteLevel && addSpacePrefix }

    /// Returns the vocabulary token ID for an exact special or literal token string, or `nil`.
    public func tokenID(for literal: String) -> Int? { tokenToId[literal] }

    public func encode(_ text: String, addBOS: Bool = false) -> [Int] {
        var result: [Int] = []
        if addBOS, let bos = bosToken { result.append(bos) }
        guard !text.isEmpty else { return result }
        if isByteLevel {
            var chunkCache: [String: [Int]] = [:]
            chunkCache.reserveCapacity(256)
            for piece in Self.preTokenize(text, style: preTokenizerName) {
                if let cached = chunkCache[piece] {
                    result.append(contentsOf: cached)
                    continue
                }
                let mapped = String(piece.utf8.compactMap { byteEncoder[$0] })
                let encoded = bpeEncode(mapped)
                if piece.utf8.count <= 64 { chunkCache[piece] = encoded }
                result.append(contentsOf: encoded)
            }
        } else {
            let prefix = addSpacePrefix ? "▁" : ""
            let sp = prefix + text.replacingOccurrences(of: " ", with: "▁")
            result.append(contentsOf: sentencePieceEncode(sp))
        }
        return result
    }

    /// Splits byte-level BPE input into llama.cpp-compatible pre-tokenizer chunks so `bpeEncode` runs in
    /// O(N) over short word/digit/punctuation/whitespace runs instead of O(N²) over an entire prompt.
    static func preTokenize(_ text: String, style: String?) -> [String] {
        let pattern: String =
            switch style {
                case "qwen35", "qwen4":
                    #"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"#
                case "qwen2":
                    #"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"#
                case "llama4", "inkling2", "gpt-4o":
                    #"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"#
                default:
                    // Llama 3 / GPT-2 / generic BPE word-digit-punctuation split (keeps chunks tiny & accurate).
                    #"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"#
            }
        guard let regex = try? NSRegularExpression(pattern: pattern) else { return [text] }
        let nsText = text as NSString
        let matches = regex.matches(in: text, range: NSRange(location: 0, length: nsText.length))
        guard !matches.isEmpty else { return [text] }
        var pieces: [String] = []
        pieces.reserveCapacity(matches.count)
        var cursor = 0
        for match in matches {
            if match.range.location > cursor {
                pieces.append(nsText.substring(with: NSRange(location: cursor, length: match.range.location - cursor)))
            }
            if match.range.length > 0 {
                pieces.append(nsText.substring(with: match.range))
            }
            cursor = match.range.location + match.range.length
        }
        if cursor < nsText.length {
            pieces.append(nsText.substring(from: cursor))
        }
        return pieces
    }

    public func decode(_ ids: [Int], skipSpecial: Bool = true) -> String {
        var bytes: [UInt8] = []
        bytes.reserveCapacity(ids.count * 5)
        for id in ids {
            guard id >= 0, id < tokens.count else { continue }
            if skipSpecial, stopTokens.contains(id) || id == bosToken { continue }
            bytes.append(contentsOf: rawBytes(of: id))
        }
        let decoded = String(decoding: bytes, as: UTF8.self)
        if !isByteLevel, addSpacePrefix, decoded.hasPrefix(" ") {
            return String(decoded.dropFirst())
        }
        return decoded
    }

    /// Builds a `TokenAlphabet` mapping every non-special vocabulary token to its exact UTF-8 byte spelling
    /// for XGrammar / `JSONGrammar` constrained decoding.
    public func makeTokenAlphabet() throws(EngineError) -> TokenAlphabet {
        var spellings: [Int: [UInt8]] = [:]
        spellings.reserveCapacity(tokens.count)
        for id in 0 ..< tokens.count {
            if stopTokens.contains(id) || id == bosToken { continue }
            let raw = rawBytes(of: id)
            if !raw.isEmpty { spellings[id] = raw }
        }
        return try TokenAlphabet(spellings: spellings, vocabularySize: vocabularySize)
    }

    /// Decodes a single token ID into its raw UTF-8 bytes (preserving partial multi-byte sequences
    /// across BPE token boundaries for streaming).
    public func tokenBytes(of id: Int, skipSpecial: Bool = true) -> [UInt8] {
        guard id >= 0, id < tokens.count else { return [] }
        if skipSpecial, stopTokens.contains(id) || id == bosToken { return [] }
        return rawBytes(of: id)
    }

    private func rawBytes(of id: Int) -> [UInt8] {
        let piece = tokens[id]
        if isByteLevel {
            var bytes: [UInt8] = []
            bytes.reserveCapacity(piece.utf8.count)
            for ch in piece {
                if let b = byteDecoder[ch] {
                    bytes.append(b)
                } else {
                    bytes.append(contentsOf: String(ch).utf8)
                }
            }
            return bytes
        }
        if piece.hasPrefix("<0x"), piece.hasSuffix(">"), piece.count == 6,
            let b = UInt8(piece.dropFirst(3).dropLast(), radix: 16)
        {
            return [b]
        }
        return Array(piece.replacingOccurrences(of: "▁", with: " ").utf8)
    }

    private func bpeEncode(_ word: String) -> [Int] {
        var symbols = word.map { String($0) }
        guard !symbols.isEmpty else { return [] }
        if !mergeRanks.isEmpty {
            while symbols.count > 1 {
                var bestRank = Int.max
                var bestIdx = -1
                for i in 0 ..< (symbols.count - 1) {
                    if let rank = mergeRanks["\(symbols[i]) \(symbols[i + 1])"], rank < bestRank {
                        bestRank = rank
                        bestIdx = i
                    }
                }
                guard bestIdx >= 0 else { break }
                symbols[bestIdx] = symbols[bestIdx] + symbols[bestIdx + 1]
                symbols.remove(at: bestIdx + 1)
            }
        }
        return symbols.compactMap { tokenToId[$0] }
    }

    private func sentencePieceEncode(_ text: String) -> [Int] {
        var ids: [Int] = []
        var idx = text.startIndex
        while idx < text.endIndex {
            var matchedId: Int?
            var matchedEnd = idx
            var cursor = text.index(after: idx)
            var steps = 0
            while steps < 32 {
                let candidate = String(text[idx ..< cursor])
                if let id = tokenToId[candidate] {
                    matchedId = id
                    matchedEnd = cursor
                }
                if cursor == text.endIndex { break }
                cursor = text.index(after: cursor)
                steps += 1
            }
            if let id = matchedId {
                ids.append(id)
                idx = matchedEnd
            } else {
                let next = text.index(after: idx)
                for b in String(text[idx ..< next]).utf8 {
                    let hex = "<0x\(Self.hexChar(b >> 4))\(Self.hexChar(b & 0x0F))>"
                    if let id = tokenToId[hex] { ids.append(id) }
                }
                idx = next
            }
        }
        return ids
    }

    private static func hexChar(_ nibble: UInt8) -> Character {
        let ascii: UInt8 = nibble < 10 ? (0x30 + nibble) : (0x41 + nibble - 10)
        return Character(UnicodeScalar(ascii))
    }

    private static func gpt2ByteTables() -> ([UInt8: Character], [Character: UInt8]) {
        var bs: [UInt8] = []
        bs.append(contentsOf: 33 ... 126)
        bs.append(contentsOf: 161 ... 172)
        bs.append(contentsOf: 174 ... 255)
        var cs: [UInt32] = bs.map(UInt32.init)
        var n: UInt32 = 0
        for b in UInt8.min ... UInt8.max where !bs.contains(b) {
            bs.append(b)
            cs.append(256 + n)
            n += 1
        }
        var enc: [UInt8: Character] = [:]
        var dec: [Character: UInt8] = [:]
        for (b, c) in zip(bs, cs) {
            if let scalar = UnicodeScalar(c) {
                let ch = Character(scalar)
                enc[b] = ch
                dec[ch] = b
            }
        }
        return (enc, dec)
    }
}

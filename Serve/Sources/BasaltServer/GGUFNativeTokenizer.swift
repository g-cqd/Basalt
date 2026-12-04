public import BasaltCore
import Foundation

/// Lightweight, zero-dependency GGUF BPE/SentencePiece tokenizer for `BasaltServer`.
/// Reads `tokenizer.ggml.tokens` + `tokenizer.ggml.merges` (or greedy longest-match fallback)
/// directly from `ModelMetadata`, supporting both GPT-2 byte-level BPE and SentencePiece (`▁` + `<0xNN>`)
/// with zero `swift-transformers` / `swift-crypto 4.x` dependency.
public struct GGUFNativeTokenizer: Sendable {
    public let vocabularySize: Int
    public let bosToken: Int?
    public let eosToken: Int?
    public let stopTokens: Set<Int>
    private let tokens: [String]
    private let tokenToId: [String: Int]
    private let mergeRanks: [String: Int]
    private let isByteLevel: Bool
    private let byteEncoder: [UInt8: Character]
    private let byteDecoder: [Character: UInt8]

    public init(metadata: ModelMetadata) throws(EngineError) {
        guard let list = metadata["tokenizer.ggml.tokens"]?.stringArrayValue, !list.isEmpty else {
            throw EngineError.missingMetadata(key: "tokenizer.ggml.tokens")
        }
        self.tokens = list
        self.vocabularySize = list.count
        var map: [String: Int] = [:]
        map.reserveCapacity(list.count)
        for (i, t) in list.enumerated() where map[t] == nil { map[t] = i }
        self.tokenToId = map

        var ranks: [String: Int] = [:]
        if let merges = metadata["tokenizer.ggml.merges"]?.stringArrayValue {
            ranks.reserveCapacity(merges.count)
            for (rank, line) in merges.enumerated() { ranks[line] = rank }
        }
        self.mergeRanks = ranks
        let modelKind = metadata["tokenizer.ggml.model"]?.stringValue ?? "gpt2"
        self.isByteLevel = (modelKind == "gpt2")

        self.bosToken = metadata["tokenizer.ggml.bos_token_id"]?.intValue
        self.eosToken = metadata["tokenizer.ggml.eos_token_id"]?.intValue
        var stops: Set<Int> = []
        if let eos = self.eosToken { stops.insert(eos) }
        if let eot = metadata["tokenizer.ggml.eot_token_id"]?.intValue { stops.insert(eot) }
        for (i, t) in list.enumerated()
        where t == "<|im_end|>" || t == "<|eot_id|>" || t == "<end_of_turn>" || t == "<|endoftext|>" {
            stops.insert(i)
        }
        self.stopTokens = stops

        let (enc, dec) = Self.gpt2ByteTables()
        self.byteEncoder = enc
        self.byteDecoder = dec
    }

    public func encode(_ text: String, addBOS: Bool = false) -> [Int] {
        var result: [Int] = []
        if addBOS, let bos = bosToken { result.append(bos) }
        guard !text.isEmpty else { return result }
        if isByteLevel {
            let mapped = String(text.utf8.compactMap { byteEncoder[$0] })
            result.append(contentsOf: bpeEncode(mapped))
        } else {
            let sp = "▁" + text.replacingOccurrences(of: " ", with: "▁")
            result.append(contentsOf: sentencePieceEncode(sp))
        }
        return result
    }

    public func decode(_ ids: [Int], skipSpecial: Bool = true) -> String {
        var bytes: [UInt8] = []
        bytes.reserveCapacity(ids.count * 5)
        for id in ids {
            guard id >= 0, id < tokens.count else { continue }
            if skipSpecial, stopTokens.contains(id) || id == bosToken { continue }
            let piece = tokens[id]
            if isByteLevel {
                for ch in piece {
                    if let b = byteDecoder[ch] {
                        bytes.append(b)
                    } else {
                        bytes.append(contentsOf: String(ch).utf8)
                    }
                }
            } else if piece.hasPrefix("<0x"), piece.hasSuffix(">"), piece.count == 6,
                let b = UInt8(piece.dropFirst(3).dropLast(), radix: 16)
            {
                bytes.append(b)
            } else {
                let s = piece.replacingOccurrences(of: "▁", with: " ")
                bytes.append(contentsOf: s.utf8)
            }
        }
        let decoded = String(decoding: bytes, as: UTF8.self)
        if !isByteLevel, decoded.hasPrefix(" ") { return String(decoded.dropFirst()) }
        return decoded
    }

    /// Formats OpenAI-style chat messages using ChatML (`<|im_start|>role\ncontent<|im_end|>`) when supported,
    /// falling back to clean `role: content` framing.
    public func formatChat(_ messages: [(role: String, content: String)]) -> [Int] {
        if let imStart = tokenToId["<|im_start|>"], let imEnd = tokenToId["<|im_end|>"] {
            var ids: [Int] = []
            for m in messages {
                ids.append(imStart)
                ids.append(contentsOf: encode("\(m.role)\n\(m.content)"))
                ids.append(imEnd)
                ids.append(contentsOf: encode("\n"))
            }
            ids.append(imStart)
            ids.append(contentsOf: encode("assistant\n"))
            return ids
        }
        var joined = ""
        for m in messages { joined += "\(m.role): \(m.content)\n" }
        joined += "assistant:"
        return encode(joined, addBOS: true)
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
                    let hi = Self.hexChar(b >> 4)
                    let lo = Self.hexChar(b & 0x0F)
                    let hex = "<0x\(hi)\(lo)>"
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

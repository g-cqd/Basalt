public struct TokenStreamDecoder: Sendable {
    private let tokenizer: any TextTokenizer
    private let skipsControlTokens: Bool

    private var pending: [UInt8]

    /// llama.cpp's `remove_space`, unspent until the first token arrives.
    private var prefixSpace: PrefixSpaceBudget

    public init(
        tokenizer: any TextTokenizer,
        skippingControlTokens: Bool = true,
        from position: DecodingPosition = .documentStart
    ) {
        self.tokenizer = tokenizer
        self.skipsControlTokens = skippingControlTokens
        prefixSpace = PrefixSpaceBudget(
            position, vocabularyPrefixesSpace: tokenizer.prefixesSpace)
        pending = []
        pending.reserveCapacity(8)
    }

    public mutating func consume(_ identifier: Int) -> String {
        let dropped = skipsControlTokens && tokenizer.specialTokens.control.contains(identifier)
        if !dropped { tokenizer.appendBytes(of: identifier, to: &pending) }
        prefixSpace.spend(on: &pending)
        guard !dropped else { return "" }
        let boundary = Self.completePrefixLength(of: pending)
        guard boundary > 0 else { return "" }
        let text = String(decoding: pending[..<boundary], as: UTF8.self)
        pending.removeFirst(boundary)
        return text
    }

    public mutating func consume(contentsOf identifiers: some Sequence<Int>) -> String {
        var text = ""
        for identifier in identifiers { text += consume(identifier) }
        return text
    }

    public mutating func finish() -> String {
        guard !pending.isEmpty else { return "" }
        let text = String(decoding: pending, as: UTF8.self)
        pending.removeAll(keepingCapacity: true)
        return text
    }

    public var isBuffering: Bool { !pending.isEmpty }

    /// Invalid trailing bytes (not merely unfinished) are reported complete rather than held, so corruption surfaces as one U+FFFD instead of stalling the stream forever.
    public static func completePrefixLength(of bytes: [UInt8]) -> Int {
        let end = bytes.count
        let limit = Swift.max(0, end - 4)
        var index = end - 1
        while index >= limit {
            let byte = bytes[index]
            if byte & 0b1100_0000 == 0b1000_0000 {
                index -= 1
                continue
            }
            guard let length = Self.scalarLength(leadingBy: byte) else { return end }
            return index + length <= end ? end : index
        }
        return end
    }

    /// Ranges exclude UTF-8's overlong/out-of-range leaders (0xC0, 0xC1, 0xF5+), so a corrupt buffer is recognized as corrupt rather than held pending bytes that would complete a sequence no encoder produces.
    private static func scalarLength(leadingBy byte: UInt8) -> Int? {
        switch byte {
            case 0x00 ... 0x7F: 1
            case 0xC2 ... 0xDF: 2
            case 0xE0 ... 0xEF: 3
            case 0xF0 ... 0xF4: 4
            default: nil
        }
    }
}

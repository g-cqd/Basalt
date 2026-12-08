import BasaltCore

/// A generated token's log-probability as an API reports it: the token's text and its bytes (a token can end inside a
/// UTF-8 character, so the text alone does not always round-trip), and the likeliest alternatives' at that step.
public struct TokenLogprobEntry: Sendable, Equatable {
    public struct Alternative: Sendable, Equatable {
        public let text: String
        public let bytes: [UInt8]
        public let logprob: Float
    }

    public let text: String
    public let bytes: [UInt8]
    public let logprob: Float
    public let top: [Alternative]

    init(_ logprob: TokenLogprob, tokenizer: GGUFTokenizer) {
        func spelled(_ token: Int) -> (String, [UInt8]) {
            let bytes = tokenizer.tokenBytes(of: token, skipSpecial: false)
            return (String(decoding: bytes, as: UTF8.self), bytes)
        }
        (text, bytes) = spelled(logprob.token)
        self.logprob = logprob.logprob
        top = logprob.top.map { candidate in
            let (text, bytes) = spelled(candidate.token)
            return Alternative(text: text, bytes: bytes, logprob: candidate.logprob)
        }
    }
}

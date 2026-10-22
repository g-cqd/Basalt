struct TokenPieces: Sendable {
    private let storage: [UInt8]

    private let bounds: [Int]

    var count: Int { bounds.count - 1 }

    /// `literals` (control/user-defined ids, e.g. `<|im_start|>`) skip `encoding`: a byte-level alphabet can't spell them, and SentencePiece encoding would turn the `▁` inside `<start▁of▁turn>` into spaces.
    init(
        tokens: [String], encoding: PieceEncoding, literals: Set<Int>
    ) throws(TokenizerError) {
        var storage: [UInt8] = []
        // Vocabulary entries average six or seven bytes across every checkpoint this reads; reserving eight makes the build one allocation.
        storage.reserveCapacity(tokens.count * 8)
        var bounds: [Int] = [0]
        bounds.reserveCapacity(tokens.count + 1)
        for (identifier, token) in tokens.enumerated() {
            if literals.contains(identifier) {
                storage.append(contentsOf: token.utf8)
            } else {
                try encoding.appendBytes(of: token, to: &storage)
            }
            bounds.append(storage.count)
        }
        self.storage = storage
        self.bounds = bounds
    }

    /// An id outside the vocabulary appends nothing: a sampler producing one is a bug elsewhere, and a replacement character would hide that bug in the model's output instead of surfacing it.
    func appendBytes(of identifier: Int, to bytes: inout [UInt8]) {
        guard identifier >= 0, identifier < count else { return }
        bytes.append(contentsOf: storage[bounds[identifier] ..< bounds[identifier + 1]])
    }
}

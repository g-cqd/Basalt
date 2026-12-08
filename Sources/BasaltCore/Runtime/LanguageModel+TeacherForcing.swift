import Foundation

extension LanguageModel {
    /// One scored token: `log P(token | everything before it)` and whether it was the single most likely token.
    public struct TokenScore: Sendable, Equatable {
        public let logprob: Float
        public let isTop: Bool
    }

    /// Feeds `tokens` at `position ..< position + tokens.count` and scores `targets[i]` against the logits after
    /// `tokens[i]`: teacher forcing, in batches rather than one decode step a token.
    ///
    /// Chunks go through the compiled prefill regions the cache accepts (widest first), a tail too short for any of
    /// them through the compiled decode step, and the head runs over `projectionRows` rows at a time so a long
    /// continuation never holds `rows × vocabulary` logits at once. On a 9B model this reads a continuation at prompt
    /// speed instead of decode speed.
    public func teacherForcedScores(
        feeding tokens: [Int], from position: Int, targets: [Int], cache: any DecoderCache,
        projectionRows: Int = 32, scratch: ScratchArena? = nil
    ) throws(EngineError) -> [TokenScore] {
        guard tokens.count == targets.count, !tokens.isEmpty else {
            throw EngineError.shapeMismatch(expected: [targets.count], actual: [tokens.count])
        }
        let uniform = cache as? any KeyValueCache
        let widths =
            uniform.map { uniform in
                compiledPrefills.keys.filter { $0 > 1 && compiledPrefills[$0]?.accepts(uniform) == true }
                    .sorted(by: >)
            } ?? []
        var scores: [TokenScore] = []
        scores.reserveCapacity(tokens.count)
        var offset = 0
        while offset < tokens.count {
            let remaining = tokens.count - offset
            let chunkPositions = Array(position + offset ..< position + offset + remaining)
            if let uniform, let width = widths.first(where: { $0 <= remaining }), let prefill = compiledPrefills[width]
            {
                try cacheRequirements.validate(cache, tokenCount: width)
                let states = try prefill.normalisedStates(
                    tokens: Array(tokens[offset ..< offset + width]),
                    positions: Array(chunkPositions.prefix(width)), cache: uniform)
                scores += try project(
                    states, rows: width, targets: Array(targets[offset ..< offset + width]), cache: cache,
                    projectionRows: projectionRows, scratch: scratch)
                scratch?.give(states)
                offset += width
            } else if widths.isEmpty, remaining > 1 {
                // No compiled regions: the eager path, which every compiled region is held equal to.
                let states = try normalisedStates(
                    tokens: Array(tokens[offset...]), positions: chunkPositions, cache: cache, scratch: scratch)
                scores += try project(
                    states, rows: remaining, targets: Array(targets[offset...]), cache: cache,
                    projectionRows: projectionRows, scratch: scratch)
                offset = tokens.count
            } else {
                let logits = try logitsOfLastPosition(
                    tokens: [tokens[offset]], positions: [position + offset], cache: cache, scratch: scratch)
                scores.append(Self.score(of: targets[offset], in: logits[...]))
                offset += 1
            }
        }
        return scores
    }

    private func project(
        _ states: MutableTensor, rows: Int, targets: [Int], cache: any DecoderCache, projectionRows: Int,
        scratch: ScratchArena?
    ) throws(EngineError) -> [TokenScore] {
        let view = try states.view(named: "normalised")
        let vocabulary = architecture.vocabularySize
        var scores: [TokenScore] = []
        var start = 0
        while start < rows {
            let end = Swift.min(rows, start + Swift.max(1, projectionRows))
            let logits = try projectAfterForward(try view.rows(start ..< end), cache: cache, scratch: scratch)
                .toFloat32Array()
            guard logits.count == (end - start) * vocabulary else {
                throw EngineError.shapeMismatch(expected: [(end - start) * vocabulary], actual: [logits.count])
            }
            let width = vocabulary
            for row in 0 ..< (end - start) {
                scores.append(Self.score(of: targets[start + row], in: logits[(row * width) ..< ((row + 1) * width)]))
            }
            start = end
        }
        return scores
    }

    /// `log softmax(logits)[token]` and whether `token` has the largest logit; a token outside `logits` has
    /// probability zero.
    public static func score(of token: Int, in logits: ArraySlice<Float>) -> TokenScore {
        let index = logits.startIndex + token
        guard token >= 0, index < logits.endIndex else { return TokenScore(logprob: -.infinity, isTop: false) }
        var maximum = -Float.infinity
        for value in logits where value > maximum { maximum = value }
        var total: Double = 0
        for value in logits { total += Double(expf(value - maximum)) }
        return TokenScore(logprob: logits[index] - maximum - Float(log(total)), isTop: logits[index] >= maximum)
    }
}

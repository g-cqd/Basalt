import BasaltCore
import Foundation

/// Prompt reuse for hybrid models. A recurrent state cannot be cut back to a shorter prefix the way keys and values can:
/// it has folded every token into one matrix. So a stream saves a copy of the whole state at a prompt boundary (the
/// cache's prefix checkpoint), and a later request whose prompt starts with the same tokens up to there restores it and
/// prefills only the rest. The boundary is where the next turn of the same conversation stops agreeing with this
/// prompt: before the generation prompt for a chat, one token before the end for a raw prompt.
extension BasaltEngineSession {
    /// An idle slot whose prefix checkpoint lies inside the prompt's shared prefix, restored there; the longest wins.
    func matchCheckpointedSlot(
        for prompt: [Int]
    ) -> (slotIndex: Int, cache: any KeyValueCache, reusedPrefixCount: Int)? {
        var best: (index: Int, position: Int)?
        for index in slots.indices where !slots[index].inUse {
            guard let rewinding = slots[index].cache as? any RecurrentStateRewinding,
                let position = rewinding.prefixCheckpointPosition, position > 0, position < prompt.count,
                position <= slots[index].tokens.count, position > (best?.position ?? 0),
                slots[index].tokens[..<position].elementsEqual(prompt[..<position])
            else { continue }
            best = (index, position)
        }
        guard let best, let rewinding = slots[best.index].cache as? any RecurrentStateRewinding else { return nil }
        let cache = slots[best.index].cache
        do {
            try rewinding.restorePrefixCheckpoint()
            try cache.requirePrefix(
                best.position, layers: model.architecture.attentionLayerCount(upTo: model.layerCount))
        } catch {
            cache.reset()
            slots[best.index].tokens.removeAll(keepingCapacity: true)
            return nil
        }
        slots[best.index].tokens = Array(prompt[..<best.position])
        slots[best.index].lastUsed = slotTick
        return (best.index, cache, best.position)
    }

    /// Where a stream for `request` saves its prefix checkpoint: `nil` for a model without recurrent state, or when no
    /// boundary short of the whole prompt is known.
    func prefixCheckpointPosition(for request: GenerationRequest, prompt: [Int]) -> Int? {
        guard model.architecture.hybrid != nil, prompt.count > 1 else { return nil }
        if request.rawPrompt != nil { return prompt.count - 1 }
        guard let unshared = unsharedChatSuffix(for: request), unshared < prompt.count else { return nil }
        return prompt.count - unshared
    }

    /// How many tokens at the end of a chat prompt the next turn's prompt does not share: the generation prompt as the
    /// template renders it in this thinking mode, or none at all where the template keeps it in the history (Qwen3.5
    /// with thinking off renders past answers after the same empty reasoning block). Measured once per mode, from a
    /// one-turn conversation and the same conversation one exchange longer, so it holds for whatever the template does
    /// around turns; `nil` when the two share nothing.
    func unsharedChatSuffix(for request: GenerationRequest) -> Int? {
        let key = "\(request.thinking)"
        if let known = unsharedSuffixByThinking[key] { return known >= 0 ? known : nil }
        let opening = GenerationRequest(
            turns: [Turn(role: "user", content: "First question?")], thinking: request.thinking)
        let longer = GenerationRequest(
            turns: [
                Turn(role: "user", content: "First question?"), Turn(role: "assistant", content: "First answer."),
                Turn(role: "user", content: "Second question?")
            ], thinking: request.thinking)
        let short = buildPromptTokens(for: opening)
        let long = buildPromptTokens(for: longer)
        let shared = zip(short, long).prefix { $0 == $1 }.count
        let unshared = shared > 0 ? short.count - shared : -1
        unsharedSuffixByThinking[key] = unshared
        return unshared >= 0 ? unshared : nil
    }
}

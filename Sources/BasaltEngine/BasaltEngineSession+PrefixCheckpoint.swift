import BasaltCore
import Foundation

/// Prompt reuse for hybrid models. A recurrent state cannot be cut back to a shorter prefix the way keys and values can:
/// it has folded every token into one matrix. Two positions in an idle slot are still reusable:
///
/// 1. **The live cache state**, holding the previous turn's prompt and generated answer. When the next turn continues
///    that exact sequence (for example, a multi-turn chat whose history keeps the previous answer verbatim), resuming
///    directly skips prefilling the previous answer as well, with no checkpoint copy.
/// 2. **The prefix checkpoint**, saved at the prompt boundary before generation began (at most `prompt.count - 1` so
///    re-running the same prompt also hits). When the next request diverges inside or before the answer — a reasoning
///    turn whose `<think>` block the chat template strips from history, a branched edit, or regenerating the same
///    prompt — restoring the checkpoint recovers the shared prompt prefix.
extension BasaltEngineSession {
    /// An idle slot whose live state or prefix checkpoint lies inside the prompt's shared prefix; the longest wins.
    func matchCheckpointedSlot(
        for prompt: [Int]
    ) -> (slotIndex: Int, cache: any KeyValueCache, reusedPrefixCount: Int)? {
        let layers = model.architecture.attentionLayerCount(upTo: model.layerCount)
        var best: (index: Int, position: Int, restore: Bool)?
        for index in slots.indices where !slots[index].inUse {
            let cache = slots[index].cache
            let stored = slots[index].tokens
            // 1. Live end-of-turn state: prompt + answer already in the cache, no copy needed.
            let live = stored.count
            if live > (best?.position ?? 0), live < prompt.count, stored.elementsEqual(prompt[..<live]),
                (try? cache.requirePrefix(live, layers: layers)) != nil
            {
                best = (index, live, false)
            }
            // 2. Saved prefix checkpoint: fallback when the next prompt diverges before `live` (stripped reasoning,
            //    regeneration, or a branch).
            if let rewinding = cache as? any RecurrentStateRewinding,
                let position = rewinding.prefixCheckpointPosition, position > (best?.position ?? 0),
                position < prompt.count, position <= stored.count,
                stored[..<position].elementsEqual(prompt[..<position])
            {
                best = (index, position, true)
            }
        }
        guard let best else { return nil }
        let cache = slots[best.index].cache
        if best.restore {
            guard let rewinding = cache as? any RecurrentStateRewinding else { return nil }
            do {
                try rewinding.restorePrefixCheckpoint()
                try cache.requirePrefix(best.position, layers: layers)
            } catch {
                cache.reset()
                slots[best.index].tokens.removeAll(keepingCapacity: true)
                return nil
            }
            slots[best.index].tokens = Array(prompt[..<best.position])
        }
        slots[best.index].lastUsed = slotTick
        return (best.index, cache, best.position)
    }

    /// Where a stream for `request` saves its prefix checkpoint: `nil` for a model without recurrent state, or when no
    /// boundary short of the whole prompt is known. Always at most `prompt.count - 1`, so re-sending the exact same
    /// prompt (regenerate / resample) can also restore it and leave the last token to produce logits.
    func prefixCheckpointPosition(for request: GenerationRequest, prompt: [Int]) -> Int? {
        guard model.architecture.hybrid != nil, prompt.count > 1 else { return nil }
        if request.rawPrompt != nil { return prompt.count - 1 }
        guard let unshared = unsharedChatSuffix(for: request), unshared < prompt.count else { return nil }
        return prompt.count - Swift.max(1, unshared)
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

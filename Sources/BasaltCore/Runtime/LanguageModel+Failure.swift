extension LanguageModel {
    /// The state already advanced before the head runs: losing that forward's logits still requires reset.
    func projectAfterForward(
        _ input: TensorView, cache: any KeyValueCache, scratch: ScratchArena?
    ) throws(EngineError) -> MutableTensor {
        do throws(EngineError) {
            return try project(input, scratch: scratch)
        } catch {
            cache.recurrentState?.invalidateAfterFailure()
            throw error
        }
    }
}

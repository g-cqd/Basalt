/// A cache that can put a recurrent state back where the newest chained decode submission found it.
///
/// A recurrent state cannot be cut back token by token: it has folded every token into one matrix and keeps no
/// record of which wrote what. A chained submission decides several tokens before the host can check any of them
/// against a stop condition, so a stop in the middle of a batch needs the state as it stood before the batch. A cache
/// that holds such a copy conforms; the stream then rewinds to it, truncates the keys and values by the whole batch,
/// and replays the steps it keeps through the ordinary single-step path, which leaves the same state a run that
/// never batched would have.
public protocol RecurrentStateRewinding: KeyValueCache {
    /// Whether the copy taken by the newest chained submission is still the state to return to: nothing has run
    /// on the cache since.
    var holdsBatchStartState: Bool { get }

    /// Restores the recurrent state, and the count of tokens it has consumed, to the start of the newest chained
    /// submission. The keys and values are not touched: the caller truncates them.
    func rewindRecurrentStateToBatchStart() throws(EngineError)

    /// Takes a copy of the whole sequence state, recurrent and key/value alike, to return to with `restoreCheckpoint()`.
    /// One checkpoint is held at a time, separate from the copy a chained batch takes; a reset ends it.
    func saveCheckpoint() throws(EngineError)

    /// Returns the recurrent state, the count of tokens it has consumed and every key/value layer's length to where
    /// `saveCheckpoint()` found them. Refused when nothing was saved since the last reset, or when the key/value
    /// window evicted positions since, which a truncation cannot bring back.
    func restoreCheckpoint() throws(EngineError)

    /// Tokens the recurrent state had consumed where the held checkpoint was taken, or `nil` when none is held. A region that
    /// saves the state after its first token leaves one here without a `saveCheckpoint()` call.
    var checkpointPosition: Int? { get }

    /// Tokens the recurrent state has consumed, read without bringing the host copy current.
    var statePosition: Int { get }
    /// Takes a second checkpoint of the whole sequence state, independent of the one above: speculative steps and the
    /// verify regions that write a checkpoint after their first token never touch it. A stream saves it at a prompt
    /// boundary so that a later request sharing the prompt up to there restores it instead of prefilling again. A reset
    /// ends it.
    func savePrefixCheckpoint() throws(EngineError)
    /// Returns the sequence to the prefix checkpoint, under the conditions `restoreCheckpoint()` sets.
    func restorePrefixCheckpoint() throws(EngineError)
    /// Tokens consumed where the prefix checkpoint was taken, or `nil` when none is held.
    var prefixCheckpointPosition: Int? { get }
}

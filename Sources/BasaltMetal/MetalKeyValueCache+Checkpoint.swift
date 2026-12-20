public import BasaltCore
import Foundation
import Metal
import Synchronization

/// A copy of the whole sequence state, taken on request: what a speculative step returns to when its draft is rejected.
/// SAFETY: accessed solely inside `MetalKeyValueCache`'s `Mutex<RecurrentCheckpoint>` (`recurrentCheckpoint` / `prefixCheckpoint`).
struct RecurrentCheckpoint: @unchecked Sendable {
    var convolution: (any MTLBuffer)?
    var delta: (any MTLBuffer)?

    struct Saved {
        let consumed: Int
        let lengths: [Int]
        let evicted: [Int]
    }

    /// `nil` until a checkpoint is saved, and again after a reset.
    var saved: Saved?
}

/// Which of the cache's two checkpoints: the one speculation saves and restores (and verify regions write), or the
/// prefix checkpoint a stream saves at a prompt boundary for a later request that shares the prompt up to it.
enum CheckpointKind: Sendable {
    case speculative, prefix
}

extension MetalKeyValueCache {
    /// Copies the device state aside on the CPU: shared storage, and nothing is in flight on this cache between submissions.
    public func saveCheckpoint() throws(EngineError) { try save(.speculative) }

    /// Saves the prefix checkpoint: a second copy of the whole sequence state that no speculative step or verify region
    /// writes, so it still marks the prompt boundary a stream saved it at when the next request arrives.
    public func savePrefixCheckpoint() throws(EngineError) { try save(.prefix) }

    public func restoreCheckpoint() throws(EngineError) { try restore(.speculative) }

    /// Returns the sequence to the prefix checkpoint, under the same conditions as `restoreCheckpoint()`.
    public func restorePrefixCheckpoint() throws(EngineError) { try restore(.prefix) }

    public var prefixCheckpointPosition: Int? { prefixCheckpoint.withLock { $0.saved?.consumed } }

    func withCheckpoint<R>(_ kind: CheckpointKind, _ body: (inout RecurrentCheckpoint) -> R) -> R {
        switch kind {
            case .speculative: recurrentCheckpoint.withLock { body(&$0) }
            case .prefix: prefixCheckpoint.withLock { body(&$0) }
        }
    }

    private func save(_ kind: CheckpointKind) throws(EngineError) {
        try requireRecurrentStateIntact()
        let layers = 0 ..< shape.layerCount
        let lengths = layers.map { length(ofLayer: $0) }
        let evicted = layers.map { evictedCount(ofLayer: $0) }
        guard let planes = recurrentPlanes, let store = recurrentStore else {
            withCheckpoint(kind) {
                $0.saved = RecurrentCheckpoint.Saved(consumed: 0, lengths: lengths, evicted: evicted)
            }
            return
        }
        // Brings the device copy current (an upload, if the host path wrote last); the copy below reads it.
        try claimRecurrentStateForDevice()
        let (convolution, delta) = try checkpointBuffers(kind)
        withCheckpoint(kind) { checkpoint in
            unsafe memcpy(convolution.contents(), planes.convolution.contents(), planes.convolution.length)
            unsafe memcpy(delta.contents(), planes.delta.contents(), planes.delta.length)
            checkpoint.saved = RecurrentCheckpoint.Saved(
                consumed: store.consumedTokenCount, lengths: lengths, evicted: evicted)
        }
    }

    /// The checkpoint's two planes, allocated on first use.
    func checkpointBuffers(
        _ kind: CheckpointKind = .speculative
    ) throws(EngineError) -> (convolution: any MTLBuffer, delta: any MTLBuffer) {
        guard let planes = recurrentPlanes else {
            throw EngineError.unsupportedArchitecture(
                feature: "a recurrent checkpoint", detail: "this cache holds no recurrent state")
        }
        let buffers = withCheckpoint(kind) { planes.copies(into: &$0.convolution, &$0.delta) }
        guard let buffers else {
            throw EngineError.allocationTooLarge(
                requested: planes.convolution.length + planes.delta.length,
                limit: planes.convolution.device.maxBufferLength)
        }
        return buffers
    }

    /// What the cache holds before a region that saves the state after its first token runs.
    func checkpointBaseline() -> RecurrentCheckpoint.Saved {
        let layers = 0 ..< shape.layerCount
        return RecurrentCheckpoint.Saved(
            consumed: recurrentStore?.consumedTokenCount ?? 0, lengths: layers.map { length(ofLayer: $0) },
            evicted: layers.map { evictedCount(ofLayer: $0) })
    }

    /// Records that a region wrote the state after its first token into the checkpoint: one token past `baseline`, every
    /// layer it appended to one position longer. A region that evicted holds no checkpoint, since a restore could not
    /// bring the evicted position back.
    func noteCheckpointAfterFirstToken(from baseline: RecurrentCheckpoint.Saved, layers: Set<Int>) {
        let evicted = (0 ..< shape.layerCount).map { evictedCount(ofLayer: $0) }
        let saved =
            evicted == baseline.evicted
            ? RecurrentCheckpoint.Saved(
                consumed: baseline.consumed + 1,
                lengths: baseline.lengths.enumerated().map { layers.contains($0.offset) ? $0.element + 1 : $0.element },
                evicted: evicted)
            : nil
        recurrentCheckpoint.withLock { $0.saved = saved }
    }

    public var checkpointPosition: Int? { recurrentCheckpoint.withLock { $0.saved?.consumed } }

    public var statePosition: Int { recurrentStore?.consumedTokenCount ?? 0 }

    private func restore(_ kind: CheckpointKind) throws(EngineError) {
        try requireRecurrentStateIntact()
        let held = withCheckpoint(kind) { checkpoint in
            checkpoint.saved.map { ($0, checkpoint.convolution, checkpoint.delta) }
        }
        guard let (saved, convolution, delta) = held else {
            throw EngineError.unsupportedArchitecture(
                feature: "restoring a checkpoint", detail: "none was saved since the cache was last reset")
        }
        for layer in 0 ..< shape.layerCount {
            guard evictedCount(ofLayer: layer) == saved.evicted[layer],
                length(ofLayer: layer) >= saved.lengths[layer]
            else {
                throw EngineError.unsupportedArchitecture(
                    feature: "restoring a checkpoint across an eviction",
                    detail: "the key/value window dropped positions since the checkpoint, which cannot be brought back")
            }
            try KeyValueCacheTruncation.validate(
                keeping: saved.lengths[layer], resident: length(ofLayer: layer),
                evicted: evictedCount(ofLayer: layer),
                recurrentPosition: recurrentStore == nil ? nil : saved.consumed)
        }
        // Preflight every layer before either half changes; then align recurrence before trimming attention.
        if let planes = recurrentPlanes, let store = recurrentStore, let convolution, let delta {
            restorePlanes(planes, from: (convolution, delta), consumed: saved.consumed, store: store)
        }
        for layer in 0 ..< shape.layerCount {
            try truncate(toLength: saved.lengths[layer], layer: layer)
        }
        invalidateBatchStart()
    }
}

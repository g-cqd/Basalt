public import BasaltCore
import Foundation
import Metal
import Synchronization

/// A copy of the whole sequence state, taken on request: what a speculative step returns to when its draft is rejected.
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

extension MetalKeyValueCache {
    /// Copies the device state aside on the CPU: shared storage, and nothing is in flight on this cache between submissions.
    public func saveCheckpoint() throws(EngineError) {
        try requireRecurrentStateIntact()
        let layers = 0 ..< shape.layerCount
        let lengths = layers.map { length(ofLayer: $0) }
        let evicted = layers.map { evictedCount(ofLayer: $0) }
        guard let planes = recurrentPlanes, let store = recurrentStore else {
            recurrentCheckpoint.withLock {
                $0.saved = RecurrentCheckpoint.Saved(consumed: 0, lengths: lengths, evicted: evicted)
            }
            return
        }
        // Brings the device copy current (an upload, if the host path wrote last); the copy below reads it.
        try claimRecurrentStateForDevice()
        let (convolution, delta) = try checkpointBuffers()
        recurrentCheckpoint.withLock { checkpoint in
            unsafe memcpy(convolution.contents(), planes.convolution.contents(), planes.convolution.length)
            unsafe memcpy(delta.contents(), planes.delta.contents(), planes.delta.length)
            checkpoint.saved = RecurrentCheckpoint.Saved(
                consumed: store.consumedTokenCount, lengths: lengths, evicted: evicted)
        }
    }

    /// The checkpoint's two planes, allocated on first use.
    func checkpointBuffers() throws(EngineError) -> (convolution: any MTLBuffer, delta: any MTLBuffer) {
        guard let planes = recurrentPlanes else {
            throw EngineError.unsupportedArchitecture(
                feature: "a recurrent checkpoint", detail: "this cache holds no recurrent state")
        }
        let buffers = recurrentCheckpoint.withLock { checkpoint in
            if checkpoint.convolution == nil || checkpoint.delta == nil {
                checkpoint.convolution = planes.convolution.device.makeBuffer(
                    length: planes.convolution.length, options: .storageModeShared)
                checkpoint.delta = planes.delta.device.makeBuffer(
                    length: planes.delta.length, options: .storageModeShared)
            }
            return checkpoint.convolution.flatMap { convolution in checkpoint.delta.map { (convolution, $0) } }
        }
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

    public func restoreCheckpoint() throws(EngineError) {
        try requireRecurrentStateIntact()
        let held = recurrentCheckpoint.withLock { checkpoint in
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
        }
        for layer in 0 ..< shape.layerCount {
            try truncate(toLength: saved.lengths[layer], layer: layer)
        }
        guard let planes = recurrentPlanes, let store = recurrentStore, let convolution, let delta else {
            return
        }
        recurrentAuthority.withLock { authority in
            unsafe memcpy(planes.convolution.contents(), convolution.contents(), planes.convolution.length)
            unsafe memcpy(planes.delta.contents(), delta.contents(), planes.delta.length)
            // The host copy is the stale one now; only its counter is brought back, with the calls the store has.
            store.reset()
            store.advance(by: saved.consumed)
            authority = .device
        }
        invalidateBatchStart()
    }
}

public import BasaltCore
import Foundation
import Metal
import Synchronization

/// Which copy of a hybrid model's recurrent state is the current one.
enum RecurrentAuthority: Sendable, Equatable {
    /// Host and device hold the same bytes.
    case coherent
    /// The host path may have rewritten its copy; the device mirror is behind.
    case host
    /// A compiled region has rewritten the device mirror; the host copy is behind.
    case device
    /// A submission that rewrites the state failed after it was committed: the device mirror may hold some of a token
    /// or all of it, and neither copy is the state. Only a reset or an explicit upload ends this.
    case lost
}

/// The two device buffers a compiled region rewrites in place: every linear-attention block's convolution history
/// and delta-rule matrices, in the host store's own layout (`[layer][tap][channel]` and
/// `[layer][valueHead][valueRow][keyColumn]`, fp32), so a copy between the two is a `memcpy` and a comparison is
/// bit for bit.
///
/// SAFETY: buffer references are immutable after `init`; contents change only under the cache's lock or one command buffer at a time.
struct RecurrentPlanes: @unchecked Sendable {
    let convolution: any MTLBuffer
    let delta: any MTLBuffer

    /// Floats one block's state occupies in each buffer.
    let convolutionStride: Int
    let deltaStride: Int
    let layerCount: Int

    init(shape: RecurrentStateShape, on backend: MetalBackend) throws(EngineError) {
        let geometry = shape.geometry
        convolutionStride = geometry.convolutionStateCount
        deltaStride = geometry.deltaStateCount
        layerCount = shape.layerCount
        let float = MemoryLayout<Float>.stride
        // At least one element, so a model with no linear block (a degenerate hybrid) still gets a bindable buffer.
        let convolutionBytes = Swift.max(shape.layerCount * convolutionStride, 1) * float
        let deltaBytes = Swift.max(shape.layerCount * deltaStride, 1) * float
        let limit = backend.capabilities.maxAllocationBytes
        guard convolutionBytes <= limit, deltaBytes <= limit,
            let convolution = backend.context.emptyBuffer(byteCount: convolutionBytes),
            let delta = backend.context.emptyBuffer(byteCount: deltaBytes)
        else {
            throw EngineError.allocationTooLarge(
                requested: Swift.max(convolutionBytes, deltaBytes), limit: limit)
        }
        // Zeroed explicitly for the reason the key/value planes are: `makeBuffer(length:)` is not documented as zero-filled.
        unsafe memset(convolution.contents(), 0, convolutionBytes)
        unsafe memset(delta.contents(), 0, deltaBytes)
        self.convolution = convolution
        self.delta = delta
    }

    /// The two buffers held in `convolution` and `delta`, allocated the size of these planes the first time they are asked
    /// for: a copy of the state is taken into them.
    func copies(
        into convolution: inout (any MTLBuffer)?, _ delta: inout (any MTLBuffer)?
    ) -> (convolution: any MTLBuffer, delta: any MTLBuffer)? {
        if convolution == nil || delta == nil, let fresh = copies() {
            (convolution, delta) = (fresh.convolution, fresh.delta)
        }
        return convolution.flatMap { held in delta.map { (held, $0) } }
    }

    /// Two buffers the size of these planes, for a copy of the state to be taken into.
    func copies() -> (convolution: any MTLBuffer, delta: any MTLBuffer)? {
        guard
            let convolution = convolution.device.makeBuffer(
                length: convolution.length, options: .storageModeShared),
            let delta = delta.device.makeBuffer(length: delta.length, options: .storageModeShared)
        else { return nil }
        return (convolution, delta)
    }

    func zero() {
        unsafe memset(convolution.contents(), 0, convolution.length)
        unsafe memset(delta.contents(), 0, delta.length)
    }
}

/// The recurrent state's two homes, and the explicit pair of copies that keeps them in step.
///
/// The device mirror is what a compiled region reads and writes; the host store is what the per-operation path,
/// the oracle and the tests read. Neither is ever read stale: `recurrentState` reads the device back first when a
/// region was the last writer, and a region uploads first when the host path was.
extension MetalKeyValueCache {
    /// The host store, current. **Stale after a compiled region writes**: the region rewrites the device mirror in
    /// place and the host store is behind until it is read back, so a caller that held the store across a region's
    /// run and reads it again without asking here sees the state from before. This accessor reads the device back
    /// first when a region wrote last. The caller may rewrite what it is handed, so the device mirror is then
    /// treated as behind, and the next region uploads it before it runs.
    ///
    /// `nil` only for a model without recurrent state, as the protocol says. A state lost to a failed submission
    /// (`RecurrentAuthority.lost`) is still handed out, unchanged, and the cache refuses elsewhere: a region will not claim
    /// it, and the key/value half refuses to plan or append (`requireRecurrentStateIntact()`), which every forward pass of a
    /// hybrid model reaches at its first attention block.
    public var recurrentState: RecurrentStateStore? {
        guard let recurrentStore else { return nil }
        recurrentAuthority.withLock { authority in
            guard authority != .lost else { return }
            if authority == .device { copyDeviceStateToHost() }
            authority = .host
        }
        // The caller may rewrite what it is handed, and the copy a chained batch took no longer describes the state.
        invalidateBatchStart()
        return recurrentStore
    }

    /// Copies the device state into the host store and leaves the two coherent. Does nothing unless a region wrote last.
    public func readBackRecurrentState() {
        recurrentAuthority.withLock { authority in
            guard authority == .device else { return }
            copyDeviceStateToHost()
            authority = .coherent
        }
    }

    /// Copies the host store onto the device unconditionally and leaves the two coherent. The one way, beside a reset,
    /// out of a device-lost state: the caller states what the state is. An invalid host forward still requires reset.
    public func uploadRecurrentState() {
        recurrentAuthority.withLock { authority in
            copyHostStateToDevice()
            authority = .coherent
        }
        invalidateBatchStart()
    }

    /// Called before a region that rewrites the state is submitted: brings the device current, and records that from
    /// here on the host copy is the stale one.
    func claimRecurrentStateForDevice() throws(EngineError) {
        guard recurrentStore?.isIntact != false else { throw EngineError.cacheStateInvalid }
        let lost = recurrentAuthority.withLock { authority in
            guard authority != .lost else { return true }
            if authority == .host { copyHostStateToDevice() }
            authority = .device
            return false
        }
        guard !lost else { throw Self.lostState }
        // Whatever runs next moves the state on from any copy taken before it.
        invalidateBatchStart()
    }

    /// Refuses when a failed submission has left the state lost: called wherever a forward pass touches the cache, so that
    /// neither path continues a sequence from a state that holds a token once, partly or not at all.
    func requireRecurrentStateIntact() throws(EngineError) {
        guard recurrentStore != nil else { return }
        guard recurrentStore?.isIntact != false else { throw EngineError.cacheStateInvalid }
        if recurrentAuthority.withLock({ $0 == .lost }) { throw Self.lostState }
    }

    static let lostState = EngineError.unsupportedArchitecture(
        feature: "continuing from a recurrent state a failed submission left",
        detail:
            "a region that rewrites the state failed after it was committed, so the state may hold the "
            + "token once, partly or not at all. Reset the cache, or upload a state")

    /// Called when a submission that rewrites the state failed after it was committed.
    func markRecurrentStateLost() {
        recurrentAuthority.withLock { $0 = .lost }
        invalidateBatchStart()
    }

    /// Never called with the authority lock held, so the two locks are never nested in either order.
    func invalidateBatchStart() {
        recurrentSnapshot.withLock { $0.consumed = nil }
    }

    /// Counts tokens on the host store without touching its tensors, so a region that ran does not pay a read-back
    /// to say so.
    func advanceRecurrentState(by count: Int) {
        recurrentStore?.advance(by: count)
    }

    func resetRecurrentState() {
        recurrentAuthority.withLock { authority in
            recurrentStore?.reset()
            recurrentPlanes?.zero()
            authority = .coherent
        }
        // A fresh sequence has no batch to return to; the copy held would put the last sequence's state back.
        invalidateBatchStart()
        recurrentCheckpoint.withLock { $0.saved = nil }
        prefixCheckpoint.withLock { $0.saved = nil }
    }

    private func copyDeviceStateToHost() { copyState(toDevice: false) }

    private func copyHostStateToDevice() { copyState(toDevice: true) }

    /// Both directions run under `recurrentAuthority`'s lock and, for the device side, only while no command buffer is
    /// in flight on this cache: a region's submission blocks until the GPU is done.
    private func copyState(toDevice: Bool) {
        guard let recurrentStore, let recurrentPlanes else { return }
        let float = MemoryLayout<Float>.stride
        for slot in 0 ..< recurrentPlanes.layerCount {
            let pairs: [(plane: any MTLBuffer, stride: Int)] = [
                (recurrentPlanes.convolution, recurrentPlanes.convolutionStride),
                (recurrentPlanes.delta, recurrentPlanes.deltaStride)
            ]
            recurrentStore.withState(ofRecurrentLayer: slot) { (convolution, delta) in
                for (index, pair) in pairs.enumerated() {
                    let device = unsafe pair.plane.contents() + slot * pair.stride * float
                    let byteCount = pair.stride * float
                    if toDevice {
                        let tensor = index == 0 ? convolution : delta
                        unsafe tensor.withUnsafeBytes { raw in
                            guard let base = raw.baseAddress else { return }
                            unsafe device.copyMemory(from: base, byteCount: byteCount)
                        }
                    } else if index == 0 {
                        unsafe convolution.withUnsafeMutableBytes { raw in
                            guard let base = raw.baseAddress else { return }
                            unsafe base.copyMemory(from: device, byteCount: byteCount)
                        }
                    } else {
                        unsafe delta.withUnsafeMutableBytes { raw in
                            guard let base = raw.baseAddress else { return }
                            unsafe base.copyMemory(from: device, byteCount: byteCount)
                        }
                    }
                }
            }
        }
    }
}

/// The state as the newest chained submission found it, so that a stop token in the middle of a batch can be undone.
/// SAFETY: accessed solely inside `MetalKeyValueCache`'s `Mutex<RecurrentSnapshot>`.
struct RecurrentSnapshot: @unchecked Sendable {
    var convolution: (any MTLBuffer)?
    var delta: (any MTLBuffer)?

    /// Tokens the state had consumed when the copy was taken; `nil` when the copy is not (or no longer) the state to
    /// return to.
    var consumed: Int?
}

extension MetalKeyValueCache {
    /// The buffers a chained submission copies the state into, allocated on first use: a cache that never chains pays
    /// nothing for them.
    func recurrentSnapshotBuffers() -> (convolution: any MTLBuffer, delta: any MTLBuffer)? {
        guard let planes = recurrentPlanes else { return nil }
        return recurrentSnapshot.withLock { planes.copies(into: &$0.convolution, &$0.delta) }
    }

    /// Records that the copy a chained submission took holds the state after `consumed` tokens. Called once the
    /// submission has completed, before the host store's counter moves on.
    func noteBatchStart(consumed: Int) {
        recurrentSnapshot.withLock { $0.consumed = consumed }
    }

    public var holdsBatchStartState: Bool {
        recurrentSnapshot.withLock { $0.consumed != nil }
    }

    public func rewindRecurrentStateToBatchStart() throws(EngineError) {
        guard let planes = recurrentPlanes, let recurrentStore else {
            throw EngineError.unsupportedArchitecture(
                feature: "rewinding a recurrent state", detail: "this cache holds none")
        }
        // Read under one lock and used under the other, never both at once.
        let saved = recurrentSnapshot.withLock { snapshot in
            snapshot.consumed.flatMap { consumed in
                snapshot.convolution.flatMap { convolution in
                    snapshot.delta.map { (consumed, convolution, $0) }
                }
            }
        }
        guard let (consumed, convolution, delta) = saved else {
            throw EngineError.unsupportedArchitecture(
                feature: "rewinding a recurrent state",
                detail:
                    "no chained submission has left a copy of the state to return to, or "
                    + "something has run on the cache since it did")
        }
        restorePlanes(planes, from: (convolution, delta), consumed: consumed, store: recurrentStore)
    }

    /// Copies a saved state back into the live planes and brings the host store's counter to `consumed`. The host copy is
    /// the stale one afterwards; only its counter moves, with the calls the store has.
    func restorePlanes(
        _ planes: RecurrentPlanes, from saved: (convolution: any MTLBuffer, delta: any MTLBuffer), consumed: Int,
        store: RecurrentStateStore
    ) {
        recurrentAuthority.withLock { authority in
            unsafe memcpy(planes.convolution.contents(), saved.convolution.contents(), planes.convolution.length)
            unsafe memcpy(planes.delta.contents(), saved.delta.contents(), planes.delta.length)
            store.reset()
            store.advance(by: consumed)
            authority = .device
        }
    }

    func markRestoredRecurrentDeviceState(consumed: Int, store: RecurrentStateStore) {
        recurrentAuthority.withLock { authority in
            store.reset()
            store.advance(by: consumed)
            authority = .device
        }
    }

    /// Bytes of device memory the recurrent state, the copy a chained submission takes of it and the two checkpoints
    /// occupy.
    var recurrentResidentByteCount: Int {
        let live = (recurrentPlanes?.convolution.length ?? 0) + (recurrentPlanes?.delta.length ?? 0)
        let held = recurrentSnapshot.withLock { ($0.convolution?.length ?? 0) + ($0.delta?.length ?? 0) }
        let checkpoint = recurrentCheckpoint.withLock { ($0.convolution?.length ?? 0) + ($0.delta?.length ?? 0) }
        let prefix = prefixCheckpoint.withLock { ($0.convolution?.length ?? 0) + ($0.delta?.length ?? 0) }
        return live + held + checkpoint + prefix
    }
}

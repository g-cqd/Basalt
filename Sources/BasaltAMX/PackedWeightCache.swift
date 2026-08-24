import BasaltCore
import CBasaltAMX
import Foundation
import Synchronization

/// One weight matrix already gathered into the coprocessor's panel layout.
///
/// The layout is `ceil(n/32)` panels, each `roundUp(k, 8)` rows of 32 fp16
/// lanes, which is what the microkernel's `ldx` sequence walks. Producing it is
/// a transposing gather — the weights are stored one row per output feature and
/// the kernel wants one row per *reduction step* — so it is real work, O(*n*·*k*),
/// and doing it per token instead of per model is the difference the split entry
/// points exist to make.
///
/// ### Concurrency
/// Unchecked, and the reason is narrow enough to state: the buffer is written
/// exactly once, inside ``init(weights:columns:inner:)``, before any reference to
/// it escapes, and is read-only for the rest of its life. Nothing here ever
/// writes through one after publication.
///
/// ### Memory safety
/// `@safe` is an assertion, and this is what it rests on: the pointer is
/// obtained from one allocation, released by `deinit` and by nothing else, and
/// its length is fixed at construction by the same function the kernel uses to
/// size its reads. There is no index arithmetic on this side of the boundary at
/// all — the panels are handed to the microkernel whole.
@safe final class PackedPanels: @unchecked Sendable {
    /// 128-byte aligned, because that is the alignment the kernel was verified
    /// at. The ISA table records no alignment *requirement* on the load words,
    /// but the 42 self-checks were run against aligned panels and there is no
    /// reason to ship a configuration nobody measured.
    let base: UnsafeMutableRawPointer
    let byteCount: Int

    /// Gathers `weights` — `columns` rows of `inner`, dense fp16 — into panels.
    ///
    /// - Returns: `nil` when the allocator refuses, which for a matrix this size
    ///   is a real possibility and not a programmer error.
    /// - Complexity: O(*columns* · *inner*), once per weight tensor.
    init?(weights: TensorView, columns: Int, inner: Int) {
        let needed = Int(amx_packed_operand_bytes(Int32(columns), Int32(inner)))
        // `aligned_alloc` on Darwin rejects a size that is not a multiple of the
        // alignment, and returns NULL rather than trapping when it cannot serve
        // the request — which is why it is used here instead of
        // `UnsafeMutableRawPointer.allocate`, whose failure is a trap.
        byteCount = (needed + 127) & ~127
        guard needed > 0, let allocation = unsafe aligned_alloc(128, byteCount) else {
            return nil
        }
        unsafe base = allocation
        // Packing is NEON, not AMX: the gather is loads, `vtrn` and stores, and
        // it issues no coprocessor word. It therefore does *not* need an
        // ``AMXThreadToken`` and deliberately runs on the caller's thread, so the
        // one worker is never blocked gathering a matrix it could be multiplying.
        unsafe weights.withUnsafeBytes { raw in
            guard let source = raw.baseAddress else { return }
            unsafe amx_pack_bt(
                source.assumingMemoryBound(to: Float16.self), allocation,
                Int32(columns), Int32(inner), Int32(inner))
        }
    }

    deinit { unsafe free(base) }
}

/// Packed weight matrices, kept alive between calls.
///
/// **Why this exists.** The coprocessor's split entry points let a weight matrix
/// be packed once and multiplied many times, and that is not a micro-optimisation
/// — it is the difference between the API's own number and the number an
/// inference engine sees. Packing both operands inside every call, at a 2048-wide
/// shape with K = 4096, measured 1085.9 GFLOP/s against 1184.0 for the same
/// kernel with the weights packed at load and 1219.6 for the microkernel alone.
/// A decode step re-reads the same projection every token, so per-call packing
/// pays that gather over and over for a matrix that has not changed.
///
/// **Why the key is an address and not a tensor name.** This layer never sees a
/// tensor's name and should not: a `TensorView` is a window onto mapped pages,
/// and two views of the same bytes at the same shape are the same matrix
/// whatever the loader called them.
///
/// **The one thing it costs.** Unlike the GPU's zero-copy wrap, a packed panel
/// is an anonymous *copy*, roughly the size of the fp16 weights it came from.
/// That is why the budget is a fraction of physical memory rather than most of
/// it: this cache is the only thing in this backend that grows the resident set.
///
/// ### Concurrency
/// `Sendable` by holding the store behind a `Mutex`. `make` runs under the lock
/// on purpose — two threads racing on the same projection should gather it once,
/// not twice.
final class PackedWeightCache: Sendable {
    private struct Key: Hashable {
        let base: UInt
        let length: Int
        let columns: Int
        let inner: Int
    }

    private struct Store {
        var entries: [Key: PackedPanels] = [:]
        /// Insertion order, so eviction is oldest-first rather than arbitrary.
        var order: [Key] = []
        var residentBytes = 0
    }

    private let store = Mutex(Store())
    private let budgetBytes: Int

    init(budgetBytes: Int) {
        self.budgetBytes = Swift.max(budgetBytes, 0)
    }

    /// The panels for `weights`, gathering them on a miss.
    ///
    /// - Throws: ``EngineError/allocationTooLarge(requested:limit:)`` when the
    ///   allocator refuses the panels, which is the caller's cue to split the
    ///   matrix by rows rather than to free something.
    /// - Complexity: O(1) on a hit; O(*columns* · *inner*) on a miss. Eviction is
    ///   O(*k*) in the entries it drops, and drops none in steady state.
    func panels(
        for weights: TensorView, columns: Int, inner: Int
    ) throws(EngineError) -> PackedPanels {
        let address = unsafe weights.withUnsafeBytes { UInt(bitPattern: $0.baseAddress) }
        let key = Key(
            base: address, length: weights.bytes.count, columns: columns, inner: inner)
        let found = store.withLock { store -> PackedPanels? in
            if let existing = store.entries[key] { return existing }
            guard let made = PackedPanels(weights: weights, columns: columns, inner: inner)
            else { return nil }
            store.entries[key] = made
            store.order.append(key)
            store.residentBytes += made.byteCount
            // The new entry is evictable like any other, so a single matrix
            // larger than the whole budget is packed, used and dropped rather
            // than refused — the caller's own reference keeps it alive for the
            // call it was made for.
            while store.residentBytes > budgetBytes, !store.order.isEmpty {
                let oldest = store.order.removeFirst()
                if let dropped = store.entries.removeValue(forKey: oldest) {
                    store.residentBytes -= dropped.byteCount
                }
            }
            return made
        }
        guard let found else {
            throw EngineError.allocationTooLarge(
                requested: Int(amx_packed_operand_bytes(Int32(columns), Int32(inner))),
                limit: budgetBytes)
        }
        return found
    }

    /// Drops every entry. Not called by the backend, which has no notion of a
    /// model being unloaded; it exists so a host that does can hand the memory
    /// back without waiting for the budget to force it.
    func removeAll() {
        store.withLock { store in
            store.entries.removeAll()
            store.order.removeAll()
            store.residentBytes = 0
        }
    }

    /// Bytes currently held, for tests and diagnostics.
    var residentBytes: Int { store.withLock { $0.residentBytes } }
}

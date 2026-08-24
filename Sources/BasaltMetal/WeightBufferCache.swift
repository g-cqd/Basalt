import Foundation
import Metal
import Synchronization

/// Wrapped weight buffers, kept alive between calls.
///
/// **Why this exists.** `makeBuffer(bytesNoCopy:)` copies nothing, but it is not
/// free: it makes the pages resident and wired, and the cost scales with the
/// region. Measured through this backend, wrapping runs at roughly 21 µs per
/// MiB — invisible on a 5 MB projection, and *half the total time* on a 256 MiB
/// one, where a 5.5 ms dispatch was paying another 5.5 ms to be handed its
/// weights. Since a decode step re-reads the same weight tensor every token,
/// paying that once per model rather than once per token is the difference
/// between zero-copy being a real saving and being a slogan.
///
/// **Why the key is a page address and not a tensor name.** This layer never
/// sees a tensor. It sees the page-aligned base and rounded length that
/// `bytesNoCopy` demands, and two tensors that share a page range legitimately
/// share a buffer — the byte offset that distinguishes them is passed to the
/// kernel separately, so sharing is correct rather than a collision.
///
/// **The lifetime invariant, stated once.** An entry holds the `Data` it wrapped.
/// That is what keeps the mapping alive: the buffer points into pages this cache
/// does not own, and a `Data` whose last reference dropped would unmap them
/// under the GPU. Holding it also pins the address, because `Data` does not
/// relocate storage that is still referenced.
///
/// ### Concurrency
/// `Sendable` by holding everything behind a `Mutex`, which is the reason this
/// is a class rather than more fields on ``MetalContext``: `MTLBuffer` is one of
/// the few Metal types the macOS 27 SDK does *not* annotate `Sendable`, so the
/// lock is what makes storing one across calls legitimate rather than merely
/// convenient.
final class WeightBufferCache: Sendable {
    /// A buffer that may leave the lock's isolation region.
    ///
    /// The one unchecked conformance in this module, and the reason it is sound
    /// is narrow enough to state: these buffers wrap *weights*, which this
    /// backend only ever reads, and Metal permits a buffer to be encoded from
    /// any thread so long as nobody mutates its contents concurrently. Nothing
    /// here writes through one.
    ///
    /// The alternative — holding the mutex across the dispatch — would serialise
    /// every caller behind a `waitUntilCompleted`, which is a worse trade than
    /// an audited escape hatch confined to one type.
    struct Wrapped: @unchecked Sendable {
        let buffer: any MTLBuffer
    }

    private struct Key: Hashable {
        let base: UInt
        let length: Int
    }

    private struct Entry {
        let buffer: Wrapped
        /// Retained solely to keep the wrapped pages mapped. Never read.
        let backing: Data
    }

    private struct Store {
        var entries: [Key: Entry] = [:]
        /// Insertion order, so eviction is oldest-first rather than arbitrary.
        var order: [Key] = []
        var residentBytes = 0
    }

    private let store = Mutex(Store())

    /// Bytes this cache may keep wired.
    ///
    /// Wired pages cannot be evicted by the kernel, so an unbounded cache on a
    /// 16 GiB machine is a way to run out of memory that looks like someone
    /// else's fault. Half the device's working set leaves room for the
    /// activations, the outputs, and everything not this backend.
    private let budgetBytes: Int

    init(budgetBytes: Int) {
        self.budgetBytes = Swift.max(budgetBytes, 0)
    }

    /// The buffer wrapping `[base, base + length)`, making one if needed.
    ///
    /// - Parameters:
    ///   - backing: the `Data` whose pages these are, retained by the entry.
    ///   - make: builds the buffer on a miss. Called under the lock, which is
    ///     deliberate: two threads racing on the same weight tensor should wire
    ///     it once, not twice.
    /// - Returns: `nil` only when `make` returns `nil`.
    /// - Complexity: O(1) amortised on a hit; eviction is O(*k*) in the entries
    ///   it drops, and drops none in steady state.
    func buffer(
        base: UInt, length: Int, backing: Data, make: () -> Wrapped?
    ) -> Wrapped? {
        let key = Key(base: base, length: length)
        return store.withLock { store -> Wrapped? in
            if let existing = store.entries[key] { return existing.buffer }
            guard let buffer = make() else { return nil }
            store.entries[key] = Entry(buffer: buffer, backing: backing)
            store.order.append(key)
            store.residentBytes += length
            // The freshly inserted entry is evictable like any other: a single
            // tensor larger than the whole budget is wrapped, used, and dropped
            // rather than refused, and the caller's own reference keeps it valid
            // for the call it was made for.
            while store.residentBytes > budgetBytes, !store.order.isEmpty {
                let oldest = store.order.removeFirst()
                if store.entries.removeValue(forKey: oldest) != nil {
                    store.residentBytes -= oldest.length
                }
            }
            return buffer
        }
    }

    /// Drops every entry, unwiring the pages.
    ///
    /// Not called by the backend, which has no notion of a model being unloaded.
    /// It exists so that a host which does can hand the memory back without
    /// waiting for the budget to force it.
    func removeAll() {
        store.withLock { store in
            store.entries.removeAll()
            store.order.removeAll()
            store.residentBytes = 0
        }
    }

    /// Bytes currently wired by this cache, for tests and diagnostics.
    var residentBytes: Int { store.withLock { $0.residentBytes } }
}

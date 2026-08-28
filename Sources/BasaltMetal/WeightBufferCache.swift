import Foundation
import Metal
import Synchronization

/// Sendable by holding everything behind a Mutex — MTLBuffer is one of the few Metal types the SDK does not annotate Sendable, so the lock is what makes storing one across calls legitimate.
final class WeightBufferCache: Sendable {
    /// @unchecked Sendable: these buffers wrap weights this backend only reads, and Metal permits encoding from any thread as long as nobody mutates concurrently — nothing here writes.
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
        var order: [Key] = []
        var residentBytes = 0
    }

    private let store = Mutex(Store())

    /// Wired pages can't be evicted by the OS, so an unbounded cache risks running out of memory that looks like someone else's fault.
    private let budgetBytes: Int

    init(budgetBytes: Int) {
        self.budgetBytes = Swift.max(budgetBytes, 0)
    }

    /// make is called under the lock deliberately — two threads racing on the same weight tensor should wire it once, not twice.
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
            while store.residentBytes > budgetBytes, !store.order.isEmpty {
                let oldest = store.order.removeFirst()
                if store.entries.removeValue(forKey: oldest) != nil {
                    store.residentBytes -= oldest.length
                }
            }
            return buffer
        }
    }

    func removeAll() {
        store.withLock { store in
            store.entries.removeAll()
            store.order.removeAll()
            store.residentBytes = 0
        }
    }

    var residentBytes: Int { store.withLock { $0.residentBytes } }
}

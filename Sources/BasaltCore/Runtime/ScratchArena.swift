import Synchronization

import struct Foundation.Data

/// Safe by construction — `MutableTensor`'s copy-on-write `Data` means a `give(_:)` while a view still points into the buffer costs a copy, not an aliasing bug — and `Sendable` via a `Mutex` rather than an actor, since a hop would cost more than the allocation it avoids.
public final class ScratchArena: Sendable {
    private struct Storage {
        var free: [Int: [Data]] = [:]
        var served = 0
        var allocated = 0
        var returned = 0
    }

    private let storage = Mutex(Storage())

    private let depth: Int

    /// Below 64 KiB, Darwin serves allocations from the small-object allocator (worth pooling); at/above it, pages arrive pre-zeroed from the VM system, and pooling measured 1.6% slower on the logit row.
    private static let poolingCeiling = 64 << 10

    /// `depth: 0` disables pooling entirely (every borrow allocates) — useful as a control when pooling is suspected of a bug.
    public init(depth: Int = 24) {
        self.depth = Swift.max(depth, 0)
    }

    /// Always returns zeroed storage (matching `MutableTensor.init(dataType:shape:)`) — some kernels (e.g. attention over an empty cache) write only part of their output and rely on the rest already being zero.
    public func take(dataType: TensorDataType, shape: TensorShape) -> MutableTensor {
        let bytes = dataType.byteCount(forElements: shape.elementCount)
        guard bytes < Self.poolingCeiling else {
            return MutableTensor(dataType: dataType, shape: shape)
        }
        let recycled: Data? = storage.withLock { state in
            guard var bucket = state.free[bytes], let last = bucket.popLast() else {
                state.allocated += 1
                return nil
            }
            state.free[bytes] = bucket
            state.served += 1
            return last
        }
        guard var buffer = recycled else {
            return MutableTensor(dataType: dataType, shape: shape)
        }
        buffer.resetBytes(in: buffer.startIndex ..< buffer.endIndex)
        // Cannot throw: `bytes` was computed from this dataType and shape.
        guard let tensor = try? MutableTensor(dataType: dataType, shape: shape, bytes: buffer) else {
            return MutableTensor(dataType: dataType, shape: shape)
        }
        return tensor
    }

    public func give(_ tensor: consuming MutableTensor) {
        guard depth > 0 else { return }
        let buffer = tensor.bytes
        guard !buffer.isEmpty, buffer.count < Self.poolingCeiling else { return }
        storage.withLock { state in
            var bucket = state.free[buffer.count] ?? []
            guard bucket.count < depth else { return }
            bucket.append(buffer)
            state.free[buffer.count] = bucket
            state.returned += 1
        }
    }

    /// Releases pooled memory only — `statistics` counters are untouched.
    public func drain() {
        storage.withLock { $0.free.removeAll(keepingCapacity: false) }
    }

    public struct Statistics: Sendable, Hashable {
        public let reused: Int
        public let allocated: Int
        public let returned: Int

        /// Share of takes that avoided an allocation, or `nil` before any.
        public var reuseRate: Double? {
            reused + allocated > 0 ? Double(reused) / Double(reused + allocated) : nil
        }
    }

    public var statistics: Statistics {
        storage.withLock {
            Statistics(reused: $0.served, allocated: $0.allocated, returned: $0.returned)
        }
    }
}

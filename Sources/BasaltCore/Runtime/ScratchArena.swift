import Synchronization
import struct Foundation.Data

/// A recycling bin for the intermediate tensors a forward pass allocates and
/// throws away.
///
/// **Why a decode loop needs one.** A block allocates a fresh buffer for every
/// projection, every normalisation and every rotation, and the attention
/// reduction allocates two more per key/value head. At thirty blocks that is
/// several hundred allocate-and-free pairs per token, all of them the same
/// handful of sizes, all of them dead before the next token starts.
/// ``CompiledGraph/execute(_:)`` already says what that is worth: "an allocation
/// per token is a measurable share of a 3.7 ms budget". Decode is bandwidth-bound
/// and nothing in this file changes that — but allocator traffic is not
/// bandwidth, it is pure overhead sitting on top of the roof.
///
/// **Why it cannot cause an aliasing bug.** ``MutableTensor`` is `Data`-backed
/// and `Data` is copy-on-write. If a buffer is handed back while a ``TensorView``
/// still points into it, the next writer copies rather than corrupting the view —
/// so the worst a misplaced ``give(_:)`` can do is cost exactly the allocation
/// the arena was avoiding. That is the property that makes explicit recycling
/// safe to write by hand in a hot path, and it is why this is a pool of buffers
/// rather than a bump allocator.
///
/// ### Concurrency
/// `Sendable`. The free lists live behind a `Mutex` rather than an actor: a
/// take is a dictionary lookup and an array removal, and an actor hop to do that
/// would cost more than the allocation being avoided. Two generations may share
/// one arena; they will contend on the lock and not on the buffers, since a
/// buffer is *removed* from the pool for as long as it is out.
public final class ScratchArena: Sendable {
    /// Buffers available for reuse, keyed by byte count. Keyed by bytes rather
    /// than by shape because a `[576, 4]` fp32 buffer and a `[64, 36]` one are
    /// interchangeable, and a decode loop produces many shapes of few sizes.
    private struct Storage {
        var free: [Int: [Data]] = [:]
        var served = 0
        var allocated = 0
        var returned = 0
    }

    private let storage = Mutex(Storage())

    /// The largest number of buffers to keep at any one size.
    ///
    /// A bound rather than an unbounded cache, because the arena's whole job is
    /// to hold the *peak* of one forward pass. A pool that grew past that would
    /// be holding memory that will never be asked for again, which on a machine
    /// whose working set is the reason this engine exists is the wrong trade.
    private let depth: Int

    /// Buffers at or above this many bytes are not pooled, and the reason is
    /// the opposite of the one that makes pooling work at all.
    ///
    /// A small allocation costs a trip through the allocator's free lists and
    /// then a `memset`; recycling removes the first and keeps the second, so it
    /// wins. A large one is served by the kernel with pages that are *already*
    /// zero, so its `memset` is free — and recycling replaces that free zero
    /// with a paid one while removing an allocation that never cost much.
    /// Measured on the logit row, which at 49152 entries is the only buffer in a
    /// decode step over this size: pooling it made a token 1.6% *slower*.
    ///
    /// 64 KiB sits below Darwin's threshold for serving an allocation directly
    /// from the virtual memory system, so everything above it is in the second
    /// regime.
    private static let poolingCeiling = 64 << 10

    /// - Parameter depth: buffers kept per size. The default covers a block's
    ///   peak — a dozen live intermediates — with room for the attention
    ///   reduction's scratch. Zero keeps nothing, which makes an arena that
    ///   allocates every borrow: the control an experiment needs, and the
    ///   behaviour to fall back to if pooling is ever suspected of a bug.
    public init(depth: Int = 24) {
        self.depth = Swift.max(depth, 0)
    }

    /// Borrows zeroed storage for `shape` elements of `dataType`.
    ///
    /// Zeroed unconditionally, matching ``MutableTensor/init(dataType:shape:)``,
    /// because several kernels write only part of their output — the attention
    /// reduction writes nothing at all when the cache is empty — and a caller
    /// cannot be asked to know which. The saving is the allocation, not the
    /// `memset`, and the allocation is the part that scales with the number of
    /// distinct buffers rather than with their size.
    ///
    /// - Returns: a tensor whose storage is uniquely referenced, so the first
    ///   write does not copy.
    /// - Complexity: O(*bytes*) for the zero fill, O(1) otherwise.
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
        buffer.resetBytes(in: buffer.startIndex..<buffer.endIndex)
        // Cannot throw: `bytes` was computed from this dataType and shape.
        guard let tensor = try? MutableTensor(dataType: dataType, shape: shape, bytes: buffer) else {
            return MutableTensor(dataType: dataType, shape: shape)
        }
        return tensor
    }

    /// Hands a buffer back.
    ///
    /// The caller is asserting the tensor is dead. It need not be right: a
    /// buffer still referenced elsewhere is copied away from on its next write,
    /// so a premature `give` costs an allocation and nothing else.
    ///
    /// - Complexity: O(1).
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

    /// Forgets every buffer, releasing the memory.
    public func drain() {
        storage.withLock { $0.free.removeAll(keepingCapacity: false) }
    }

    /// What the arena has done, for a caller measuring whether it is worth
    /// having.
    ///
    /// Reported rather than inferred because "pooling helped" is a claim about
    /// the *ratio* of reuses to allocations, and a pool that never hits is a
    /// pool whose buffers are the wrong sizes — which looks exactly like a pool
    /// that is working, from the outside.
    public struct Statistics: Sendable, Hashable {
        /// Takes served from the pool.
        public let reused: Int
        /// Takes that had to allocate.
        public let allocated: Int
        /// Buffers handed back.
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

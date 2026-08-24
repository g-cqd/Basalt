import BasaltCore
import Darwin
import Foundation
import Metal
import Synchronization

/// The device, its queue, its two memory ceilings, and the weight buffers both
/// Metal Performance Shaders backends share.
///
/// `package` rather than `internal` because ``BasaltMPSGraph`` is a separate
/// target for a reason that has nothing to do with buffers — it is the only one
/// that names a private key — and duplicating a zero-copy weight wrapper across
/// that boundary would be two implementations of the same VM arithmetic. This is
/// the second such wrapper in the package (``BasaltMetal`` has its own, behind
/// its own resource bundle) and deliberately not yet abstracted into a shared
/// target: two is a coincidence, three is a pattern.
///
/// ### Concurrency
/// `Sendable` because the macOS 27 SDK annotates `MTLDevice` and
/// `MTLCommandQueue` as such. `MTLBuffer` is not, which is exactly why the only
/// buffers that outlive a call live in ``WeightBuffers`` behind a lock.
package struct MPSContext: Sendable {
    package let device: any MTLDevice
    package let queue: any MTLCommandQueue

    /// Weight tensors already wrapped for the GPU.
    package let weights: WeightBuffers

    /// Bytes that may be resident at once. 13.00 GiB on the machine this engine
    /// was measured on.
    package let workingSetBytes: Int

    /// Largest single buffer. 8.888 GiB here, and genuinely distinct from the
    /// working set: a weight matrix between the two fits in memory and still
    /// cannot be one allocation.
    package let allocationBytes: Int

    /// A context, or the reason there is none.
    ///
    /// A bespoke enum rather than `Result<_, some Error>` because the failure is
    /// a sentence for a human — the call that returned nil, the device that
    /// refused — and wrapping a `String` in an `Error` conformance would add a
    /// type nobody catches.
    package enum Outcome: Sendable {
        case success(MPSContext)
        case failure(String)
    }

    /// Builds a context, or reports why this host has none.
    ///
    /// Never traps. A headless build machine and a VM without a GPU both come
    /// back as a sentence naming what was asked for.
    ///
    /// - Complexity: O(1).
    package static func make() -> Outcome {
        guard let device = MTLCreateSystemDefaultDevice() else {
            return .failure(
                "MTLCreateSystemDefaultDevice returned nil: this host has no Metal device")
        }
        guard let queue = device.makeCommandQueue() else {
            return .failure("\(device.name) refused makeCommandQueue()")
        }
        let workingSet = Int(device.recommendedMaxWorkingSetSize)
        return .success(
            MPSContext(
                device: device, queue: queue,
                // Half the working set, because wired pages cannot be evicted
                // and the other half has to hold everything that is not weights.
                weights: WeightBuffers(budgetBytes: workingSet / 2),
                workingSetBytes: workingSet,
                allocationBytes: device.maxBufferLength))
    }

    /// The virtual-memory page size, which `bytesNoCopy` rounds to.
    package static let pageSize = Int(getpagesize())

    /// Runs `body` with `data` visible to the GPU without copying it.
    ///
    /// `makeBuffer(bytesNoCopy:)` demands a page-aligned pointer and a length
    /// that reaches a page boundary, and a tensor inside a mapped GGUF starts
    /// wherever the header left it. So the base is rounded *down* to its page and
    /// the remainder is handed back as a byte offset, which `MPSMatrix` and
    /// `MPSGraphTensorData` both take directly.
    ///
    /// Anything below one page is copied instead: the VM work is not worth it,
    /// and a small `Data` may live inline in the struct on the stack, where
    /// rounding down to a page boundary would hand the GPU somebody else's frame.
    ///
    /// - Parameters:
    ///   - offsetAlignment: bytes the resulting offset must be a multiple of,
    ///     which for both callers is the element width. **This is a correctness
    ///     parameter, not a hint.** `MPSMatrix`'s buffer offset is in bytes but
    ///     must land on an element boundary, and an odd offset into fp16 data does
    ///     not fail — it reads every value straddling two neighbours and returns a
    ///     plausible matrix of nonsense. When the rounding cannot produce an
    ///     aligned offset the data is copied instead, which is slower and right.
    ///   - body: receives the buffer and the offset at which `data` begins inside
    ///     it.
    /// - Returns: `nil` when no buffer could be made.
    /// - Complexity: O(1) on the wrapping path, O(*n*) on the copying one.
    package func withWeightBuffer<R>(
        _ data: Data, offsetAlignment: Int = 1, _ body: (any MTLBuffer, Int) throws -> R
    ) rethrows -> R? {
        let region: (base: UInt, offset: Int, length: Int)? = unsafe data.withUnsafeBytes {
            raw in
            guard let base = raw.baseAddress, raw.count >= Self.pageSize else { return nil }
            let address = UInt(bitPattern: base)
            let pageStart = address & ~UInt(Self.pageSize - 1)
            let offset = Int(address - pageStart)
            guard offsetAlignment <= 1 || offset % offsetAlignment == 0 else { return nil }
            let length = (offset + raw.count + Self.pageSize - 1) & ~(Self.pageSize - 1)
            return (pageStart, offset, length)
        }
        guard let region else {
            guard let buffer = copiedBuffer(data) else { return nil }
            return try body(buffer, 0)
        }
        let wrapped = weights.buffer(base: region.base, length: region.length, backing: data) {
            guard let start = unsafe UnsafeMutableRawPointer(bitPattern: region.base),
                let buffer = unsafe device.makeBuffer(
                    bytesNoCopy: start, length: region.length,
                    options: .storageModeShared, deallocator: nil)
            else { return nil }
            return WeightBuffers.Wrapped(buffer: buffer)
        }
        guard let wrapped else { return nil }
        return try body(wrapped.buffer, region.offset)
    }

    /// A fresh device buffer holding a copy of `data`, for activations.
    ///
    /// - Complexity: O(*n*) in bytes.
    package func copiedBuffer(_ data: Data) -> (any MTLBuffer)? {
        unsafe data.withUnsafeBytes { raw in
            guard let base = raw.baseAddress, raw.count > 0 else { return nil }
            return unsafe device.makeBuffer(
                bytes: base, length: raw.count, options: .storageModeShared)
        }
    }

    /// A zeroed device buffer of `byteCount` bytes.
    package func emptyBuffer(byteCount: Int) -> (any MTLBuffer)? {
        device.makeBuffer(length: byteCount, options: .storageModeShared)
    }
}

/// Wrapped weight buffers, kept alive between calls.
///
/// `makeBuffer(bytesNoCopy:)` copies nothing but it is not free: it makes the
/// pages resident and *wired*, at roughly 21 µs per MiB. On a 256 MiB projection
/// that is half the total time of a call, paid again on every token for weights
/// that have not moved — so paying it once per model is the difference between
/// zero-copy being a saving and being a slogan.
///
/// The key is a page address rather than a tensor name because this layer never
/// sees a tensor, and two tensors sharing a page range legitimately share a
/// buffer: the byte offset that distinguishes them travels separately.
///
/// ### Concurrency
/// `Sendable` by holding the store behind a `Mutex`, which is what makes storing
/// an `MTLBuffer` across calls legitimate — it is one of the few Metal types the
/// macOS 27 SDK does not annotate `Sendable`.
package final class WeightBuffers: Sendable {
    /// A buffer that may leave the lock's isolation region.
    ///
    /// Unchecked, on a narrow argument: these buffers wrap *weights*, which are
    /// only ever read, and Metal permits encoding a buffer from any thread so
    /// long as nobody mutates its contents concurrently. Nothing here writes
    /// through one.
    package struct Wrapped: @unchecked Sendable {
        package let buffer: any MTLBuffer
        package init(buffer: any MTLBuffer) { self.buffer = buffer }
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
    private let budgetBytes: Int

    package init(budgetBytes: Int) { self.budgetBytes = Swift.max(budgetBytes, 0) }

    /// The buffer wrapping `[base, base + length)`, making one if needed.
    ///
    /// - Parameter make: called under the lock, so two threads racing on the same
    ///   projection wire it once rather than twice.
    /// - Complexity: O(1) amortised on a hit; eviction is O(*k*) in the entries
    ///   it drops, and drops none in steady state.
    package func buffer(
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

    /// Drops every entry, unwiring the pages.
    package func removeAll() {
        store.withLock { store in
            store.entries.removeAll()
            store.order.removeAll()
            store.residentBytes = 0
        }
    }

    /// Bytes currently wired, for tests and diagnostics.
    package var residentBytes: Int { store.withLock { $0.residentBytes } }
}

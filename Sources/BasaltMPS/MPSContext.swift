import BasaltCore
import Darwin
public import Foundation
public import Metal
import Synchronization

/// `Sendable`: the macOS 27 SDK annotates `MTLDevice`/`MTLCommandQueue` as such, but not `MTLBuffer` — which is why buffers that outlive a call live in ``WeightBuffers`` behind a lock.
package struct MPSContext: Sendable {
    package let device: any MTLDevice
    package let queue: any MTLCommandQueue

    package let weights: WeightBuffers

    package let workingSetBytes: Int

    /// Distinct from `workingSetBytes`: a weight matrix sized between the two ceilings fits in memory but still cannot be one allocation.
    package let allocationBytes: Int

    package enum Outcome: Sendable {
        case success(MPSContext)
        case failure(String)
    }

    /// Never traps — a headless machine or a VM without a GPU comes back as a named failure, not a crash.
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
                // Half the working set: wired pages cannot be evicted, and the other half must hold everything that is not weights.
                weights: WeightBuffers(budgetBytes: workingSet / 2),
                workingSetBytes: workingSet,
                allocationBytes: device.maxBufferLength))
    }

    package static let pageSize = Int(getpagesize())

    /// `makeBuffer(bytesNoCopy:)` needs a page-aligned pointer and length, so the base is rounded *down* to its page and the remainder handed back as a byte offset for `MPSMatrix`/`MPSGraphTensorData`.
    /// `offsetAlignment` is a correctness parameter, not a hint: an odd offset into fp16 data doesn't fail — it silently reads every value straddling two neighbours and returns a plausible matrix of nonsense.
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

    package func copiedBuffer(_ data: Data) -> (any MTLBuffer)? {
        unsafe data.withUnsafeBytes { raw in
            guard let base = raw.baseAddress, raw.count > 0 else { return nil }
            return unsafe device.makeBuffer(
                bytes: base, length: raw.count, options: .storageModeShared)
        }
    }

    package func emptyBuffer(byteCount: Int) -> (any MTLBuffer)? {
        device.makeBuffer(length: byteCount, options: .storageModeShared)
    }
}

/// Keyed by page address, not tensor name: this layer never sees a tensor, and two tensors sharing a page range legitimately share one buffer (the distinguishing byte offset travels separately).
/// `Sendable` by holding the store behind a `Mutex` — `MTLBuffer` is one of the few Metal types the macOS 27 SDK does not itself annotate `Sendable`.
package final class WeightBuffers: Sendable {
    /// `@unchecked` on a narrow argument: these buffers wrap weights, which are only ever read, and Metal permits encoding a buffer from any thread as long as nothing mutates its contents concurrently — nothing here does.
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

    /// `make` is called under the lock, so two threads racing on the same projection wire it once rather than twice.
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

    package func removeAll() {
        store.withLock { store in
            store.entries.removeAll()
            store.order.removeAll()
            store.residentBytes = 0
        }
    }

    package var residentBytes: Int { store.withLock { $0.residentBytes } }
}

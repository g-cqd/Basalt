import BasaltCore
import CBasaltAMX
import Foundation
import Synchronization

// Layout is `ceil(n/32)` panels, each `roundUp(k, 8)` rows of 32 fp16 lanes — the exact shape the microkernel's `ldx` sequence walks.
//
// @unchecked Sendable and @safe: the buffer is written once, in `init`, before any reference escapes, then read-only; the pointer comes from one allocation, is freed only by `deinit`, and its length is fixed at construction to what the kernel reads.
@safe final class PackedPanels: @unchecked Sendable {
    // 128-byte aligned: the alignment the kernel's self-checks were verified against (the ISA states no hard requirement on load words, but this is the only configuration measured).
    let base: UnsafeMutableRawPointer
    let byteCount: Int

    // Returns nil when the allocator refuses, which for a matrix this size is a real possibility and not a programmer error.
    init?(weights: TensorView, columns: Int, inner: Int) {
        let scheme = weights.quantisation
        let needed =
            scheme == .none(.int8)
            ? Int(amx_packed_int8_b_bytes(Int32(columns), Int32(inner)))
            : Int(amx_packed_operand_bytes(Int32(columns), Int32(inner)))
        // `aligned_alloc` rejects a size that isn't a multiple of the alignment and returns NULL rather than trapping on failure, unlike `UnsafeMutableRawPointer.allocate`.
        byteCount = (needed + 127) & ~127
        guard needed > 0, let allocation = unsafe aligned_alloc(128, byteCount) else {
            return nil
        }
        unsafe base = allocation
        // Packing is NEON, not AMX — it issues no coprocessor word — so it needs no `AMXThreadToken` and deliberately runs on the caller's thread instead of blocking the one AMX worker.
        unsafe weights.withUnsafeBytes { raw in
            guard let source = raw.baseAddress else { return }
            switch scheme {
                case .none(.int8):
                    unsafe amx_pack_int8_bt(
                        source.assumingMemoryBound(to: Int8.self), allocation,
                        Int32(columns), Int32(inner), Int32(inner))
                case .none(.bfloat16):
                    unsafe amx_pack_bf16_bt(
                        source.assumingMemoryBound(to: UInt16.self), allocation,
                        Int32(columns), Int32(inner), Int32(inner))
                default:
                    unsafe amx_pack_bt(
                        source.assumingMemoryBound(to: Float16.self), allocation,
                        Int32(columns), Int32(inner), Int32(inner))
            }
        }
    }

    // @dl:accept -- distinct 128-byte aligned panel packers for INT8, BF16, and Q4 weights
    init?(int8Weights: [Int8], columns: Int, inner: Int) {
        let needed = Int(amx_packed_int8_b_bytes(Int32(columns), Int32(inner)))
        byteCount = (needed + 127) & ~127
        guard needed > 0, let allocation = unsafe aligned_alloc(128, byteCount) else {
            return nil
        }
        unsafe base = allocation
        int8Weights.withUnsafeBufferPointer { buf in
            guard let source = buf.baseAddress else { return }
            unsafe amx_pack_int8_bt(source, allocation, Int32(columns), Int32(inner), Int32(inner))
        }
    }

    // @dl:accept -- distinct 128-byte aligned packing initialisers for FP16, INT8, BF16, and Q4 weights calling separate C AMX packers
    init?(bf16Weights: [UInt16], columns: Int, inner: Int) {
        let needed = Int(amx_packed_operand_bytes(Int32(columns), Int32(inner)))
        byteCount = (needed + 127) & ~127
        guard needed > 0, let allocation = unsafe aligned_alloc(128, byteCount) else {
            return nil
        }
        unsafe base = allocation
        bf16Weights.withUnsafeBufferPointer { buf in
            guard let source = buf.baseAddress else { return }
            unsafe amx_pack_bf16_bt(source, allocation, Int32(columns), Int32(inner), Int32(inner))
        }
    }

    init?(q4PackedWeights: Data, columns: Int, inner: Int) {
        let needed = Int(amx_packed_q4_int8_b_bytes(Int32(columns), Int32(inner)))
        byteCount = (needed + 127) & ~127
        guard needed > 0, let allocation = unsafe aligned_alloc(128, byteCount) else {
            return nil
        }
        unsafe base = allocation
        let ldwBytes = inner / 2
        unsafe q4PackedWeights.withUnsafeBytes { raw in
            guard let source = unsafe raw.baseAddress?.assumingMemoryBound(to: UInt8.self) else {
                return
            }
            unsafe amx_pack_q4_int8_bt(
                source, allocation, Int32(columns), Int32(inner), Int32(ldwBytes))
        }
    }

    deinit { unsafe free(base) }
}

// Sendable by holding the store behind a `Mutex`; `make` runs under the lock on purpose so two threads racing on the same projection gather it once, not twice.
final class PackedWeightCache: Sendable {
    private struct Key: Hashable {
        let base: UInt
        let length: Int
        let columns: Int
        let inner: Int
        let scheme: QuantisationScheme
    }

    private struct Store {
        var entries: [Key: PackedPanels] = [:]
        var order: [Key] = []
        var residentBytes = 0
    }

    private let store = Mutex(Store())
    private let budgetBytes: Int

    init(budgetBytes: Int) {
        self.budgetBytes = Swift.max(budgetBytes, 0)
    }

    // Throws `allocationTooLarge` when the allocator refuses the panels — the caller's cue to split the matrix by rows rather than to free something.
    func panels(
        for weights: TensorView, columns: Int, inner: Int
    ) throws(EngineError) -> PackedPanels {
        let address = unsafe weights.withUnsafeBytes { UInt(bitPattern: $0.baseAddress) }
        let key = Key(
            base: address, length: weights.bytes.count, columns: columns, inner: inner,
            scheme: weights.quantisation)
        let found = store.withLock { store -> PackedPanels? in
            if let existing = store.entries[key] { return existing }
            guard let made = PackedPanels(weights: weights, columns: columns, inner: inner)
            else { return nil }
            store.entries[key] = made
            store.order.append(key)
            store.residentBytes += made.byteCount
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

    func removeAll() {
        store.withLock { store in
            store.entries.removeAll()
            store.order.removeAll()
            store.residentBytes = 0
        }
    }

    var residentBytes: Int { store.withLock { $0.residentBytes } }
}

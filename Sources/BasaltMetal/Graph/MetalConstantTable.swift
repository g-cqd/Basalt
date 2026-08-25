import BasaltCore
import Metal

/// Every step's constant, laid end to end in one device buffer.
///
/// **Why a buffer and not `setBytes`.** `setBytes` is the obvious way to hand a
/// kernel forty bytes and it is not free: the driver takes a scratch allocation
/// out of a ring and copies into it, once per call, and a decode step makes about
/// four hundred and fifty of those calls per token. A constant that never changes
/// can instead be written once when the region is compiled, and the encoder then
/// says only *where* it is — `setBufferOffset`, which writes one word into the
/// argument table.
///
/// **How much that is worth depends on what else the machine is doing.**
/// Alternating this build against the same one without it, five times: while the
/// machine was contended and a token's host time was 1.3 ms, decode's wall clock
/// came out 0.13 to 0.16 ms lower; while host time was already 0.08 to 0.23 ms,
/// nothing either way, and nothing was available — there was no work left to
/// remove. Device time is unmoved in all of them, as it must be when the same
/// bytes reach the same kernels. Do not quote one figure for this; decode's host
/// term on this machine swings by more than a millisecond with load, which is an
/// order of magnitude more than this moves it.
///
/// **It was also the prerequisite for an indirect command buffer**, which has
/// `setKernelBuffer:offset:atIndex:` and no `setBytes` at all. That path was
/// then built on top of this and reverted: it does remove the host encode, and
/// it costs far more than that on the device. See the commit that removed it.
///
/// **The stride is 256 bytes and the reason is alignment rather than size.** A
/// buffer offset handed to `setBuffer` has an alignment requirement that varies
/// by device, and 256 satisfies every one of them; the largest payload here is
/// forty bytes, so the table is mostly holes. A whole decode region's holes come
/// to about 116 KB against the megabytes of weights beside them, and identical
/// payloads share a slot — thirty blocks normalise with the same four numbers —
/// so the count is well under the step count in practice.
struct MetalConstantTable {
    /// Bytes one payload's slot occupies, which is the alignment every device
    /// admits rather than any payload's size.
    static let stride = 256

    /// Byte offset of each step's payload, in step order.
    private(set) var offsets: [Int] = []

    /// The table's bytes, ready to be copied into a device buffer.
    private(set) var bytes: [UInt8] = []

    /// Offsets already filled, by their kind and content, so two steps that say
    /// the same thing say it in one place.
    ///
    /// **Keyed by the kind as well as the bytes**, which is not caution about a
    /// hypothetical: the slots are padded to a fixed stride, so two payloads of
    /// different types are two byte arrays of the same length, and nothing but
    /// the discriminator stops a `GEMVParams` that happens to agree with an
    /// `AttentionParams` in its first thirty-two bytes from being handed the
    /// other's slot — and one of those two is rewritten every token.
    private var interned: [Key: Int] = [:]

    private struct Key: Hashable {
        let kind: Int
        let bytes: [UInt8]
    }

    /// Appends `payload`, returning where it landed.
    ///
    /// - Complexity: O(*payload*), which is at most forty bytes.
    @discardableResult
    mutating func append(_ payload: MetalGraphStep.Payload) -> Int {
        let key = Key(kind: Self.kind(of: payload), bytes: Self.encode(payload))
        if let existing = interned[key] {
            offsets.append(existing)
            return existing
        }
        let offset = bytes.count
        bytes.append(contentsOf: key.bytes)
        interned[key] = offset
        offsets.append(offset)
        return offset
    }

    /// Appends `payload` into a slot of its own, returning where it landed.
    ///
    /// **The interning ``append(_:)`` does is exactly wrong for a payload that
    /// will be rewritten.** Two chained decode steps say the same thing about
    /// their ring position until each is patched with its own, so sharing a slot
    /// would give N steps one position between them — a cache in which every
    /// step lands on top of the last, which produces fluent output. This also
    /// does not *register* the slot, so nothing interned later can be handed it.
    ///
    /// - Complexity: O(``stride``).
    @discardableResult
    mutating func appendUnique(_ payload: MetalGraphStep.Payload) -> Int {
        let offset = bytes.count
        bytes.append(contentsOf: Self.encode(payload))
        offsets.append(offset)
        return offset
    }

    /// - Complexity: O(1).
    private static func kind(of payload: MetalGraphStep.Payload) -> Int {
        switch payload {
        case .gemv: 0
        case .gemm: 1
        case .norm: 2
        case .rope: 3
        case .elementwise: 4
        case .append: 5
        case .attention: 6
        case .argmax: 7
        case .gather: 8
        }
    }

    /// The slots a payload occupies, zero-padded.
    ///
    /// The `gemm` form is the only one that is two constants rather than one, and
    /// they go at consecutive indices in the argument table; here they go in
    /// consecutive *slots*, so the second is ``stride`` bytes past the first and
    /// the encoder names it without a second offset being carried.
    ///
    /// - Complexity: O(1).
    static func encode(_ payload: MetalGraphStep.Payload) -> [UInt8] {
        switch payload {
        case .gemv(let parameters): slot(parameters)
        case .gemm(let parameters, let weightOffset): slot(parameters) + slot(weightOffset)
        case .norm(let parameters): slot(parameters)
        case .rope(let parameters): slot(parameters)
        case .elementwise(let parameters): slot(parameters)
        case .append(let parameters): slot(parameters)
        case .attention(let parameters): slot(parameters)
        case .argmax(let parameters): slot(parameters)
        case .gather(let parameters): slot(parameters)
        }
    }

    /// One value, zero-padded to a whole slot.
    ///
    /// - Complexity: O(``stride``).
    private static func slot<T>(_ value: T) -> [UInt8] {
        var bytes = withUnsafeBytes(of: value) { unsafe [UInt8]($0) }
        bytes.append(contentsOf: repeatElement(0, count: stride - bytes.count))
        return bytes
    }
}

extension MetalCompiledGraph {
    /// A payload that carries something only the token knows, and where it lives.
    ///
    /// Two forms, and both are about the ring: an append needs the slot its
    /// token lands in, and a reduction needs how much of the ring it may see.
    /// Everything else in the table was written when the region was compiled and
    /// is never touched again.
    struct DynamicPayload: Sendable {
        let offset: Int
        let payload: MetalGraphStep.Payload
        let layer: Int
    }

    /// Writes this token's ring state into the constant table.
    ///
    /// Called once per submission, before anything is encoded, because the whole
    /// region reads the table and thirty blocks are encoded before any of them
    /// runs. Safe against the GPU because a submission is not made until this
    /// returns and ``execute(inputs:outputs:cache:)`` does not return until the
    /// GPU is done with the one before.
    ///
    /// - Complexity: O(*dynamic payloads*), which is two per attention block.
    func patch(plans: [MetalKeyValueCache.AppendPlan?], capacity: UInt32) {
        patch(program.dynamicPayloads, into: program.constants.buffer, plans: plans,
            capacity: capacity)
    }

    /// The same, over a stated set of slots in a stated table.
    ///
    /// A chained submission has N sets of ring state in one table rather than
    /// one set in the region's, and patches all of them before it commits.
    ///
    /// - Complexity: O(`payloads`).
    func patch(
        _ payloads: [DynamicPayload], into buffer: any MTLBuffer,
        plans: [MetalKeyValueCache.AppendPlan?], capacity: UInt32
    ) {
        guard !payloads.isEmpty else { return }
        let table = unsafe buffer.contents()
        for dynamic in payloads {
            let plan = dynamic.layer < plans.count ? plans[dynamic.layer] : nil
            switch dynamic.payload {
            case .append(var parameters):
                parameters.capacity = capacity
                parameters.slot = UInt32(plan?.slot ?? 0)
                unsafe write(parameters, to: table, at: dynamic.offset)
            case .attention(var parameters):
                parameters.capacity = capacity
                parameters.length = UInt32(plan?.length ?? 0)
                parameters.start = UInt32(plan?.start ?? 0)
                unsafe write(parameters, to: table, at: dynamic.offset)
            default: continue
            }
        }
    }

    /// Writes one value into a constant table at `offset`.
    ///
    /// - Complexity: O(*bytes*).
    func write<T>(_ value: T, to base: UnsafeMutableRawPointer, at offset: Int) {
        withUnsafeBytes(of: value) { source in
            guard let from = source.baseAddress else { return }
            unsafe base.advanced(by: offset).copyMemory(from: from, byteCount: source.count)
        }
    }
}

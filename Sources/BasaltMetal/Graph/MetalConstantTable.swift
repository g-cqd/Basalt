import BasaltCore
import Metal

struct MetalConstantTable {
    /// The 256-byte stride is a device buffer-offset alignment requirement, not a payload size — the largest payload here is forty bytes.
    static let stride = 256

    private(set) var offsets: [Int] = []

    private(set) var bytes: [UInt8] = []

    /// Keyed by kind as well as bytes: two different payload types can pad to the same byte array, and without the kind a collision could hand one step's slot to another's — one of which is rewritten every token.
    private var interned: [Key: Int] = [:]

    private struct Key: Hashable {
        let kind: String
        let bytes: [UInt8]
    }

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

    /// Never interned: a payload here will be rewritten per token, and sharing a slot via ``append(_:)`` would let N chained steps collide on one ring position, silently corrupting the cache.
    @discardableResult
    mutating func appendUnique(_ payload: MetalGraphStep.Payload) -> Int {
        let offset = bytes.count
        bytes.append(contentsOf: Self.encode(payload))
        offsets.append(offset)
        return offset
    }

    /// The payload's case, by name: a table of one number a case was a switch to extend with every new kind of step, and
    /// two payloads of different kinds must never share a slot whatever their bytes.
    private static func kind(of payload: MetalGraphStep.Payload) -> String {
        Mirror(reflecting: payload).children.first?.label ?? ""
    }

    /// `gemm` is the only payload with two constants; they land in consecutive *slots* (not just consecutive bytes) so the encoder can find the second by adding ``stride`` to the first without carrying a separate offset.
    static func encode(_ payload: MetalGraphStep.Payload) -> [UInt8] {
        switch payload {
            case .gemv(let parameters): slot(parameters)
            case .skinnyGEMV(let parameters): slot(parameters)
            // @dl:accept -- one arm per kind of payload, each binding a differently typed struct; no generic spelling exists
            case .gemm(let parameters, let weightOffset): slot(parameters) + slot(weightOffset)
            case .norm(let parameters): slot(parameters)
            case .rope(let parameters): slot(parameters)
            case .elementwise(let parameters): slot(parameters)
            case .append(let parameters): slot(parameters)
            case .attention(let parameters): slot(parameters)
            case .fusedDecodeAttention(let parameters): slot(parameters)
            case .argmax(let parameters): slot(parameters)
            case .gather(let parameters): slot(parameters)
            case .convolution(let parameters): slot(parameters)
            case .l2Norm(let parameters): slot(parameters)
            case .delta(let parameters): slot(parameters)
            case .split(let parameters): slot(parameters)
            case .partialRope(let parameters): slot(parameters)
            case .moeRouter(let parameters): slot(parameters)
            case .moeGatherMM(let parameters): slot(parameters)
            case .moeCombine(let parameters): slot(parameters)
            case .dequantise(let parameters): slot(parameters)
            case .none: []
        }
    }

    private static func slot<T>(_ value: T) -> [UInt8] {
        var bytes = withUnsafeBytes(of: value) { unsafe [UInt8]($0) }
        bytes.append(contentsOf: repeatElement(0, count: stride - bytes.count))
        return bytes
    }
}

extension MetalCompiledGraph {
    struct DynamicPayload: Sendable {
        let offset: Int
        let payload: MetalGraphStep.Payload
        let layer: Int
        let sequenceIndex: Int

        init(offset: Int, payload: MetalGraphStep.Payload, layer: Int, sequenceIndex: Int = 0) {
            self.offset = offset
            self.payload = payload
            self.layer = layer
            self.sequenceIndex = sequenceIndex
        }
    }

    /// Safe to write directly into the buffer's CPU-visible memory only because a submission never starts until this returns, and the previous submission's GPU work is already done by the time `execute` returns.
    func patch(
        plans: [MetalKeyValueCache.AppendPlan?], capacity: UInt32, layerCount: UInt32 = 0,
        headStride: UInt32 = 0
    ) {
        patch(
            program.dynamicPayloads, into: program.constants.buffer, plans: plans,
            capacity: capacity, layerCount: layerCount, headStride: headStride)
    }

    func patch(
        _ payloads: [DynamicPayload], into buffer: any MTLBuffer,
        plans: [MetalKeyValueCache.AppendPlan?], capacity: UInt32, layerCount: UInt32 = 0,
        headStride: UInt32 = 0
    ) {
        guard !payloads.isEmpty else { return }
        let table = unsafe buffer.contents()
        for dynamic in payloads {
            let plan = dynamic.layer < plans.count ? plans[dynamic.layer] : nil
            let layerCap = UInt32(plan?.layerCapacity ?? Int(capacity))
            let layerSlotOffset = UInt32(plan?.layerSlotOffset ?? (dynamic.layer * Int(capacity)))
            switch dynamic.payload {
                case .append(var parameters):
                    parameters.capacity = layerCap
                    parameters.slot = UInt32(plan?.slot ?? 0)
                    parameters.layerCount = layerCount
                    parameters.cacheHeadStride = headStride
                    parameters.layerSlotOffset = layerSlotOffset
                    unsafe write(parameters, to: table, at: dynamic.offset)
                case .attention(var parameters):
                    parameters.capacity = layerCap
                    parameters.length = UInt32(plan?.length ?? 0)
                    parameters.start = UInt32(plan?.start ?? 0)
                    parameters.layerCount = layerCount
                    parameters.cacheHeadStride = headStride
                    parameters.layerSlotOffset = layerSlotOffset
                    unsafe write(parameters, to: table, at: dynamic.offset)
                case .fusedDecodeAttention(var parameters):
                    parameters.capacity = layerCap
                    parameters.length = UInt32(plan?.length ?? 0)
                    parameters.start = UInt32(plan?.start ?? 0)
                    parameters.appendSlot = UInt32(plan?.slot ?? 0)
                    parameters.cacheHeadStride = headStride
                    parameters.layerSlotOffset = layerSlotOffset
                    unsafe write(parameters, to: table, at: dynamic.offset)
                default: continue
            }
        }
    }

    func write<T>(_ value: T, to base: UnsafeMutableRawPointer, at offset: Int) {
        withUnsafeBytes(of: value) { source in
            guard let from = source.baseAddress else { return }
            unsafe base.advanced(by: offset).copyMemory(from: from, byteCount: source.count)
        }
    }
}

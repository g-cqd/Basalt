public import Foundation

/// Transport protocol for multi-Mac distributed inference (macOS 26.2+ Thunderbolt RDMA `jaccl` / TP2-TP8)
/// and `OECP-1` (Open Engine Context Protocol v1) live KV + Gated DeltaNet state handoff.
public protocol DistributedTPTransport: Sendable {
    var rank: Int { get }
    var worldSize: Int { get }

    /// Sums `partial` elementwise across all `worldSize` ranks and returns the exact reduced vector.
    func allReduceSum(_ partial: [Float]) async throws(EngineError) -> [Float]
}

/// Deterministic tensor-parallel sharding descriptor backed by the formally proved `AlBasaltBridge.tpShardRange`.
public struct TPShardPlan: Sendable, Equatable {
    public let totalRows: Int
    public let rank: Int
    public let worldSize: Int
    public let alignment: Int
    public let rowRange: Range<Int>

    public init(totalRows: Int, rank: Int, worldSize: Int, alignment: Int = 32) throws(EngineError) {
        guard totalRows > 0, worldSize > 0, rank >= 0, rank < worldSize, alignment > 0 else {
            throw EngineError.invalidShape(dimensions: [totalRows, rank, worldSize, alignment])
        }
        self.totalRows = totalRows
        self.rank = rank
        self.worldSize = worldSize
        self.alignment = alignment
        self.rowRange = AlBasaltBridge.tpShardRange(
            totalRows: totalRows, rank: rank, worldSize: worldSize, alignment: alignment)
    }
}

/// `OECP-1` (Open Engine Context Protocol v1) wire framing for zero-copy live handoff of Attention KV
/// and Hybrid Gated DeltaNet recurrent states between Macs or engine instances, authenticated by a
/// trailing 32-byte SHA-256 integrity MAC.
public struct OECP1ContextEnvelope: Sendable, Equatable {
    public static let magic: [UInt8] = [0x4F, 0x45, 0x43, 0x50]  // "OECP"
    public static let version: UInt32 = 1
    public static let maxPayloadBytes = 512 << 20

    public let modelFingerprint: String
    public let tokenCount: Int
    public let storageName: String
    public let keyPlaneBytes: Data
    public let valuePlaneBytes: Data
    public let recurrentStateBytes: Data

    public init(
        modelFingerprint: String,
        tokenCount: Int,
        storageName: String,
        keyPlaneBytes: Data,
        valuePlaneBytes: Data,
        recurrentStateBytes: Data = Data()
    ) {
        self.modelFingerprint = modelFingerprint
        self.tokenCount = tokenCount
        self.storageName = storageName
        self.keyPlaneBytes = keyPlaneBytes
        self.valuePlaneBytes = valuePlaneBytes
        self.recurrentStateBytes = recurrentStateBytes
    }

    /// Serializes the envelope into `[magic(4) | version(4) | fields... | sha256(32)]`.
    public func encode() -> Data {
        var out = Data()
        out.append(contentsOf: Self.magic)
        RHTStateCodec.appendUInt32(&out, Self.version)
        appendString(&out, modelFingerprint)
        RHTStateCodec.appendUInt32(&out, UInt32(clamping: tokenCount))
        appendString(&out, storageName)
        appendBlob(&out, keyPlaneBytes)
        appendBlob(&out, valuePlaneBytes)
        appendBlob(&out, recurrentStateBytes)
        let mac = SSDPrefixSHA256.digest(out)
        out.append(contentsOf: mac)
        return out
    }

    /// Validates magic, version, bounds, and constant-time SHA-256 MAC before decoding.
    public static func decode(_ data: Data) throws(EngineError) -> OECP1ContextEnvelope {
        guard data.count >= 4 + 4 + 32, data.count <= maxPayloadBytes else {
            throw EngineError.malformedField("OECP-1 envelope size out of bounds: \(data.count)")
        }
        let bodyEnd = data.count - 32
        let body = data.prefix(bodyEnd)
        let expectedMAC = Array(data.suffix(32))
        let computedMAC = SSDPrefixSHA256.digest(Data(body))
        guard SSDPrefixSHA256.constantTimeEqual(computedMAC, expectedMAC) else {
            throw EngineError.malformedField("OECP-1 SHA-256 integrity verification failed")
        }
        var offset = 0
        guard body.count >= 8, Array(body[0 ..< 4]) == Self.magic else {
            throw EngineError.malformedField("OECP-1 invalid magic")
        }
        offset = 4
        let version = try readUInt32(body, offset: &offset)
        guard version == Self.version else {
            throw EngineError.malformedField("OECP-1 unsupported version \(version)")
        }
        let fp = try readString(body, offset: &offset)
        let tokens = Int(try readUInt32(body, offset: &offset))
        let storage = try readString(body, offset: &offset)
        let kBytes = try readBlob(body, offset: &offset)
        let vBytes = try readBlob(body, offset: &offset)
        let rBytes = try readBlob(body, offset: &offset)
        guard offset == body.count else {
            throw EngineError.malformedField("OECP-1 trailing garbage bytes")
        }
        return OECP1ContextEnvelope(
            modelFingerprint: fp,
            tokenCount: tokens,
            storageName: storage,
            keyPlaneBytes: kBytes,
            valuePlaneBytes: vBytes,
            recurrentStateBytes: rBytes)
    }

    private func appendString(_ dst: inout Data, _ text: String) {
        let utf8 = Data(text.utf8)
        RHTStateCodec.appendUInt32(&dst, UInt32(utf8.count))
        dst.append(utf8)
    }

    private func appendBlob(_ dst: inout Data, _ blob: Data) {
        RHTStateCodec.appendUInt32(&dst, UInt32(blob.count))
        dst.append(blob)
    }

    private static func readUInt32(_ data: Data, offset: inout Int) throws(EngineError) -> UInt32 {
        guard offset + 4 <= data.count else {
            throw EngineError.malformedField("OECP-1 truncated uint32")
        }
        let base = data.startIndex + offset
        let v =
            UInt32(data[base])
            | (UInt32(data[base + 1]) << 8)
            | (UInt32(data[base + 2]) << 16)
            | (UInt32(data[base + 3]) << 24)
        offset += 4
        return v
    }

    private static func readBlob(_ data: Data, offset: inout Int) throws(EngineError) -> Data {
        let len = Int(try readUInt32(data, offset: &offset))
        guard len >= 0, offset + len <= data.count else {
            throw EngineError.malformedField("OECP-1 truncated blob")
        }
        let base = data.startIndex + offset
        let slice = Data(data[base ..< (base + len)])
        offset += len
        return slice
    }

    private static func readString(_ data: Data, offset: inout Int) throws(EngineError) -> String {
        let bytes = try readBlob(data, offset: &offset)
        guard let str = String(data: bytes, encoding: .utf8) else {
            throw EngineError.malformedField("OECP-1 invalid UTF-8 string")
        }
        return str
    }
}

/// Deterministic in-process all-reduce loopback transport for testing TP2/TP4 numerical parity
/// without requiring physical Thunderbolt RDMA hardware.
public actor LoopbackTPGroup {
    private let worldSize: Int
    private var partials: [[Float]] = []

    public init(worldSize: Int) {
        self.worldSize = Swift.max(1, worldSize)
    }

    public func reduce(rankPartials: [[Float]]) throws(EngineError) -> [Float] {
        guard rankPartials.count == worldSize, let first = rankPartials.first else {
            throw EngineError.invalidShape(dimensions: [rankPartials.count, worldSize])
        }
        var sum = [Float](repeating: 0, count: first.count)
        for p in rankPartials {
            guard p.count == first.count else {
                throw EngineError.shapeMismatch(expected: [first.count], actual: [p.count])
            }
            for i in 0 ..< first.count { sum[i] += p[i] }
        }
        partials = rankPartials
        return sum
    }
}

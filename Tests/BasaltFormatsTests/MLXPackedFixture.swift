import Foundation

/// Writes a tiny MLX model directory (config.json plus safetensors shards) for loader boundary tests. Everything is built
/// from explicit bytes, so a test states exactly which plane sits in which shard and at what dtype.
struct MLXPackedFixture {
    struct Tensor {
        let name: String
        let dtype: String
        let shape: [Int]
        let data: Data
    }

    var bits = 4
    var groupSize = 64
    /// Written as `"quantization"` in config.json; `nil` omits the key.
    var quantisationConfiguration: (bits: Int, groupSize: Int)?
    var shards: [[Tensor]] = []
    /// Extra spaces appended to a shard's header, to make two shards' data sections start at the same offset.
    var headerPadding: [Int] = []

    init(bits: Int = 4, groupSize: Int = 64) {
        self.bits = bits
        self.groupSize = groupSize
        self.quantisationConfiguration = (bits, groupSize)
    }

    // MARK: - Tensors

    /// `rows` x `inFeatures` weights packed at `bits`, with one fp16 scale and bias per group. Every packed word is `0x11111111`
    /// (each four-bit field is 1), group `g` has scale `g + 1` and bias 0.5, so an element of group `g` decodes to `g + 1.5` and
    /// a wrong plane offset decodes to a different, recognisable number.
    static func quantised(
        _ name: String, rows: Int = 4, inFeatures: Int = 128, bits: Int = 4, groupSize: Int = 64,
        planeDtype: String = "F16"
    ) -> (weight: Tensor, scales: Tensor, biases: Tensor) {
        let words = inFeatures * bits / 32
        let groups = rows * (inFeatures / groupSize)
        let weight = Tensor(
            name: "\(name).weight", dtype: "U32", shape: [rows, words],
            data: Data(repeating: 0x11, count: rows * words * 4))
        func plane(_ suffix: String, _ value: (Int) -> Float) -> Tensor {
            var data = Data()
            for group in 0 ..< groups { data.append(encode(value(group), as: planeDtype)) }
            return Tensor(
                name: "\(name).\(suffix)", dtype: planeDtype, shape: [rows, inFeatures / groupSize], data: data)
        }
        return (weight, plane("scales") { Float($0 + 1) }, plane("biases") { _ in 0.5 })
    }

    static func encode(_ value: Float, as dtype: String) -> Data {
        switch dtype {
            case "F16": littleEndian(UInt64(Float16(value).bitPattern), bytes: 2)
            case "BF16": littleEndian(UInt64(value.bitPattern >> 16), bytes: 2)
            default: littleEndian(UInt64(value.bitPattern), bytes: 4)
        }
    }

    static func littleEndian(_ value: UInt64, bytes: Int) -> Data {
        Data((0 ..< bytes).map { UInt8(truncatingIfNeeded: value >> (8 * UInt64($0))) })
    }

    // MARK: - Writing

    /// Creates the directory and returns it; the caller removes it.
    func write() throws -> URL {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("mlx-packed-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        var config =
            "\"model_type\":\"llama\",\"hidden_size\":64,\"num_hidden_layers\":1,\"num_attention_heads\":2"
        if let quantisationConfiguration {
            config +=
                ",\"quantization\":{\"bits\":\(quantisationConfiguration.bits),"
                + "\"group_size\":\(quantisationConfiguration.groupSize)}"
        }
        try Data("{\(config)}".utf8).write(to: directory.appendingPathComponent("config.json"))
        for (index, tensors) in shards.enumerated() {
            let name = "model-\(Self.padded(index + 1))-of-\(Self.padded(shards.count)).safetensors"
            try Self.shard(tensors, padding: index < headerPadding.count ? headerPadding[index] : 0)
                .write(to: directory.appendingPathComponent(name))
        }
        return directory
    }

    private static func padded(_ number: Int) -> String {
        String(repeating: "0", count: Swift.max(0, 5 - String(number).count)) + String(number)
    }

    /// Header, then data; the header is padded so the data section starts at an even offset, as reference writers do.
    static func shard(_ tensors: [Tensor], padding: Int = 0) -> Data {
        var entries: [String] = []
        var offset = 0
        var body = Data()
        for tensor in tensors {
            let shape = tensor.shape.map(String.init).joined(separator: ",")
            entries.append(
                "\"\(tensor.name)\":{\"dtype\":\"\(tensor.dtype)\",\"shape\":[\(shape)],"
                    + "\"data_offsets\":[\(offset),\(offset + tensor.data.count)]}")
            offset += tensor.data.count
            body.append(tensor.data)
        }
        var header = Data(("{" + entries.joined(separator: ",") + "}").utf8)
        header.append(Data(repeating: UInt8(ascii: " "), count: padding))
        if (8 + header.count) % 2 != 0 { header.append(UInt8(ascii: " ")) }
        var bytes = littleEndian(UInt64(header.count), bytes: 8)
        bytes.append(header)
        bytes.append(body)
        return bytes
    }
}

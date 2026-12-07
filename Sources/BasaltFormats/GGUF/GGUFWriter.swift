public import BasaltCore
public import Foundation

/// Writes a copy of a GGUF file with some tensors replaced: the edited checkpoint of a weight-editing experiment.
///
/// **The header and metadata are copied byte for byte.** The reader widens every value (`int32` and `uint64` alike
/// become ``MetadataValue/integer(_:)``), so re-serialising what it parsed would change keys' types, and llama.cpp refuses
/// several keys of the wrong type. Only the tensor table and the data are written anew: each tensor keeps its name,
/// shape and order; a replaced tensor brings its own type and bytes — an edited `Q5_K` matrix may come back as `F16`,
/// since the engine has no k-quant encoder and GGUF allows a type per tensor — and every offset is recomputed at the
/// file's alignment. Tensors not replaced are copied from the source mapping a slice at a time, so a 6.6 GB model is
/// streamed, never held twice.
public enum GGUFWriter {
    /// Writes `source` to `destination`, with each tensor named in `replacements` taken from there instead.
    ///
    /// - Throws: ``EngineError/missingTensor(name:)`` for a replacement the source does not have,
    ///   ``EngineError/shapeMismatch(expected:actual:)`` for one of another shape,
    ///   ``EngineError/unsupportedQuantisation(_:)`` for a type GGUF cannot name, and
    ///   ``EngineError/unreadableFile(path:errno:)`` when the destination cannot be written.
    public static func write(
        copying source: URL, replacing replacements: [String: TensorView] = [:], to destination: URL
    ) throws(EngineError) {
        let file = try MappedFile(contentsOf: source)
        let layout = try GGUFFormat.layout(of: file, path: source.path)
        var remaining = replacements
        var entries: [(descriptor: TensorDescriptor, type: UInt32, bytes: Data)] = []
        for descriptor in layout.descriptors {
            if let replacement = remaining.removeValue(forKey: descriptor.name) {
                guard replacement.descriptor.shape.dimensions == descriptor.shape.dimensions else {
                    throw EngineError.shapeMismatch(
                        expected: descriptor.shape.dimensions, actual: replacement.descriptor.shape.dimensions)
                }
                guard let type = GGMLType(scheme: replacement.descriptor.quantisation) else {
                    throw EngineError.unsupportedQuantisation(
                        "\(replacement.descriptor.quantisation) cannot be written to a GGUF file")
                }
                entries.append((descriptor, type.rawTag, replacement.bytes))
            } else {
                guard let type = GGMLType(scheme: descriptor.quantisation) else {
                    throw EngineError.unsupportedQuantisation("\(descriptor.quantisation) in \(descriptor.name)")
                }
                let bytes = try file.slice(
                    offset: layout.dataOffset + descriptor.dataOffset, count: descriptor.byteCount)
                entries.append((descriptor, type.rawTag, bytes))
            }
        }
        if let unknown = remaining.keys.sorted().first { throw EngineError.missingTensor(name: unknown) }

        var output = try Output(destination)
        try output.write(try file.slice(offset: 0, count: layout.tensorTableOffset))
        var offset = 0
        for entry in entries {
            try output.write(lengthPrefixed: entry.descriptor.name)
            try output.write(UInt32(entry.descriptor.shape.dimensions.count))
            for extent in entry.descriptor.shape.dimensions { try output.write(UInt64(extent)) }
            try output.write(entry.type)
            try output.write(UInt64(offset))
            offset = padded(offset + entry.bytes.count, to: layout.alignment)
        }
        try output.pad(to: layout.alignment)
        for entry in entries {
            try output.write(entry.bytes)
            try output.pad(to: layout.alignment)
        }
        try output.close()
    }

    static func padded(_ value: Int, to alignment: Int) -> Int {
        (value + alignment - 1) / alignment * alignment
    }

    /// A destination written in order, counting bytes for alignment.
    private struct Output {
        let handle: FileHandle
        let path: String
        var count = 0

        init(_ url: URL) throws(EngineError) {
            guard FileManager.default.createFile(atPath: url.path, contents: nil),
                let handle = FileHandle(forWritingAtPath: url.path)
            else { throw EngineError.unreadableFile(path: url.path, errno: EACCES) }
            self.handle = handle
            path = url.path
        }

        mutating func write(_ data: Data) throws(EngineError) {
            // In slices: one `write` of a multi-gigabyte mapping would fault the whole tensor in at once.
            let chunk = 64 << 20
            var start = data.startIndex
            while start < data.endIndex {
                let end = Swift.min(start + chunk, data.endIndex)
                do {
                    try handle.write(contentsOf: data[start ..< end])
                } catch {
                    throw EngineError.unreadableFile(path: path, errno: EIO)
                }
                start = end
            }
            count += data.count
        }

        mutating func write<T: FixedWidthInteger>(_ value: T) throws(EngineError) {
            try write(withUnsafeBytes(of: value.littleEndian) { unsafe Data($0) })
        }

        mutating func write(lengthPrefixed text: String) throws(EngineError) {
            let bytes = Data(text.utf8)
            try write(UInt64(bytes.count))
            try write(bytes)
        }

        mutating func pad(to alignment: Int) throws(EngineError) {
            let target = GGUFWriter.padded(count, to: alignment)
            if target > count { try write(Data(count: target - count)) }
        }

        func close() throws(EngineError) {
            do {
                try handle.close()
            } catch {
                throw EngineError.unreadableFile(path: path, errno: EIO)
            }
        }
    }
}

extension GGMLType {
    /// The tag GGUF stores for `scheme`, or `nil` for one it has no tag for.
    public init?(scheme: QuantisationScheme) {
        let tags: [QuantisationScheme: GGMLType] = [
            .none(.float32): .f32, .none(.float16): .f16, .none(.bfloat16): .bf16, .q4_0: .q4_0, .q4_1: .q4_1,
            .q5_0: .q5_0, .q5_1: .q5_1, .q8_0: .q8_0, .q2_K: .q2_K, .q3_K: .q3_K, .q4_K: .q4_K, .q5_K: .q5_K,
            .q6_K: .q6_K, .iq3_XXS: .iq3_XXS, .iq4_NL: .iq4_NL, .iq3_S: .iq3_S, .iq2_S: .iq2_S, .iq4_XS: .iq4_XS
        ]
        if let tag = tags[scheme] {
            self = tag
            return
        }
        if case .opaque(let name, let elements, let bytes) = scheme,
            let tag = GGMLType.knownSizes.first(where: { $0.value.0 == name })?.key
        {
            self = .known(tag: tag, name: name, blockElements: elements, blockBytes: bytes)
            return
        }
        return nil
    }
}

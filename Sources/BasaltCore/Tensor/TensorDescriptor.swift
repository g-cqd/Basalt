public import Foundation

/// Where one named tensor lives inside a model file, and what it holds — metadata only, no bytes, so loading a 4 GiB model is an operation on a few hundred small structs. Bytes are materialised on demand by ``ModelWeights/view(of:)``.
public struct TensorDescriptor: Sendable, Hashable {
    /// The name the file gives it, e.g. `blk.0.attn_q.weight`.
    public let name: String

    public let shape: TensorShape

    public let quantisation: QuantisationScheme

    public let dataOffset: Int

    /// Derived from shape and scheme rather than taken on trust from the file.
    public let byteCount: Int

    public init(
        name: String, shape: TensorShape, quantisation: QuantisationScheme, dataOffset: Int
    ) throws(EngineError) {
        guard dataOffset >= 0 else {
            throw EngineError.malformedField("tensor \(name) has offset \(dataOffset)")
        }
        self.name = name
        self.shape = shape
        self.quantisation = quantisation
        self.dataOffset = dataOffset
        self.byteCount = try quantisation.byteCount(forElements: shape.elementCount)
    }

    public var elementCount: Int { shape.elementCount }
}

/// A read-only window onto one tensor's bytes. Holds the mapped `Data` alive so a view cannot outlive the mapping it points into; copying a view is a retain, not a byte copy.
public struct TensorView: Sendable {
    public let descriptor: TensorDescriptor

    /// Exactly `descriptor.byteCount` bytes, still file-backed.
    public let bytes: Data

    /// `nil` for every ggml packing (scales interleaved in-block); present for MLX's separate sibling tensors.
    public let scales: Data?

    /// MLX's `w = q * scale + bias` makes this not optional in the arithmetic even though it's optional in this type — a scheme with no separate planes has neither.
    public let biases: Data?

    public init(
        descriptor: TensorDescriptor, bytes: Data, scales: Data? = nil, biases: Data? = nil
    ) throws(EngineError) {
        guard bytes.count == descriptor.byteCount else {
            throw EngineError.truncatedFile(
                path: descriptor.name, needed: descriptor.byteCount, available: bytes.count)
        }
        let auxiliary = descriptor.quantisation.auxiliaryBytesPerBlock
        if auxiliary > 0 {
            let groups = descriptor.elementCount / descriptor.quantisation.blockElementCount
            // Half the auxiliary bytes are scale, half bias, both fp16.
            let expected = groups * (auxiliary / 2)
            guard scales?.count == expected, biases?.count == expected else {
                throw EngineError.shapeMismatch(
                    expected: [expected, expected],
                    actual: [scales?.count ?? -1, biases?.count ?? -1])
            }
        }
        self.descriptor = descriptor
        self.bytes = bytes
        self.scales = scales
        self.biases = biases
    }

    public var shape: TensorShape { descriptor.shape }
    public var quantisation: QuantisationScheme { descriptor.quantisation }
    public var elementCount: Int { descriptor.elementCount }

    /// The pointer is valid only for the duration of `body`; prefer ``rows(_:)`` for a partly-active checkpoint, since this faults in every page of the tensor.
    public func withUnsafeBytes<R>(_ body: (UnsafeRawBufferPointer) throws -> R) rethrows -> R {
        try unsafe bytes.withUnsafeBytes(body)
    }

    /// The preferred seam, used by every kernel in this package: a `RawSpan` carries its own length, so a load past the end traps at the mistake instead of reading a neighbouring tensor and producing plausible output.
    public func withRawSpan<R>(_ body: (RawSpan) throws -> R) rethrows -> R {
        try unsafe bytes.withUnsafeBytes { raw in try body(unsafe raw.bytes) }
    }

    /// `nil` when this tensor has no separate planes, so a caller cannot mistake an absent plane for an empty one.
    public func withPlaneSpans<R>(
        _ body: (_ scales: RawSpan, _ biases: RawSpan) throws -> R
    ) rethrows -> R? {
        guard let scales, let biases else { return nil }
        return try unsafe scales.withUnsafeBytes { scaleRaw in
            try unsafe biases.withUnsafeBytes { biasRaw in
                try body(unsafe scaleRaw.bytes, unsafe biasRaw.bytes)
            }
        }
    }

    /// Still zero-copy and lazy: slicing a `Data` slice neither copies nor faults, so pages behind rows outside `range` are never touched. `range` indexes the outermost axis; a row that straddles a quantisation block is refused, since it can't be addressed without decoding its neighbour.
    public func rows(_ range: Range<Int>) throws(EngineError) -> TensorView {
        guard shape.rank >= 2, let rowCount = shape.dimensions.last, rowCount > 0 else {
            throw EngineError.invalidShape(dimensions: shape.dimensions)
        }
        guard range.lowerBound >= 0, range.upperBound <= rowCount else {
            throw EngineError.shapeMismatch(
                expected: [0, rowCount], actual: [range.lowerBound, range.upperBound])
        }
        let rowElements = elementCount / rowCount
        let blockSize = quantisation.blockElementCount
        guard rowElements % blockSize == 0 else {
            throw EngineError.misalignedTensor(elements: rowElements, blockSize: blockSize)
        }
        let groupsPerRow = rowElements / blockSize
        let rowBytes = groupsPerRow * quantisation.blockByteCount
        var dimensions = shape.dimensions
        dimensions[dimensions.count - 1] = range.count
        let sliced = try TensorDescriptor(
            name: "\(descriptor.name)[\(range.lowerBound)..<\(range.upperBound)]",
            shape: try TensorShape(dimensions),
            quantisation: quantisation,
            dataOffset: descriptor.dataOffset + range.lowerBound * rowBytes)
        let start = bytes.startIndex + range.lowerBound * rowBytes
        // Scale/bias planes are row-major over the same rows, at two bytes per group, so they slice by the same row range.
        let planeRowBytes = groupsPerRow * (quantisation.auxiliaryBytesPerBlock / 2)
        func slicePlane(_ plane: Data?) -> Data? {
            guard let plane, planeRowBytes > 0 else { return nil }
            let planeStart = plane.startIndex + range.lowerBound * planeRowBytes
            return plane[planeStart ..< (planeStart + range.count * planeRowBytes)]
        }
        return try TensorView(
            descriptor: sliced, bytes: bytes[start ..< (start + range.count * rowBytes)],
            scales: slicePlane(scales), biases: slicePlane(biases))
    }

    /// Zero-copy 2D view of single expert `index` out of a 3D stacked expert tensor (`[cols, rows, expertCount]`),
    /// stripping the outermost expert axis `[..., 1]` -> `[cols, rows]` without faulting non-selected experts!
    public func expertSlice(_ index: Int) throws(EngineError) -> TensorView {
        let one = try rows(index ..< (index + 1))
        guard one.shape.rank == 3, one.shape.dimensions[2] == 1 else {
            return one
        }
        let desc2D = try TensorDescriptor(
            name: one.descriptor.name,
            shape: try TensorShape([one.shape.dimensions[0], one.shape.dimensions[1]]),
            quantisation: one.quantisation,
            dataOffset: one.descriptor.dataOffset)
        return try TensorView(
            descriptor: desc2D, bytes: one.bytes, scales: one.scales, biases: one.biases)
    }
}

/// Owned, unquantised, writable tensor storage. Deliberately `Data`-backed rather than `[Float]`: a non-CPU backend needs the bytes at a stable address, and on Apple silicon's unified memory a page-aligned host allocation is directly wrappable as an `MTLBuffer` with `bytesNoCopy`.
public struct MutableTensor: Sendable {
    public let dataType: TensorDataType

    public let shape: TensorShape

    public private(set) var bytes: Data

    public init(dataType: TensorDataType, shape: TensorShape) {
        self.dataType = dataType
        self.shape = shape
        self.bytes = Data(count: dataType.byteCount(forElements: shape.elementCount))
    }

    public init(dataType: TensorDataType, shape: TensorShape, bytes: Data) throws(EngineError) {
        let expected = dataType.byteCount(forElements: shape.elementCount)
        guard bytes.count == expected else {
            throw EngineError.shapeMismatch(expected: [expected], actual: [bytes.count])
        }
        self.dataType = dataType
        self.shape = shape
        self.bytes = bytes
    }

    public var elementCount: Int { shape.elementCount }

    public mutating func withUnsafeMutableBytes<R>(
        _ body: (UnsafeMutableRawBufferPointer) throws -> R
    ) rethrows -> R {
        try unsafe bytes.withUnsafeMutableBytes(body)
    }

    public func withUnsafeBytes<R>(_ body: (UnsafeRawBufferPointer) throws -> R) rethrows -> R {
        try unsafe bytes.withUnsafeBytes(body)
    }

    /// The seam every kernel writes through: bounds are carried by the span, so a miscomputed output index traps rather than corrupting the next tensor. `T` must be the storage's element type — passing another reinterprets the bytes.
    public mutating func withMutableSpan<T, R>(
        of type: T.Type, _ body: (inout MutableSpan<T>) throws -> R
    ) rethrows -> R {
        try unsafe bytes.withUnsafeMutableBytes { raw in
            let typed = unsafe raw.bindMemory(to: T.self)
            var span = unsafe typed.mutableSpan
            return try body(&span)
        }
    }

    public func withSpan<T, R>(
        of type: T.Type, _ body: (Span<T>) throws -> R
    ) rethrows -> R {
        try unsafe bytes.withUnsafeBytes { raw in
            try body(unsafe raw.bindMemory(to: T.self).span)
        }
    }

    /// Zero-copy (a retain, since `Data` slices share storage); the view stays valid if the tensor is mutated afterwards, since that copies rather than corrupting the view.
    public func view(named name: String = "intermediate") throws(EngineError) -> TensorView {
        let descriptor = try TensorDescriptor(
            name: name, shape: shape, quantisation: .none(dataType), dataOffset: 0)
        return try TensorView(descriptor: descriptor, bytes: bytes)
    }

    public func toFloat32Array() throws(EngineError) -> [Float] {
        switch dataType {
            case .float32:
                return unsafe bytes.withUnsafeBytes { raw in
                    unsafe Array(raw.bindMemory(to: Float.self))
                }
            case .float16:
                return unsafe bytes.withUnsafeBytes { raw in
                    unsafe raw.bindMemory(to: Float16.self).map(Float.init)
                }
            default:
                throw EngineError.unsupportedQuantisation("cannot widen \(dataType.rawValue) to f32")
        }
    }
}

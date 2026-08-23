import Foundation

/// Where one named tensor lives inside a model file, and what it holds.
///
/// Metadata only — no bytes. A loader builds one of these per tensor while
/// parsing the header, which is what makes loading a 4 GiB model an operation
/// on a few hundred small structs rather than on gigabytes. The bytes are
/// materialised on demand by ``ModelWeights/view(of:)``.
public struct TensorDescriptor: Sendable, Hashable {
    /// The name the file gives it, e.g. `blk.0.attn_q.weight`.
    public let name: String

    /// Extents, innermost first.
    public let shape: TensorShape

    /// How the weights are packed.
    public let quantisation: QuantisationScheme

    /// Byte offset from the start of the file's data section.
    public let dataOffset: Int

    /// Bytes this tensor occupies, derived from shape and scheme rather than
    /// taken on trust from the file.
    public let byteCount: Int

    /// - Throws: ``EngineError/misalignedTensor(elements:blockSize:)`` when the
    ///   element count is not a whole number of quantisation blocks, or
    ///   ``EngineError/malformedField(_:)`` for a negative offset.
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

    /// Number of weights.
    public var elementCount: Int { shape.elementCount }
}

/// A read-only window onto one tensor's bytes.
///
/// Holds the mapped `Data` alive, so a view cannot outlive the mapping it
/// points into — the invariant that replaces manual lifetime management here.
/// Copying a view is a retain, not a byte copy, because `Data` slices share
/// storage.
public struct TensorView: Sendable {
    /// What this tensor is.
    public let descriptor: TensorDescriptor

    /// Exactly `descriptor.byteCount` bytes, still file-backed.
    public let bytes: Data

    /// One fp16 scale per quantisation group, when the format stores them in a
    /// separate tensor.
    ///
    /// `nil` for every ggml packing, which interleaves its scales into the
    /// block. Present for MLX, which writes `layer.weight`, `layer.scales` and
    /// `layer.biases` as three siblings. The engine keeps them separate rather
    /// than repacking on load: repacking would mean writing a gigabyte to
    /// anonymous memory to open a model, which is the cost the whole mapped
    /// design exists to avoid.
    public let scales: Data?

    /// One fp16 bias per quantisation group, alongside ``scales``.
    ///
    /// MLX's affine quantisation is `w = q * scale + bias`, so the bias is not
    /// optional in the arithmetic even though it is optional in this type —
    /// a scheme that has no separate planes has neither.
    public let biases: Data?

    /// - Throws: ``EngineError/truncatedFile(path:needed:available:)`` when a
    ///   slice is the wrong length for the descriptor, which is how a truncated
    ///   download is caught before it becomes wrong arithmetic.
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
            // Half the auxiliary bytes are scale and half are bias, both fp16.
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

    /// Runs `body` over the tensor's raw bytes.
    ///
    /// The one unsafe seam on the read side. The invariant the caller must
    /// keep: the pointer is valid only for the duration of `body`, and the
    /// region is exactly `descriptor.byteCount` bytes — enforced by the
    /// initialiser, so a kernel may index it against the descriptor without
    /// re-checking on every element.
    ///
    /// Calling this faults in every page of the tensor. For a checkpoint whose
    /// weights are only partly active per token, prefer ``rows(_:)`` and touch
    /// the rows that fire: the pages behind the rest stay unmapped, and being
    /// file-backed they cost nothing to leave that way.
    ///
    /// - Complexity: O(1) to establish; `body` decides the rest.
    public func withUnsafeBytes<R>(_ body: (UnsafeRawBufferPointer) throws -> R) rethrows -> R {
        try unsafe bytes.withUnsafeBytes(body)
    }

    /// Runs `body` over the tensor's bytes as a bounds-checked ``RawSpan``.
    ///
    /// The preferred seam, and the one every kernel in this package uses. A
    /// `RawSpan` carries its own length, so a load past the end traps at the
    /// point of the mistake instead of reading a neighbouring tensor and
    /// producing plausible output — which is the failure mode that makes a
    /// quantisation bug take a day to find.
    ///
    /// The remaining unsafety is confined to two places: this function, which
    /// borrows the mapping for the duration of `body`, and the individual
    /// `unsafeLoadUnaligned` calls, which are unaligned by necessity because
    /// `ggml` blocks put fp16 scales at odd offsets. Both are bounds-checked.
    ///
    /// - Invariant: the span is exactly `descriptor.byteCount` bytes, enforced
    ///   by ``init(descriptor:bytes:scales:biases:)``, and is valid only for
    ///   the duration of `body`.
    /// - Complexity: O(1) to establish; `body` decides the rest.
    public func withRawSpan<R>(_ body: (RawSpan) throws -> R) rethrows -> R {
        try unsafe bytes.withUnsafeBytes { raw in try body(unsafe raw.bytes) }
    }

    /// Runs `body` over the scale and bias planes, for a packing that has them.
    ///
    /// - Returns: `nil` when this tensor has no separate planes, so a caller
    ///   cannot mistake an absent plane for an empty one.
    /// - Complexity: O(1) to establish; `body` decides the rest.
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

    /// A view of a contiguous run of rows, still zero-copy and still lazy.
    ///
    /// The mechanism for reading a per-token active subset. A mixture-of-experts
    /// layer stores every expert in one tensor and fires a few; a nested model
    /// stores the full width and uses a prefix of it. Both are a row range, and
    /// slicing a `Data` slice neither copies nor faults — the pages behind rows
    /// outside `range` are never touched, which is the entire reason the
    /// weights are mapped rather than read.
    ///
    /// - Parameter range: rows in the *outermost* axis, i.e. indices into
    ///   `shape.dimensions.last`. Row `j` is the `j`-th run of
    ///   `shape.leadingDimension` contiguous weights.
    /// - Throws: ``EngineError/invalidShape(dimensions:)`` when the tensor is
    ///   not at least rank 2, ``EngineError/misalignedTensor(elements:blockSize:)``
    ///   when a row is not a whole number of quantisation blocks — a row that
    ///   straddles a block cannot be addressed without decoding its neighbour —
    ///   or ``EngineError/shapeMismatch(expected:actual:)`` for a range outside
    ///   the tensor.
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
        // The scale and bias planes are row-major over the same rows, at two
        // bytes per group, so they slice by the same row range.
        let planeRowBytes = groupsPerRow * (quantisation.auxiliaryBytesPerBlock / 2)
        func slicePlane(_ plane: Data?) -> Data? {
            guard let plane, planeRowBytes > 0 else { return nil }
            let planeStart = plane.startIndex + range.lowerBound * planeRowBytes
            return plane[planeStart..<(planeStart + range.count * planeRowBytes)]
        }
        return try TensorView(
            descriptor: sliced, bytes: bytes[start..<(start + range.count * rowBytes)],
            scales: slicePlane(scales), biases: slicePlane(biases))
    }
}

/// Owned, unquantised, writable tensor storage.
///
/// Deliberately `Data`-backed rather than `[Float]`: a backend that is not the
/// CPU needs the bytes at a stable address it can hand to a driver, and on
/// Apple silicon's unified memory a page-aligned host allocation is directly
/// wrappable as an `MTLBuffer` with `bytesNoCopy`. Keeping outputs as bytes
/// plus a dtype means adding such a backend needs no change here.
public struct MutableTensor: Sendable {
    /// Element type of the stored values.
    public let dataType: TensorDataType

    /// Extents, innermost first.
    public let shape: TensorShape

    /// The values.
    public private(set) var bytes: Data

    /// Allocates zeroed storage for `shape` elements of `dataType`.
    public init(dataType: TensorDataType, shape: TensorShape) {
        self.dataType = dataType
        self.shape = shape
        self.bytes = Data(count: dataType.byteCount(forElements: shape.elementCount))
    }

    /// Wraps existing bytes.
    ///
    /// - Throws: ``EngineError/shapeMismatch(expected:actual:)`` when the byte
    ///   count does not match the shape.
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

    /// Runs `body` over the storage for writing.
    ///
    /// The one unsafe seam on the write side. The region is exactly
    /// `dataType.byteCount(forElements: shape.elementCount)` bytes and is
    /// valid only for the duration of `body`.
    public mutating func withUnsafeMutableBytes<R>(
        _ body: (UnsafeMutableRawBufferPointer) throws -> R
    ) rethrows -> R {
        try unsafe bytes.withUnsafeMutableBytes(body)
    }

    /// Runs `body` over the storage for reading.
    ///
    /// - Complexity: O(1) to establish; `body` decides the rest.
    public func withUnsafeBytes<R>(_ body: (UnsafeRawBufferPointer) throws -> R) rethrows -> R {
        try unsafe bytes.withUnsafeBytes(body)
    }

    /// Runs `body` over the storage as a bounds-checked ``MutableSpan``.
    ///
    /// The write-side counterpart to ``TensorView/withRawSpan(_:)``, and the
    /// seam every kernel writes through. Bounds are carried by the span, so a
    /// kernel that miscomputes an output index traps rather than corrupting the
    /// next tensor.
    ///
    /// - Precondition: `T` must be the storage's element type; passing another
    ///   reinterprets the bytes.
    /// - Invariant: the span covers exactly `shape.elementCount` elements and
    ///   is valid only for the duration of `body`.
    /// - Complexity: O(1) to establish; `body` decides the rest.
    public mutating func withMutableSpan<T, R>(
        of type: T.Type, _ body: (inout MutableSpan<T>) throws -> R
    ) rethrows -> R {
        try unsafe bytes.withUnsafeMutableBytes { raw in
            let typed = unsafe raw.bindMemory(to: T.self)
            var span = unsafe typed.mutableSpan
            return try body(&span)
        }
    }

    /// Runs `body` over the storage as a bounds-checked read-only ``Span``.
    ///
    /// - Complexity: O(1) to establish; `body` decides the rest.
    public func withSpan<T, R>(
        of type: T.Type, _ body: (Span<T>) throws -> R
    ) rethrows -> R {
        try unsafe bytes.withUnsafeBytes { raw in
            try body(unsafe raw.bindMemory(to: T.self).span)
        }
    }

    /// A read-only view of this tensor, for handing an intermediate result to a
    /// primitive that takes one.
    ///
    /// Zero-copy: `Data` slices share storage, so this is a retain. The view
    /// keeps the bytes alive independently, which means mutating the tensor
    /// afterwards copies rather than corrupting the view — correct, but it is
    /// why a hot loop should finish with a view before writing again.
    ///
    /// - Complexity: O(1).
    public func view(named name: String = "intermediate") throws(EngineError) -> TensorView {
        let descriptor = try TensorDescriptor(
            name: name, shape: shape, quantisation: .none(dataType), dataOffset: 0)
        return try TensorView(descriptor: descriptor, bytes: bytes)
    }

    /// The values as `Float`, for tests and for callers that want a plain
    /// array. Copies, and says so in the name's absence of "view".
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

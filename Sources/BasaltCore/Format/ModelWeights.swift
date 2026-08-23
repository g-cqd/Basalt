import Foundation

/// A loaded model, in the one representation the runtime understands.
///
/// The point of this type is that nothing downstream of it can tell whether the
/// file was GGUF or safetensors. A loader's whole job is to produce one of
/// these; the runtime's whole input is one of these. That is what makes the
/// engine format-blind, and it is why the tensor bytes are reached through
/// ``view(of:)`` rather than being handed over as arrays — the mapping stays
/// lazy, so opening a 4 GiB model touches only its header.
public struct ModelWeights: Sendable {
    /// Which loader produced this — `gguf`, `mlx`.
    public let format: String

    /// The file or directory it came from.
    public let sourcePath: String

    /// Shape and hyperparameters.
    public let architecture: ArchitectureMetadata

    /// Where to find the tokenizer.
    public let tokenizer: TokenizerReference

    /// The whole original header, nothing dropped.
    public let metadata: ModelMetadata

    /// Tensor names in file order.
    public let tensorNames: [String]

    /// Where each tensor's bytes are. Private so that the only way to reach
    /// them is through the bounds-checked accessor.
    private let placements: [String: TensorPlacement]

    public init(
        format: String,
        sourcePath: String,
        architecture: ArchitectureMetadata,
        tokenizer: TokenizerReference,
        metadata: ModelMetadata,
        placements: [TensorPlacement]
    ) {
        self.format = format
        self.sourcePath = sourcePath
        self.architecture = architecture
        self.tokenizer = tokenizer
        self.metadata = metadata
        self.tensorNames = placements.map(\.descriptor.name)
        self.placements = Dictionary(
            placements.map { ($0.descriptor.name, $0) }, uniquingKeysWith: { first, _ in first })
    }

    /// How many tensors the model has.
    public var tensorCount: Int { placements.count }

    /// What the named tensor is, without touching its bytes.
    ///
    /// - Throws: ``EngineError/missingTensor(name:)``.
    public func descriptor(of name: String) throws(EngineError) -> TensorDescriptor {
        guard let placement = placements[name] else {
            throw EngineError.missingTensor(name: name)
        }
        return placement.descriptor
    }

    /// Whether the model has a tensor by this name.
    public func contains(_ name: String) -> Bool { placements[name] != nil }

    /// The named tensor's bytes, still file-backed.
    ///
    /// Faults in only the pages actually read. Calling this for every tensor of
    /// a 4 GiB model does map the whole model, but under memory pressure the
    /// kernel can evict those pages and re-fault them, which anonymous memory
    /// cannot do — the difference between a large model being slow and being
    /// impossible on a 16 GiB machine.
    ///
    /// - Throws: ``EngineError/missingTensor(name:)``, or
    ///   ``EngineError/truncatedFile(path:needed:available:)`` if the file is
    ///   shorter than its own header claims.
    public func view(of name: String) throws(EngineError) -> TensorView {
        guard let placement = placements[name] else {
            throw EngineError.missingTensor(name: name)
        }
        let bytes = try placement.file.slice(
            offset: placement.baseOffset + placement.descriptor.dataOffset,
            count: placement.descriptor.byteCount)
        guard let planes = placement.planes else {
            return try TensorView(descriptor: placement.descriptor, bytes: bytes)
        }
        return try TensorView(
            descriptor: placement.descriptor,
            bytes: bytes,
            scales: try placement.file.slice(
                offset: placement.baseOffset + planes.scaleOffset, count: planes.byteCount),
            biases: try placement.file.slice(
                offset: placement.baseOffset + planes.biasOffset, count: planes.byteCount))
    }

    /// Total packed bytes across every tensor.
    public var totalTensorBytes: Int {
        placements.values.reduce(0) { $0 + $1.descriptor.byteCount }
    }

    /// The distinct packings the model uses, which is what a backend's
    /// capabilities must cover for it to run the model unaided.
    public var quantisations: Set<QuantisationScheme> {
        Set(placements.values.map(\.descriptor.quantisation))
    }
}

/// One tensor's descriptor plus the mapping and base offset it lives at.
///
/// Separate from ``TensorDescriptor`` because a descriptor is pure metadata that
/// a test can build without a file, while a placement necessarily holds a
/// mapping open. The split also handles sharded models for free: safetensors
/// splits a large model across `model-00001-of-00003.safetensors`, so different
/// placements point at different files.
public struct TensorPlacement: Sendable {
    public let descriptor: TensorDescriptor

    /// The mapped file this tensor lives in.
    public let file: MappedFile

    /// Offset of the file's data section. `descriptor.dataOffset` is relative
    /// to this, matching how both formats state their offsets.
    public let baseOffset: Int

    /// Where the scale and bias planes are, for a format that stores them
    /// apart from the weights.
    ///
    /// `nil` for every ggml packing. MLX writes `layer.weight`,
    /// `layer.scales` and `layer.biases` as three sibling tensors, and the
    /// engine keeps them apart rather than repacking on load — repacking would
    /// mean writing a gigabyte into anonymous memory to open a model, which is
    /// the cost the mapped design exists to avoid.
    public struct Planes: Sendable {
        public let scaleOffset: Int
        public let biasOffset: Int
        /// Bytes in each plane; they are the same shape.
        public let byteCount: Int

        public init(scaleOffset: Int, biasOffset: Int, byteCount: Int) {
            self.scaleOffset = scaleOffset
            self.biasOffset = biasOffset
            self.byteCount = byteCount
        }
    }

    public let planes: Planes?

    public init(
        descriptor: TensorDescriptor, file: MappedFile, baseOffset: Int, planes: Planes? = nil
    ) {
        self.descriptor = descriptor
        self.file = file
        self.baseOffset = baseOffset
        self.planes = planes
    }
}

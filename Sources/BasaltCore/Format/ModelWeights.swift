import Foundation

/// A loaded model, in the one representation the runtime understands: nothing downstream can tell whether the source was GGUF or safetensors. Tensor bytes are reached through ``view(of:)`` rather than handed over as arrays, so the mapping stays lazy and opening a 4 GiB model touches only its header.
public struct ModelWeights: Sendable {
    public let format: String

    public let sourcePath: String

    public let architecture: ArchitectureMetadata

    public let tokenizer: TokenizerReference

    public let metadata: ModelMetadata

    public let tensorNames: [String]

    /// Private so the only way to reach a tensor is through the bounds-checked accessor.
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
        let placements = placements + Self.splittingFusedProjections(placements)
        self.tensorNames = placements.map(\.descriptor.name)
        self.placements = Dictionary(
            placements.map { ($0.descriptor.name, $0) }, uniquingKeysWith: { first, _ in first })
    }

    /// How many tensors the model has.
    public var tensorCount: Int { placements.count }

    /// The distinct files the weights are mapped from: one for a GGUF, several for a sharded checkpoint.
    public var mappedFiles: [MappedFile] {
        var seen = Set<String>()
        return tensorNames.compactMap { placements[$0]?.file }.filter { seen.insert($0.path).inserted }
    }

    public func descriptor(of name: String) throws(EngineError) -> TensorDescriptor {
        guard let placement = placements[name] else {
            throw EngineError.missingTensor(name: name)
        }
        return placement.descriptor
    }

    public func contains(_ name: String) -> Bool { placements[name] != nil }

    /// File-backed pages can be evicted and re-faulted under memory pressure, unlike anonymous memory — the difference between a large model being slow and being impossible on a 16 GiB machine.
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

    public var totalTensorBytes: Int {
        placements.values.reduce(0) { $0 + $1.descriptor.byteCount }
    }

    public var quantisations: Set<QuantisationScheme> {
        Set(placements.values.map(\.descriptor.quantisation))
    }
}

/// Separate from ``TensorDescriptor`` because a descriptor is pure metadata a test can build without a file, while a placement holds a mapping open; also lets a sharded model's placements point at different files.
public struct TensorPlacement: Sendable {
    public let descriptor: TensorDescriptor

    /// The mapped file this tensor lives in.
    public let file: MappedFile

    /// `descriptor.dataOffset` is relative to this.
    public let baseOffset: Int

    /// `nil` for every ggml packing. MLX stores scales/biases as sibling tensors rather than interleaved, and they are kept separate rather than repacked on load (repacking would mean writing a gigabyte into anonymous memory to open a model).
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

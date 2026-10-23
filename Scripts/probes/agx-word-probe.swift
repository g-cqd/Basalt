// Compile an owned axpy archive, or execute one equal-size word/arithmetic-block edit per process.
// Build with swiftc -O -warnings-as-errors. No timing claim; a fresh process avoids pipeline-cache reuse.
import Foundation
import Metal

struct ProbeError: Error, CustomStringConvertible {
    let description: String
    init(_ description: String) { self.description = description }
}

struct Workload {
    let input: Data
    let initial: Data
    let scale: Float

    init(input: Data, initial: Data, scale: Float) throws {
        guard !input.isEmpty, input.count == initial.count, input.count.isMultiple(of: 4),
            input.count <= 262_144, scale.isFinite
        else { throw ProbeError("expected equal nonempty float32 buffers, at most 65536 values, and finite scale") }
        self.input = input
        self.initial = initial
        self.scale = scale
    }

    static func literals() throws -> Self {
        let input: [Float] = [0, 0, 0, 0]
        let initial: [Float] = [0, -0.5, 0.25, -100]
        return try Self(
            input: input.withUnsafeBytes { Data($0) }, initial: initial.withUnsafeBytes { Data($0) }, scale: 0)
    }
}

func hexBytes(_ text: String) throws -> Data {
    let characters = Array(text.utf8)
    guard !characters.isEmpty, characters.count <= 8192, characters.count.isMultiple(of: 2) else {
        throw ProbeError("expected 1...4096 bytes of hexadecimal")
    }
    var data = Data()
    for offset in stride(from: 0, to: characters.count, by: 2) {
        let pair = String(decoding: characters[offset ..< offset + 2], as: UTF8.self)
        guard let byte = UInt8(pair, radix: 16) else { throw ProbeError("invalid hexadecimal") }
        data.append(byte)
    }
    return data
}

func pipelineDescriptor(_ device: any MTLDevice, _ sourcePath: String) throws -> MTLComputePipelineDescriptor {
    let source = try String(contentsOfFile: sourcePath, encoding: .utf8)
    let library = try device.makeLibrary(source: source, options: nil)
    guard let function = library.makeFunction(name: "axpy") else { throw ProbeError("missing axpy function") }
    let descriptor = MTLComputePipelineDescriptor()
    descriptor.computeFunction = function
    return descriptor
}

func capture(_ device: any MTLDevice, source: String, output: String) throws {
    guard !FileManager.default.fileExists(atPath: output) else { throw ProbeError("output already exists") }
    let descriptor = try pipelineDescriptor(device, source)
    let archive = try device.makeBinaryArchive(descriptor: MTLBinaryArchiveDescriptor())
    try archive.addComputePipelineFunctions(descriptor: descriptor)
    try archive.serialize(to: URL(fileURLWithPath: output))
    print("captured\t\(device.name)\t\(output)")
}

func execute(_ device: any MTLDevice, pipeline: any MTLComputePipelineState, workload: Workload) throws -> Data {
    func buffer(_ data: Data) -> (any MTLBuffer)? {
        data.withUnsafeBytes { raw in raw.baseAddress.flatMap { device.makeBuffer(bytes: $0, length: raw.count) } }
    }
    guard let x = buffer(workload.input), let y = buffer(workload.initial),
        let queue = device.makeCommandQueue(), let command = queue.makeCommandBuffer(),
        let encoder = command.makeComputeCommandEncoder()
    else { throw ProbeError("buffer/queue/encoder allocation failed") }
    var scale = workload.scale
    let count = workload.input.count / 4
    let width = min(count, 64, pipeline.maxTotalThreadsPerThreadgroup)
    guard width > 0 else { throw ProbeError("invalid threadgroup limit") }
    encoder.setComputePipelineState(pipeline)
    encoder.setBuffer(x, offset: 0, index: 0)
    encoder.setBuffer(y, offset: 0, index: 1)
    encoder.setBytes(&scale, length: MemoryLayout<Float>.size, index: 2)
    encoder.dispatchThreads(
        MTLSize(width: count, height: 1, depth: 1),
        threadsPerThreadgroup: MTLSize(width: width, height: 1, depth: 1))
    encoder.endEncoding()
    command.commit()
    command.waitUntilCompleted()
    guard command.status == .completed else {
        throw ProbeError("GPU command failed: \(String(describing: command.error))")
    }
    return Data(bytes: y.contents(), count: workload.initial.count)
}

func run(
    _ device: any MTLDevice, source: String, archive: String, original: String, replacement: String,
    workload: Workload
) throws -> Data {
    var bytes = try Data(contentsOf: URL(fileURLWithPath: archive))
    let old = try hexBytes(original)
    let new = try hexBytes(replacement)
    guard old.count == new.count, let range = bytes.range(of: old),
        bytes.range(of: old, in: range.upperBound ..< bytes.endIndex) == nil
    else { throw ProbeError("same-length replacement and exactly one preimage required") }
    bytes.replaceSubrange(range, with: new)
    let temporary = FileManager.default.temporaryDirectory.appendingPathComponent("basalt-agx-\(UUID()).metalar")
    try bytes.write(to: temporary, options: .withoutOverwriting)
    defer { try? FileManager.default.removeItem(at: temporary) }
    let archiveDescriptor = MTLBinaryArchiveDescriptor()
    archiveDescriptor.url = temporary
    let binaryArchive = try device.makeBinaryArchive(descriptor: archiveDescriptor)
    let descriptor = try pipelineDescriptor(device, source)
    descriptor.binaryArchives = [binaryArchive]
    let pipeline = try device.makeComputePipelineState(
        descriptor: descriptor, options: .failOnBinaryArchiveMiss, reflection: nil)
    return try execute(device, pipeline: pipeline, workload: workload)
}

func runArguments(_ device: any MTLDevice, _ arguments: [String]) throws {
    switch arguments.first {
        case "--capture" where arguments.count == 3:
            try capture(device, source: arguments[1], output: arguments[2])
        case "--run" where arguments.count == 5:
            let output = try run(
                device, source: arguments[1], archive: arguments[2], original: arguments[3],
                replacement: arguments[4], workload: .literals())
            let words = output.withUnsafeBytes { raw in
                (0 ..< 4).map { String(format: "%08x", raw.loadUnaligned(fromByteOffset: $0 * 4, as: UInt32.self)) }
            }
            print("\(arguments[4])\tok\t\(words.joined(separator: "\t"))")
        case "--kernel" where arguments.count == 9:
            guard let scale = Float(arguments[7]) else { throw ProbeError("invalid scale") }
            let workload = try Workload(
                input: Data(contentsOf: URL(fileURLWithPath: arguments[5])),
                initial: Data(contentsOf: URL(fileURLWithPath: arguments[6])), scale: scale)
            let output = try run(
                device, source: arguments[1], archive: arguments[2], original: arguments[3],
                replacement: arguments[4], workload: workload)
            try output.write(to: URL(fileURLWithPath: arguments[8]), options: .withoutOverwriting)
            print("kernel\tok\t\(output.count / 4) outputs")
        default:
            throw ProbeError(
                "usage: --capture SOURCE NEW_ARCHIVE | --run SOURCE ARCHIVE OLD_HEX NEW_HEX | "
                    + "--kernel SOURCE ARCHIVE OLD_HEX NEW_HEX X.bin Y.bin SCALE NEW_OUTPUT.bin")
    }
}

do {
    guard let device = MTLCreateSystemDefaultDevice(), device.supportsFamily(.apple7),
        !device.supportsFamily(.apple9)
    else {
        throw ProbeError("this probe requires a pre-AGX3 Apple GPU")
    }
    try runArguments(device, Array(CommandLine.arguments.dropFirst()))
} catch {
    fputs("agx-word-probe: \(error)\n", stderr)
    exit(1)
}

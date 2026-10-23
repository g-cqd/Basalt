// Compile an owned axpy archive, or execute one fixed-length edit in a fresh process.
// swiftc -O -warnings-as-errors agx-word-probe.swift -o /tmp/agx-word-probe
// --capture SOURCE NEW_ARCHIVE | --run SOURCE ARCHIVE ORIGINAL_HEX REPLACEMENT_HEX
// No timing claim; never run multiple variants in one process (the pipeline cache masks later edits).
import Foundation
import Metal

struct ProbeError: Error, CustomStringConvertible {
    let description: String
    init(_ description: String) { self.description = description }
}

func hexBytes(_ text: String) throws -> Data {
    let characters = Array(text.utf8)
    guard !characters.isEmpty, characters.count <= 24, characters.count.isMultiple(of: 2) else {
        throw ProbeError("expected 1...12 bytes of hexadecimal")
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

func run(_ device: any MTLDevice, source: String, archive: String, original: String, replacement: String) throws {
    var bytes = try Data(contentsOf: URL(fileURLWithPath: archive))
    let old = try hexBytes(original)
    let new = try hexBytes(replacement)
    guard old.count == new.count, let range = bytes.range(of: old),
        bytes.range(of: old, in: range.upperBound ..< bytes.endIndex) == nil
    else { throw ProbeError("replacement must have the same length and original word must occur exactly once") }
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
    let input: [Float] = [0, 0, 0, 0]
    let initial: [Float] = [0, -0.5, 0.25, -100]
    var scale: Float = 0
    guard
        let x = input.withUnsafeBytes({ raw in
            raw.baseAddress.flatMap { device.makeBuffer(bytes: $0, length: raw.count) }
        }),
        let y = initial.withUnsafeBytes({ raw in
            raw.baseAddress.flatMap { device.makeBuffer(bytes: $0, length: raw.count) }
        }),
        let queue = device.makeCommandQueue(), let command = queue.makeCommandBuffer(),
        let encoder = command.makeComputeCommandEncoder()
    else { throw ProbeError("buffer/queue/encoder allocation failed") }
    encoder.setComputePipelineState(pipeline)
    encoder.setBuffer(x, offset: 0, index: 0)
    encoder.setBuffer(y, offset: 0, index: 1)
    encoder.setBytes(&scale, length: MemoryLayout<Float>.size, index: 2)
    let size = MTLSize(width: 4, height: 1, depth: 1)
    encoder.dispatchThreads(size, threadsPerThreadgroup: size)
    encoder.endEncoding()
    command.commit()
    command.waitUntilCompleted()
    guard command.status == .completed else {
        throw ProbeError("GPU command failed: \(String(describing: command.error))")
    }
    let outputs = (0 ..< 4)
        .map { index in
            String(format: "%08x", y.contents().load(fromByteOffset: index * 4, as: UInt32.self))
        }
    print("\(replacement)\tok\t\(outputs.joined(separator: "\t"))")
}

do {
    guard let device = MTLCreateSystemDefaultDevice() else { throw ProbeError("no Metal device") }
    let arguments = Array(CommandLine.arguments.dropFirst())
    switch arguments.first {
        case "--capture" where arguments.count == 3:
            try capture(device, source: arguments[1], output: arguments[2])
        case "--run" where arguments.count == 5:
            try run(
                device, source: arguments[1], archive: arguments[2], original: arguments[3], replacement: arguments[4])
        default:
            throw ProbeError("usage: --capture SOURCE NEW_ARCHIVE | --run SOURCE ARCHIVE ORIGINAL_HEX REPLACEMENT_HEX")
    }
} catch {
    fputs("agx-word-probe: \(error)\n", stderr)
    exit(1)
}

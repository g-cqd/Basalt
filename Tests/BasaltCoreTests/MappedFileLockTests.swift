import Darwin
import Foundation
import Testing

@testable import BasaltCore

/// The model file's mapping: shared and read-only, and lockable without a copy.
@Suite("Mapped model files and weight locking")
struct MappedFileLockTests {
    /// A temporary file of `count` bytes with a recognisable pattern, removed when the test ends.
    private static func file(bytes count: Int) throws -> URL {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("basalt-mapped-\(UUID().uuidString).bin")
        let data = Data((0 ..< count).map { UInt8(truncatingIfNeeded: $0 &* 31 &+ 7) })
        try data.write(to: url)
        return url
    }

    @Test func `the mapping reads the file's bytes, and an empty or missing file is reported`() throws {
        let url = try Self.file(bytes: 3 * 16_384 + 123)
        defer { try? FileManager.default.removeItem(at: url) }
        let file = try MappedFile(contentsOf: url)
        #expect(file.bytes == (try Data(contentsOf: url)))
        #expect(
            try file.slice(offset: 16_385, count: 4)
                == Data((16_385 ..< 16_389).map { UInt8(truncatingIfNeeded: $0 &* 31 &+ 7) }))

        let empty = FileManager.default.temporaryDirectory.appendingPathComponent("basalt-empty-\(UUID().uuidString)")
        try Data().write(to: empty)
        defer { try? FileManager.default.removeItem(at: empty) }
        #expect(try MappedFile(contentsOf: empty).byteCount == 0)

        #expect(throws: EngineError.unreadableFile(path: "/nonexistent/basalt.gguf", errno: ENOENT)) {
            try MappedFile(contentsOf: URL(fileURLWithPath: "/nonexistent/basalt.gguf"))
        }
    }

    /// Shared, not copy-on-write: what lets the GPU wire the file's own pages rather than private copies.
    @Test func `the mapping is shared and read-only`() throws {
        let url = try Self.file(bytes: 2 * 16_384)
        defer { try? FileManager.default.removeItem(at: url) }
        let file = try MappedFile(contentsOf: url)
        var address = unsafe file.bytes.withUnsafeBytes { mach_vm_address_t(UInt(bitPattern: $0.baseAddress)) }
        var size: mach_vm_size_t = 0
        var info = vm_region_extended_info_data_t()
        var count = mach_msg_type_number_t(
            MemoryLayout<vm_region_extended_info_data_t>.size / MemoryLayout<natural_t>.size)
        var object: mach_port_t = 0
        let result = withUnsafeMutablePointer(to: &info) { pointer in
            unsafe pointer.withMemoryRebound(to: Int32.self, capacity: Int(count)) { raw in
                unsafe mach_vm_region(
                    mach_task_self_, &address, &size, VM_REGION_EXTENDED_INFO, raw, &count, &object)
            }
        }
        #expect(result == KERN_SUCCESS)
        #expect(info.protection == VM_PROT_READ, "current protection \(info.protection)")
        #expect(Int32(info.share_mode) != SM_COW, "a copy-on-write mapping lets the GPU copy every page it wires")
    }

    @Test func `locking faults the whole file in, and unlocking releases it`() throws {
        let url = try Self.file(bytes: 64 * 16_384)
        defer { try? FileManager.default.removeItem(at: url) }
        let file = try MappedFile(contentsOf: url)
        try file.lockResident()
        #expect(file.residentBytes() == file.byteCount)
        file.unlockResident()
        // Locking twice and unlocking once is the kernel's business; locking again after unlocking must work.
        try file.lockResident()
        file.unlockResident()
    }

    @Test func `the weights' files are each listed once and locked together`() throws {
        let url = try Self.file(bytes: 4 * 16_384)
        defer { try? FileManager.default.removeItem(at: url) }
        let file = try MappedFile(contentsOf: url)
        let placements = try (0 ..< 3)
            .map { index in
                TensorPlacement(
                    descriptor: try TensorDescriptor(
                        name: "t\(index)", shape: try TensorShape([16, 1]), quantisation: .none(.float32),
                        dataOffset: index * 64),
                    file: file, baseOffset: 0)
            }
        let weights = ModelWeights(
            format: "test", sourcePath: url.path, architecture: try SyntheticWeights.llama().architecture,
            tokenizer: .absent, metadata: ModelMetadata([]), placements: placements)
        #expect(weights.mappedFiles.map(\.path) == [url.path])
        #expect(try weights.lockResident() == file.byteCount)
        #expect(file.residentBytes() == file.byteCount)
        file.unlockResident()
    }

    @Test func `a refused lock says what was wired against which limit`() {
        let error = EngineError.cannotLockMemory(
            path: "/m/Ornith.gguf", bytes: 6_640_000_000, errno: EAGAIN, wiredBytes: 9_070_000_000,
            wireLimitBytes: 13_060_000_000)
        let text = error.errorDescription ?? ""
        #expect(text.contains("Ornith.gguf") && text.contains("6.64 GB"))
        #expect(text.contains("9.07 GB is already wired against a limit of 13.06 GB"))
        #expect(text.contains("vm.user_wire_limit"))
    }
}

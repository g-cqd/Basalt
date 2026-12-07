import BasaltCore
import Darwin
import Foundation
import Metal
import Testing

@testable import BasaltMetal

/// A weight read on the GPU through the backend's own zero-copy wrap is the file's page, not a private copy.
///
/// Measured on an M3 before the mapping changed: with Foundation's copy-on-write mapping, one GPU read of a 1.07 GB
/// file left 1.07 GB of its pages flagged copied and anonymous, and Ornith-9B held about 6.6 GB of such copies while
/// the file's own pages were evicted. This holds the fix: `mincore` must find no copied or anonymous page after the GPU
/// has read every page, and the GPU must have read the right bytes.
@Suite("Weights wrapped from a mapped file stay the file's pages", .serialized)
struct MetalMappedWeightTests {
    @Test func `a GPU read of a wrapped weight copies no page`() throws {
        guard let backend = MetalFixtures.backend() else { return }
        let context = backend.context
        let page = Int(getpagesize())
        let pages = 256
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("basalt-gpu-mapped-\(UUID().uuidString).bin")
        try Data((0 ..< pages * page).map { UInt8(truncatingIfNeeded: $0 / page &+ $0) }).write(to: url)
        defer { try? FileManager.default.removeItem(at: url) }
        let file = try MappedFile(contentsOf: url)
        let weight = try file.slice(offset: 0, count: file.byteCount)

        // One word from every page, summed on the GPU and on the CPU.
        var expected: UInt32 = 0
        for index in 0 ..< pages {
            expected &+= unsafe weight.withUnsafeBytes { unsafe $0.load(fromByteOffset: index * page, as: UInt32.self) }
        }
        let library = try context.device.makeLibrary(
            source: "#include <metal_stdlib>\nusing namespace metal;\n"
                + "kernel void sum_pages(device const uint *w [[buffer(0)]], device atomic_uint *out [[buffer(1)]], "
                + "constant uint &stride [[buffer(2)]], uint i [[thread_position_in_grid]]) "
                + "{ atomic_fetch_add_explicit(out, w[i * stride], memory_order_relaxed); }",
            options: nil)
        let pipeline = try context.device.makeComputePipelineState(
            function: try #require(library.makeFunction(name: "sum_pages")))
        let out = try #require(context.device.makeBuffer(length: 4, options: .storageModeShared))
        var stride = UInt32(page / 4)
        let read: Void? = context.withDeviceBuffer(weight) { buffer, offset in
            #expect(offset == 0)
            let commands = context.queue.makeCommandBuffer()
            let encoder = commands?.makeComputeCommandEncoder()
            encoder?.setComputePipelineState(pipeline)
            encoder?.setBuffer(buffer, offset: 0, index: 0)
            encoder?.setBuffer(out, offset: 0, index: 1)
            unsafe encoder?.setBytes(&stride, length: 4, index: 2)
            encoder?
                .dispatchThreads(
                    MTLSize(width: pages, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
            encoder?.endEncoding()
            commands?.commit()
            commands?.waitUntilCompleted()
        }
        #expect(read != nil, "the backend refused to wrap the mapping")
        #expect(unsafe out.contents().load(as: UInt32.self) == expected, "the GPU read other bytes than the file's")

        var vector = [CChar](repeating: 0, count: pages)
        let queried = unsafe weight.withUnsafeBytes { raw in
            vector.withUnsafeMutableBufferPointer { unsafe mincore(raw.baseAddress, raw.count, $0.baseAddress) }
        }
        #expect(queried == 0)
        let copied = vector.filter { Int32(UInt8(bitPattern: $0)) & (MINCORE_COPIED | MINCORE_ANONYMOUS) != 0 }.count
        #expect(copied == 0, "\(copied) of \(pages) pages became private copies when the GPU read them")
    }
}

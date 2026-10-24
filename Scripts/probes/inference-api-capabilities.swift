// Standalone: xcrun swiftc -O -target arm64-apple-macos27.0 inference-api-capabilities.swift -o /tmp/inference-api-capabilities
// These are feature/creation probes, NOT execution, correctness or performance proofs.
import Foundation
import Metal

func capabilities() -> [String: Any] {
    var result: [String: Any] = [
        "os": ProcessInfo.processInfo.operatingSystemVersionString,
        "physical_memory_bytes": ProcessInfo.processInfo.physicalMemory,
        "scope": "feature/creation probes only; no execution correctness or performance claim"
    ]
    guard let device = MTLCreateSystemDefaultDevice() else {
        result["error"] = "no default Metal device"
        return result
    }
    result["device"] = device.name
    let families: [(String, MTLGPUFamily)] = [
        ("apple8", .apple8), ("apple9", .apple9), ("apple10", .apple10),
        ("metal3", .metal3), ("metal4", .metal4)
    ]
    for (name, family) in families { result[name] = device.supportsFamily(family) }
    result["metal4_queue_created"] = device.makeMTL4CommandQueue() != nil
    result["metal4_allocator_created"] = device.makeCommandAllocator() != nil
    do {
        let residency = try device.makeResidencySet(descriptor: MTLResidencySetDescriptor())
        result["residency_set_created"] = residency.allocationCount == 0
    } catch {
        result["residency_set_created"] = false
        result["residency_error"] = String(describing: error)
    }
    if let dimensions = MTLTensorExtents([16, 16]) {
        let descriptor = MTLTensorDescriptor()
        descriptor.dataType = .float32
        descriptor.dimensions = dimensions
        descriptor.usage = [.compute]
        do {
            let tensor = try device.makeTensor(descriptor: descriptor)
            result["tensor_created"] = tensor.dataType == .float32
        } catch {
            result["tensor_created"] = false
            result["tensor_error"] = String(describing: error)
        }
    } else {
        result["tensor_created"] = false
        result["tensor_error"] = "could not construct 16x16 extents"
    }
    return result
}

do {
    let data = try JSONSerialization.data(withJSONObject: capabilities(), options: [.prettyPrinted, .sortedKeys])
    print(String(decoding: data, as: UTF8.self))
} catch {
    FileHandle.standardError.write(Data("capability report failed: \(error)\n".utf8))
    exit(1)
}

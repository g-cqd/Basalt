import BasaltCore
import CBasaltANE
import CryptoKit
import Foundation

/// On-disk HWX binary cache for compiled ANE programs, strictly gated to architectures where
/// `basalt_ane_hwx_precompiled_supported()` verified live driver acceptance (e.g., Apple M2 Pro
/// `h14s` and Apple M3 `h15g`; automatically bypassed on Apple M1 `h13g` where `aned` refuses
/// precompiled loads with code 57 / stage 4).
///
/// Cache keys include:
/// - Target ANE architecture (`h14g` / `h15g`)
/// - Host OS build version (`ProcessInfo.operatingSystemVersionString`)
/// - SHA-256 of the MIL source text + weight blob (first/last slices + length + full digest)
@safe enum ANEHWXCache {
    static let cacheDirectory: URL = {
        let base =
            FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first
            ?? FileManager.default.temporaryDirectory
        return base.appendingPathComponent("dev.basalt.ane-hwx-cache", isDirectory: true)
    }()

    /// True iff this host architecture & OS build passed the live precompiled HWX driver probe.
    static var isSupportedOnHost: Bool {
        basalt_ane_hwx_precompiled_supported() != 0
    }

    /// Loads `program` from the HWX cache (or compiles once via `ANECCompile` and stores the HWX
    /// on disk) when precompiled loading is verified on this host; returns `nil` when unsupported
    /// or if compilation fails, allowing callers to fall back seamlessly to `_ANEInMemoryModel`.
    static func loadOrCompile(program: MILProgram) -> ANEModel? {
        guard isSupportedOnHost, let arch = ANEArchitecture.host() else { return nil }
        let key = cacheKey(arch: arch, program: program)
        let fileURL = cacheDirectory.appendingPathComponent("\(key).hwx")

        if let cached = try? Data(contentsOf: fileURL), cached.count >= 0xc000 {
            if let model = try? ANEModel(
                precompiledHWX: cached, inputs: program.inputs, outputs: program.outputs)
            {
                return model
            }
            // Corrupt or OS-invalidated cache entry: evict and recompile below.
            try? FileManager.default.removeItem(at: fileURL)
        }

        guard let hwx = compileMILToHWX(program: program) else { return nil }
        try? FileManager.default.createDirectory(
            at: cacheDirectory, withIntermediateDirectories: true)
        let tmpURL = cacheDirectory.appendingPathComponent("\(key).\(UUID().uuidString).tmp")
        if (try? hwx.write(to: tmpURL, options: .atomic)) != nil {
            _ = try? FileManager.default.replaceItemAt(fileURL, withItemAt: tmpURL)
        }
        return try? ANEModel(
            precompiledHWX: hwx, inputs: program.inputs, outputs: program.outputs)
    }

    private static func compileMILToHWX(program: MILProgram) -> Data? {
        var rawPtr: UnsafeMutablePointer<UInt8>?
        var rawLen = 0
        var err = [CChar](repeating: 0, count: 512)
        let status: Int32 = program.text.withCString { milPtr in
            unsafe program.weights.withUnsafeBytes { wBuf in
                unsafe basalt_ane_compile_mil_to_hwx(
                    milPtr, unsafe strlen(milPtr),
                    wBuf.baseAddress, wBuf.count,
                    &rawPtr, &rawLen,
                    &err, err.count)
            }
        }
        guard status == 0, let ptr = unsafe rawPtr, rawLen >= 0xc000 else {
            if let ptr = unsafe rawPtr { unsafe free(ptr) }
            return nil
        }
        let data = unsafe Data(bytes: ptr, count: rawLen)
        unsafe free(ptr)
        return data
    }

    private static func cacheKey(arch: ANEArchitecture, program: MILProgram) -> String {
        var hasher = SHA256()
        var archVal = arch.rawValue
        withUnsafeBytes(of: &archVal) { raw in unsafe hasher.update(bufferPointer: raw) }
        let osBuild = ProcessInfo.processInfo.operatingSystemVersionString
        hasher.update(data: Data(osBuild.utf8))
        hasher.update(data: Data(program.text.utf8))
        var wLen = program.weights.count
        withUnsafeBytes(of: &wLen) { raw in unsafe hasher.update(bufferPointer: raw) }
        hasher.update(data: program.weights)
        let digest = hasher.finalize()
        let hexChars = Array("0123456789abcdef")
        var out = String()
        out.reserveCapacity(64)
        for byte in digest {
            out.append(hexChars[Int(byte >> 4)])
            out.append(hexChars[Int(byte & 0x0f)])
        }
        return out
    }
}

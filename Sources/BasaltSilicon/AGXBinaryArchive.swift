public import Foundation
public import Metal

/// Apple GPU (`AGX2` / `AGX3`) binary-archive parser, disassembler, auditor, and checked
/// machine-code patcher for `MTLBinaryArchive` (`0xCBFEBABE` fat) and `metal-tt` thin (`0xFEEDFACF`)
/// GPU Mach-O images.
///
/// Enables Swift game engines and shader pipelines to:
/// - Inspect serialized `MTLBinaryArchive` slices for target GPU subtype (`applegpu_g13g`..`g19p`)
///   and ISA generation (`agx2` vs `agx3`).
/// - Audit compiled shaders for hardware raytracing (`0x5f`), 8×8 HMMA (`0xcf`), SIMD reductions,
///   shuffles, barriers, and scoreboard waits.
/// - Apply checked, byte-length-preserving AGX3 machine-code patches directly into `MTLBinaryArchive`
///   images and load them with `MTLPipelineOption.failOnBinaryArchiveMiss`.
public enum AGXBinaryArchive {
    /// One GPU Mach-O slice located inside a serialized `MTLBinaryArchive` or thin `metal-tt` output.
    public struct Slice: Sendable, Equatable {
        /// Mach-O `cpusubtype` (e.g. `0x142` M1, `0x1b2` M2 Pro, `0x113` M3, `0x1b3` A17 Pro, `0x1c3` M6).
        public let subtype: UInt32
        /// Toolchain architecture name when known (`applegpu_g15g`, etc.).
        public let architectureName: String?
        /// GPU instruction-set generation (`agx2` on M1/M2/A13–A16, `agx3` on M3–M6/A17–A20).
        public let isa: AGXISA
        /// Empirically verified machine-code equivalence class (`agx2-legacy`..`agx3-revD`).
        public let revision: AGXRevision
        /// Byte range of `__TEXT,__text` inside the original archive `Data`.
        public let textRange: Range<Int>
        /// Copy of the `__TEXT,__text` machine-code bytes.
        public let textBytes: [UInt8]
    }

    /// Summary of hardware instruction density extracted from an AGX3 (`g15+`) `__TEXT,__text` slice.
    public struct AGX3Audit: Sendable, Equatable {
        public let subtype: UInt32
        public let architectureName: String?
        public let textByteCount: Int
        public let hmmaCount: Int
        public let raytraceCount: Int
        public let simdCount: Int
        public let barrierCount: Int
        public let memoryWaitCount: Int
        public let nopCount: Int
    }

    /// One decoded AGX3 instruction with its byte offset inside `__TEXT,__text`.
    public struct DecodedEntry: Sendable, Equatable {
        public let offset: Int
        public let length: Int
        public let instruction: AGX3Instruction
    }

    /// Extracts every Apple GPU (`0x0100_0013`) Mach-O `__TEXT,__text` slice from `archiveData`.
    public static func slices(in archiveData: Data) -> [Slice] {
        var found: [Slice] = []
        let bytes = [UInt8](archiveData)
        var pos = 0
        while pos + 32 <= bytes.count {
            guard bytes[pos] == 0xcf, bytes[pos + 1] == 0xfa,
                bytes[pos + 2] == 0xed, bytes[pos + 3] == 0xfe
            else {
                pos += 4
                continue
            }
            let cputype = readU32(bytes, at: pos + 4)
            let subtype = readU32(bytes, at: pos + 8)
            let ncmds = Int(readU32(bytes, at: pos + 16))
            if cputype == 0x0100_0013,
                let range = extractTextRange(bytes: bytes, machoBase: pos, ncmds: ncmds),
                !range.isEmpty
            {
                found.append(
                    Slice(
                        subtype: subtype,
                        architectureName: AGXArchitecture.named(subtype: subtype)?.name,
                        isa: AGXISA(cpuSubtype: subtype),
                        revision: AGXRevision.classify(subtype: subtype),
                        textRange: range,
                        textBytes: Array(bytes[range])
                    ))
            }
            pos += 4
        }
        return found
    }

    /// Disassembles an AGX2 (M1/M2 `g13`/`g14`) `__TEXT,__text` slice using the full 161-descriptor table.
    public static func disassembleAGX2(_ textBytes: [UInt8]) -> [AGX2Item] {
        AGX2Decoder.decode(textBytes)
    }

    /// Audits an AGX2 (M1/M2) slice for ALU, memory, barrier, control-flow, and SIMD instruction density.
    public static func auditAGX2(_ slice: Slice) -> AGX2Audit {
        AGX2Decoder.audit(slice.textBytes, subtype: slice.subtype)
    }

    /// Scans raw serialized `MTLBinaryArchive` bytes and returns an `AGX2Audit` for every embedded
    /// AGX2 (`subtype & 0xf == 2`, Apple M1/M2) GPU Mach-O slice found.
    public static func auditAGX2Slices(in archiveData: Data) -> [AGX2Audit] {
        slices(in: archiveData)
            .filter { $0.isa == .agx2 }
            .map(auditAGX2)
    }

    /// Disassembles all recognised AGX3 instructions inside an AGX3 `__TEXT,__text` byte stream.
    public static func disassembleAGX3(
        _ textBytes: [UInt8],
        revision: AGXRevision = .agx3RevA
    ) -> [DecodedEntry] {
        var entries: [DecodedEntry] = []
        var i = 0
        while i + 2 <= textBytes.count {
            if let (inst, len) = AGX3Instruction.decode(textBytes, at: i, revision: revision) {
                entries.append(DecodedEntry(offset: i, length: len, instruction: inst))
                i += max(len, 2)
            } else {
                i += 2
            }
        }
        return entries
    }

    /// Audits an AGX3 slice for HMMA, hardware RT (`0x5f`), SIMD, barrier, and scoreboard wait density.
    public static func auditAGX3(_ slice: Slice) -> AGX3Audit {
        var hmma = 0
        var rt = 0
        var simd = 0
        var barriers = 0
        var waits = 0
        var nops = 0
        for entry in disassembleAGX3(slice.textBytes, revision: slice.revision) {
            switch entry.instruction {
                case .simdgroupMma, .simdgroupMmaRevCD: hmma += 1
                case .rayTrace: rt += 1
                case .simdReduce, .simdShuffle, .simdReduceRevC, .simdReduceRevD, .simdShuffleRevCD: simd += 1
                case .barrier, .barrierCompact: barriers += 1
                case .wait(let mask) where mask == 0x80 || mask == 0x04: waits += 1
                case .memoryWaitRevC, .memoryWaitRevD: waits += 1
                case .wait(let mask) where mask == 0x00: nops += 1
                case .nopRevD: nops += 1
                default: break
            }
        }
        return AGX3Audit(
            subtype: slice.subtype,
            architectureName: slice.architectureName,
            textByteCount: slice.textBytes.count,
            hmmaCount: hmma,
            raytraceCount: rt,
            simdCount: simd,
            barrierCount: barriers,
            memoryWaitCount: waits,
            nopCount: nops
        )
    }

    /// Scans raw serialized `MTLBinaryArchive` bytes and returns an `AGX3Audit` for every embedded
    /// AGX3 (`subtype & 0xf == 3`) GPU Mach-O slice found.
    public static func auditAGX3Slices(in archiveData: Data) -> [AGX3Audit] {
        slices(in: archiveData)
            .filter { $0.isa == .agx3 }
            .map(auditAGX3)
    }

    /// Applies a checked, equal-length AGX3 instruction replacement inside every AGX3 `__TEXT,__text`
    /// slice of `archiveData`, returning the patched archive and total replacements made.
    ///
    /// Both `original` and `replacement` must encode to the exact same byte length (preserving
    /// branch offsets and Mach-O section sizes).
    public static func patchAGX3(
        archiveData: Data,
        replacing original: AGX3Instruction,
        with replacement: AGX3Instruction
    ) throws(SiliconError) -> (data: Data, replacements: Int) {
        let oldBytes = original.encode()
        let newBytes = replacement.encode()
        guard oldBytes.count == newBytes.count, !oldBytes.isEmpty else {
            throw .invalidShape(
                "AGX3 patch requires identical instruction length (\(oldBytes.count) vs \(newBytes.count))"
            )
        }
        var mutable = [UInt8](archiveData)
        var count = 0
        for slice in slices(in: archiveData) where slice.isa == .agx3 {
            for entry in disassembleAGX3(slice.textBytes) where entry.instruction == original {
                let absStart = slice.textRange.lowerBound + entry.offset
                mutable.replaceSubrange(absStart ..< (absStart + newBytes.count), with: newBytes)
                count += 1
            }
        }
        return (Data(mutable), count)
    }

    /// Loads or compiles a Metal compute pipeline through a persistent `MTLBinaryArchive`,
    /// mirroring the archive-first cache pattern used by high-pipeline-count game engines.
    public static func makeCachedComputePipeline(
        device: any MTLDevice,
        function: any MTLFunction,
        archive: any MTLBinaryArchive
    ) throws -> any MTLComputePipelineState {
        let descriptor = MTLComputePipelineDescriptor()
        descriptor.computeFunction = function
        descriptor.binaryArchives = [archive]
        if let hit = try? unsafe device.makeComputePipelineState(
            descriptor: descriptor, options: .failOnBinaryArchiveMiss, reflection: nil)
        {
            return hit
        }
        try archive.addComputePipelineFunctions(descriptor: descriptor)
        return try unsafe device.makeComputePipelineState(
            descriptor: descriptor, options: [], reflection: nil)
    }

    private static func extractTextRange(
        bytes: [UInt8], machoBase: Int, ncmds: Int
    ) -> Range<Int>? {
        var off = machoBase + 32
        for _ in 0 ..< ncmds {
            guard off + 8 <= bytes.count else { break }
            let cmd = readU32(bytes, at: off)
            let cmdSize = Int(readU32(bytes, at: off + 4))
            guard cmdSize >= 8, off + cmdSize <= bytes.count else { break }
            if cmd == 0x19, off + 72 <= bytes.count {
                let nsects = Int(readU32(bytes, at: off + 64))
                var sectOff = off + 72
                for _ in 0 ..< nsects {
                    guard sectOff + 80 <= off + cmdSize else { break }
                    let sectName = readASCII(bytes, at: sectOff, maxLen: 16)
                    let segName = readASCII(bytes, at: sectOff + 16, maxLen: 16)
                    if segName == "__TEXT", sectName == "__text" {
                        let size = Int(readU64(bytes, at: sectOff + 40))
                        let fileOff = Int(readU32(bytes, at: sectOff + 48))
                        let start = machoBase + fileOff
                        let end = start + size
                        if start >= 0, end <= bytes.count, size > 0 {
                            return start ..< end
                        }
                    }
                    sectOff += 80
                }
            }
            off += cmdSize
        }
        return nil
    }

    // @dl:accept -- standalone BasaltSilicon little-endian Mach-O header reader without depending on BasaltCore
    private static func readU32(_ bytes: [UInt8], at off: Int) -> UInt32 {
        UInt32(bytes[off])
            | (UInt32(bytes[off + 1]) << 8)
            | (UInt32(bytes[off + 2]) << 16)
            | (UInt32(bytes[off + 3]) << 24)
    }

    private static func readU64(_ bytes: [UInt8], at off: Int) -> UInt64 {
        UInt64(readU32(bytes, at: off)) | (UInt64(readU32(bytes, at: off + 4)) << 32)
    }

    private static func readASCII(_ bytes: [UInt8], at off: Int, maxLen: Int) -> String {
        var out = ""
        for k in 0 ..< maxLen {
            let b = bytes[off + k]
            if b == 0 { break }
            out.append(Character(UnicodeScalar(b)))
        }
        return out
    }
}

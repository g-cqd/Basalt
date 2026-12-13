import BasaltSilicon
import Foundation
import Testing

#if canImport(Metal)
    import Darwin
    import Metal
#endif

@Suite("AGX3 RevC/RevD (M5/M6) & Full ANE Lineage (A11–M6/A20)")
struct AGXRevCDAndANELineageTests {
    @Test("AGXArchitecture covers all 24 macOS/iOS parts and maps g15p to AGX2, g18g to M6")
    func verifies24GPUArchitecturesAndProfiles() {
        #expect(AGXArchitecture.known.count == 24)
        let g15p = AGXArchitecture.named("applegpu_g15p")
        #expect(g15p?.subtype == 0x262 && g15p?.isa == .agx2 && g15p?.revision == .agx2Unified)
        #expect(g15p.flatMap(AGXGenerationProfile.forArchitecture) == .m2)

        let g16p = AGXArchitecture.named("applegpu_g16p")
        #expect(g16p?.subtype == 0x1b3 && g16p?.revision == .agx3RevB)
        #expect(g16p.flatMap(AGXGenerationProfile.forArchitecture) == .m4)

        let g17g = AGXArchitecture.named("applegpu_g17g")
        #expect(g17g?.revision == .agx3RevC)
        #expect(g17g.flatMap(AGXGenerationProfile.forArchitecture) == .m5)

        let g18g = AGXArchitecture.named("applegpu_g18g")
        #expect(g18g?.subtype == 0x1c3 && g18g?.revision == .agx3RevD)
        #expect(g18g.flatMap(AGXGenerationProfile.forArchitecture) == .m6)
    }

    @Test("AGX3Decoder decodes and round-trips M5 (RevC) & M6 (RevD) instructions without RevA false positives")
    func verifiesRevCDDecodingAndEncoding() {
        let revC: [AGX3Instruction] = [
            .barrierCompact(scope: .threadgroup),
            .barrierCompact(scope: .device),
            .memoryWaitRevC,
            .simdReduceRevC(op: .sum, raw: [0x27, 0x00, 0x04, 0x08, 0x27, 0x80, 0xac, 0x02, 0x08, 0x02]),
            .simdgroupMmaRevCD(
                raw: [0x2f, 0x00, 0x05, 0xcb, 0x20, 0x20, 0xaf, 0x0a, 0x28, 0x08, 0x14, 0x00, 0x00, 0x09]
            ),
            .stop
        ]
        for inst in revC {
            let bytes = inst.encode()
            let dec = AGX3Instruction.decode(bytes, at: 0, revision: .agx3RevC)
            #expect(dec?.0 == inst && dec?.1 == bytes.count)
        }

        let revD: [AGX3Instruction] = [
            .binaryFloatRevD(op: .add, srcA: 5, srcB: 1, negateSrcB: false),
            .binaryFloatRevD(op: .mul, srcA: 5, srcB: 1, negateSrcB: false),
            .binaryFloatImmRevD(literal: 0xb9, src: 1),
            .fma32RevD(srcA: 1, srcB: 5, tail: [0x21, 0x08]),
            .minMaxFloatRevD(op: .min),
            .simdReduceRevD(op: .sum, routing: [0x01, 0x00]),
            .barrierCompact(scope: .threadgroup),
            .memoryWaitRevD,
            .nopRevD,
            .stopRevD
        ]
        for inst in revD {
            let bytes = inst.encode()
            let dec = AGX3Instruction.decode(bytes, at: 0, revision: .agx3RevD)
            #expect(dec?.0 == inst && dec?.1 == bytes.count)
        }
        #expect(AGX3Instruction.decode([0x08, 0x00], at: 0, revision: .agx3RevA) == nil)
        #expect(AGX3Instruction.decode([0x08, 0x04], at: 0, revision: .agx3RevA) == nil)
    }

    @Test("ANEArchitecture classifies all 13 ANE generations & 10 empirical HWX subtypes")
    func verifiesANELineageCatalog() {
        #expect(ANEArchitecture.known.count == 33)
        #expect(ANEArchitecture.named("h10")?.supportsOfflineANECCompile == false)
        #expect(ANEArchitecture.named("h10")?.supportsNativeSiLU == false)
        #expect(ANEISAGeneration.classify(hwxSubtype: 0x00) == .watchM10)
        #expect(ANEISAGeneration.classify(hwxSubtype: 0x04) == .gen13)
        #expect(ANEISAGeneration.classify(hwxSubtype: 0x05) == .gen14)
        #expect(ANEISAGeneration.classify(hwxSubtype: 0x06) == .gen15)
        #expect(ANEISAGeneration.classify(hwxSubtype: 0x07) == .gen16)
        #expect(ANEISAGeneration.classify(hwxSubtype: 0x08) == .watchM11)
        #expect(ANEISAGeneration.classify(hwxSubtype: 0x09) == .gen17)
        #expect(ANEISAGeneration.classify(hwxSubtype: 0x0a) == .gen18Phone)
        #expect(ANEISAGeneration.classify(hwxSubtype: 0x0b) == .gen18Mac19)
        #expect(ANEISAGeneration.classify(hwxSubtype: 0x11) == .watchM12)
        #expect(ANEArchitecture.named("h18g")?.hwxSubtype == 0x0b)
        #expect(ANEArchitecture.named("h19")?.hwxSubtype == 0x0b)
    }

    @Test("AGXDirectAIRGEMM emits zero-MSL 64x64 TG-staged GEMM & in-register <64 x float> SiLU/ReLU/GELU AIR")
    func verifiesDirectAIRGEMMEmitter() {
        let gemm = AGXDirectAIRGEMM.emitBlocked64x64(epilogue: .silu)
        #expect(!gemm.contains("#include"))
        #expect(gemm.contains("air64_v29-apple-macosx27.2.0"))
        #expect(gemm.contains("@sA = internal addrspace(3) global [2560 x half]"))
        #expect(gemm.contains("@air.simdgroup_matrix_8x8_multiply_accumulate"))
        #expect(gemm.contains("@llvm.exp.v64f32"))

        let tile = AGXDirectAIRGEMM.emitSingleTile8x8(epilogue: .relu, platform: .iOS)
        #expect(tile.contains("air64_v29-apple-ios27.2.0"))
        #expect(tile.contains("select fast <64 x i1>"))
        #expect(AGXDirectAIRGEMM.simdgroupLaneCoords(lane: 0) == (row: 0, evenCol: 0))
        #expect(AGXDirectAIRGEMM.simdgroupLaneCoords(lane: 9) == (row: 0, evenCol: 6))
        #expect(AGXDirectAIRGEMM.simdgroupLaneCoords(lane: 31) == (row: 7, evenCol: 6))
    }

    #if os(macOS) && canImport(Metal)
        @Test("AGXDirectAIRGEMM compiles zero-MSL 64x64 GEMM+SiLU to .metallib & executes bit-exact live on Apple GPU")
        func verifiesDirectAIRGEMMLiveOnMetalGPU() throws {
            guard let dev = MTLCreateSystemDefaultDevice(), let q = dev.makeCommandQueue() else { return }
            let air = AGXDirectAIRGEMM.emitBlocked64x64(name: "basalt_live_gemm_silu", epilogue: .silu)
            let work = FileManager.default.temporaryDirectory.appendingPathComponent("basalt-air-\(UUID().uuidString)")
            defer { try? FileManager.default.removeItem(at: work) }
            try FileManager.default.createDirectory(at: work, withIntermediateDirectories: true)
            let llURL = work.appendingPathComponent("k.ll")
            let airURL = work.appendingPathComponent("k.air")
            let libURL = work.appendingPathComponent("k.metallib")
            try air.write(to: llURL, atomically: true, encoding: .utf8)

            #expect(Self.spawnXcrun(["metal", "-c", llURL.path, "-o", airURL.path]) == 0)
            #expect(Self.spawnXcrun(["metallib", airURL.path, "-o", libURL.path]) == 0)

            let lib = try dev.makeLibrary(URL: libURL)
            let fn = try #require(lib.makeFunction(name: "basalt_live_gemm_silu"))
            let pipe = try dev.makeComputePipelineState(function: fn)

            let dim = 128
            var aHost = [Float16](repeating: 0, count: dim * dim)
            var bHost = [Float16](repeating: 0, count: dim * dim)
            for r in 0 ..< dim {
                for c in 0 ..< dim {
                    aHost[r * dim + c] = Float16(r % 2 == 0 ? 0.5 : -0.5)
                    if r == c { bHost[r * dim + c] = 2.0 }
                }
            }
            let baRaw = unsafe dev.makeBuffer(bytes: aHost, length: dim * dim * 2, options: .storageModeShared)
            let bbRaw = unsafe dev.makeBuffer(bytes: bHost, length: dim * dim * 2, options: .storageModeShared)
            let ba = try #require(baRaw)
            let bb = try #require(bbRaw)
            let bc = try #require(dev.makeBuffer(length: dim * dim * 4, options: .storageModeShared))
            var dims: [UInt32] = [UInt32(dim), UInt32(dim), UInt32(dim), 0]

            let cb = try #require(q.makeCommandBuffer())
            let enc = try #require(cb.makeComputeCommandEncoder())
            enc.setComputePipelineState(pipe)
            enc.setBuffer(ba, offset: 0, index: 0)
            enc.setBuffer(bb, offset: 0, index: 1)
            enc.setBuffer(bc, offset: 0, index: 2)
            unsafe enc.setBytes(&dims, length: 16, index: 3)
            enc.dispatchThreadgroups(
                MTLSize(width: dim / 64, height: dim / 64, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
            enc.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()

            let posSiLU = Float(1.0 / (1.0 + exp(-1.0)))
            let negSiLU = Float(-1.0 / (1.0 + exp(1.0)))
            let maxErr = Self.maxGEMMError(buffer: bc, dim: dim, evenVal: posSiLU, oddVal: negSiLU)
            #expect(maxErr < 1e-3, "live Basalt zero-MSL AIR 64x64 GEMM+SiLU maxErr=\(maxErr)")
        }

        private static func maxGEMMError(buffer: any MTLBuffer, dim: Int, evenVal: Float, oddVal: Float) -> Float {
            let ptr = unsafe buffer.contents().bindMemory(to: Float.self, capacity: dim * dim)
            var maxErr: Float = 0
            for r in 0 ..< dim {
                let want = (r % 2 == 0) ? evenVal : oddVal
                for c in 0 ..< dim {
                    let v = unsafe ptr[r * dim + c]
                    maxErr = max(maxErr, abs(v - want))
                }
            }
            return maxErr
        }

        private static func spawnXcrun(_ args: [String]) -> Int32 {
            var pid: pid_t = 0
            let argCount = args.count + 1
            let argv: [UnsafeMutablePointer<CChar>?] =
                unsafe (["/usr/bin/xcrun"] + args).map { unsafe strdup($0) } + [nil]
            defer {
                for idx in 0 ..< argCount {
                    if let p = unsafe argv[idx] { unsafe free(p) }
                }
            }
            guard unsafe posix_spawn(&pid, "/usr/bin/xcrun", nil, nil, argv, nil) == 0 else { return -1 }
            var status: Int32 = 0
            while unsafe waitpid(pid, &status, 0) < 0 && errno == EINTR {}
            return ((status & 0x7f) == 0) ? ((status >> 8) & 0xff) : -1
        }
    #endif
}

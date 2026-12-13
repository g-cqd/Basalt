import BasaltSilicon
import Testing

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
    }
}

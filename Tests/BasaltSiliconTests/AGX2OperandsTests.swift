import BasaltSilicon
import Testing

@Suite("AGX2 Operands (dougallj/applegpu) and M1-M5 Generation Profiles")
struct AGX2OperandsTests {
    @Test("AGX2Operands decodes applegpu special registers, float8 immediates, wait groups, and M1-M5 profiles")
    func agx2OperandsAndProfiles() {
        #expect(AGX2FloatImmediate.decode(0x00) == 0.0)
        #expect(AGX2FloatImmediate.decode(0x30) == 1.0)
        #expect(AGX2FloatImmediate.decode(0x38) == 1.5)
        #expect(AGX2FloatImmediate.decode(0x40) == 2.0)
        #expect(AGX2FloatImmediate.decode(0x48) == 3.0)
        #expect(AGX2FloatImmediate.decode(0xB0) == -1.0)
        #expect(AGX2FloatImmediate.encode(1.5) == 0x38)
        #expect(AGX2FloatImmediate.encode(-1.0) == 0xB0)
        #expect(AGX2FloatImmediate.encode(100.0) == nil)

        // get_sr reading SR 80 (thread_position_in_grid.x = 0x50)
        let getSRWord: UInt128 = 0b111_0010 | (UInt128(0x10) << 16) | (UInt128(0x01) << 26)
        let srDetail = AGX2Decoder.operandDetail(mnemonic: "get_sr", word: getSRWord, length: 4)
        #expect(srDetail == .getSpecialRegister(rawIndex: 80, known: .threadPositionInGridX))
        #expect(AGX2SpecialRegister.threadPositionInGridX.mslName == "thread_position_in_grid.x")

        let waitWord: UInt128 = 0x0138
        #expect(
            AGX2Decoder.operandDetail(mnemonic: "wait", word: waitWord, length: 2)
                == .scoreboardWait(group: 1))

        let g13 = AGXArchitecture.named(subtype: 0x142)
        let g14 = AGXArchitecture.named(subtype: 0x1b2)
        let g15 = AGXArchitecture.named(subtype: 0x113)
        let g17 = AGXArchitecture.named(subtype: 0x163)
        #expect(g13.flatMap(AGXGenerationProfile.forArchitecture) == .m1)
        #expect(g14.flatMap(AGXGenerationProfile.forArchitecture) == .m2)
        #expect(g15.flatMap(AGXGenerationProfile.forArchitecture) == .m3)
        #expect(g17.flatMap(AGXGenerationProfile.forArchitecture) == .m5)
        #expect(AGXGenerationProfile.m2.binaryIdenticalToM1)
        #expect(!AGXGenerationProfile.m3.binaryIdenticalToM1)
        #expect(AGXGenerationProfile.m3.hasHardwareRaytracing)
        #expect(AGXGenerationProfile.m5.hasNeuralAccelerator)
    }
}

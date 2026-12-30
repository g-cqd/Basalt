#if canImport(CoreML) && canImport(CoreVideo) && canImport(IOSurface) && canImport(Metal)
    internal import CoreML
    public import Foundation
    public import Metal

    extension CoreMLProgramBuilder {
        /// Writes a 100% public CoreML Spec v9 (`CoreML8` / `ios18`) **Direct INT4** 1×1 convolution
        /// `.mlpackage` (`constexpr_blockwise_shift_scale`, per-`cout` `[outC, 1, 1, 1]` FP16 scales,
        /// zero palettized LUTs) with `S_pad >= 4` width-axis layout.
        ///
        /// - Returns: Total byte size of the emitted `weight.bin` (`MILBlob v2`) for compression assertions.
        @discardableResult
        public static func writeInt4Conv1x1Package(
            at packageURL: URL,
            spec: ConvSpec,
            weightsFP32: [Float]
        ) throws(CoreMLANEError) -> Int {
            let quantized = try CoreMLInt4Quantizer.quantizePerChannelInt4(
                weightsFP32: weightsFP32,
                outChannels: spec.outChannels,
                inChannels: spec.inChannels)
            var scaleData = Data(count: quantized.scalesFP16.count * 2)
            for (i, bits) in quantized.scalesFP16.enumerated() {
                scaleData[i * 2] = UInt8(bits & 0xFF)
                scaleData[i * 2 + 1] = UInt8(bits >> 8)
            }
            let (blobBytes, offsets) = CoreMLSpecV7Encoder.packTypedMILBlobV2(entries: [
                (dtype: CoreMLInt4Quantizer.blobDataTypeInt4, bytes: Data(quantized.packedInt4)),
                (dtype: CoreMLInt4Quantizer.blobDataTypeFP16, bytes: scaleData)
            ])
            let modelData = CoreMLSpecV7Encoder.encodeInt4Conv1x1Model(
                inChannels: spec.inChannels,
                outChannels: spec.outChannels,
                sequence: spec.paddedSequence,
                quantizedOffset: offsets[0],
                scaleOffset: offsets[1])

            let fm = FileManager.default
            let dataDir =
                packageURL
                .appendingPathComponent("Data", isDirectory: true)
                .appendingPathComponent("com.apple.CoreML", isDirectory: true)
            let weightsDir = dataDir.appendingPathComponent("weights", isDirectory: true)
            do {
                if fm.fileExists(atPath: packageURL.path) { try fm.removeItem(at: packageURL) }
                try fm.createDirectory(at: weightsDir, withIntermediateDirectories: true)
                try modelData.write(to: dataDir.appendingPathComponent("model.mlmodel"), options: .atomic)
                try blobBytes.write(to: weightsDir.appendingPathComponent("weight.bin"), options: .atomic)
                try Data(CoreMLSpecV7Encoder.manifestJSON().utf8)
                    .write(
                        to: packageURL.appendingPathComponent("Manifest.json"), options: .atomic)
            } catch {
                throw .cacheDirectoryUnavailable("failed writing Direct INT4 .mlpackage: \(error.localizedDescription)")
            }
            return blobBytes.count
        }

        /// Compiles a Direct INT4 1×1 convolution `.mlpackage` via public `MLModel.compileModel(at:)`,
        /// stores it atomically in `CoreMLModelCache`, verifies `MLComputePlan` ANE support, and validates
        /// live zero-copy `CoreMLZeroCopySurface` prediction against `canary.reference` (`maxRelativeL2`
        /// defaults to `0.08` for 4-bit symmetric quantization).
        public static func compileAndCacheInt4Conv(
            packageURL: URL,
            spec: ConvSpec,
            cacheKey: String,
            cache: CoreMLModelCache,
            device: any MTLDevice,
            canary: (input: [Float], reference: [Float], maxRelativeL2: Double)
        ) async throws(CoreMLANEError) -> (compiledURL: URL, report: AdmissionReport) {
            try await compileAndCache(
                packageURL: packageURL,
                spec: spec,
                cacheKey: cacheKey,
                cache: cache,
                device: device,
                canary: canary)
        }
    }
#endif

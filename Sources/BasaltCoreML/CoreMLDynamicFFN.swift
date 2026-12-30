#if canImport(CoreML) && canImport(CoreVideo) && canImport(IOSurface) && canImport(Metal)
    internal import CoreML
    internal import Foundation
    public import Metal

    /// 100% public, SIP-safe, App-Store-safe dynamic ANE FFN co-processor executor uniting
    /// `CoreMLZeroCopySurface`, `CoreMLComputePlanGate`, `CoreMLModelCache`, and `CoreMLANECoProcessor`.
    ///
    /// Enforces ANE's width-axis `[1, hidden, 1, S_pad]` FP16 layout (`S_pad >= 4`, multiple of `4`),
    /// 32-channel aligned ANE intermediate partitioning, zero-copy `CVPixelBuffer ↔ MLMultiArray ↔ MTLBuffer`
    /// surfaces, 1-token SwiGLU numerical canary verification, and deterministic SHA-256 `.mlmodelc` cache keys.
    public final class CoreMLDynamicFFN: Sendable {
        /// Configuration for a single dynamic ANE FFN co-processor stage.
        public struct Config: Sendable, Equatable {
            public let hiddenDimension: Int
            public let intermediateDimension: Int
            public let sequenceLength: Int
            public let aneShare: Double
            public let maximumCanaryL2: Float

            /// Spatial width padded to `>= 4` and a multiple of `4` (avoids M5 / macOS 27 IOKit `0xe00002c2`).
            public var paddedSequenceLength: Int {
                let floored = Swift.max(CoreMLZeroCopySurface.minimumDecodeWidth, sequenceLength)
                return ((floored + 3) / 4) * 4
            }

            /// ANE intermediate channel count rounded up to a 32-channel ANE tile boundary and clamped
            /// cleanly to `0 ... intermediateDimension`.
            public var aneChannels: Int {
                guard intermediateDimension > 0, aneShare.isFinite, aneShare > 0.0 else { return 0 }
                let clampedShare = Swift.max(0.0, Swift.min(1.0, aneShare))
                let rawFloat = Double(intermediateDimension) * clampedShare
                let raw =
                    rawFloat.isFinite
                    ? Int(Swift.max(0.0, Swift.min(Double(intermediateDimension), rawFloat)))
                    : 0
                guard raw > 0 else { return 0 }
                let aligned = ((raw + 31) / 32) * 32
                return Swift.min(intermediateDimension, Swift.max(0, aligned))
            }

            /// Remaining intermediate channels executed on the AGX Metal GPU.
            public var gpuChannels: Int {
                Swift.max(0, intermediateDimension - aneChannels)
            }

            public init(
                hiddenDimension: Int,
                intermediateDimension: Int,
                sequenceLength: Int,
                aneShare: Double,
                maximumCanaryL2: Float = 0.02
            ) {
                self.hiddenDimension = hiddenDimension
                self.intermediateDimension = intermediateDimension
                self.sequenceLength = sequenceLength
                self.aneShare = aneShare
                self.maximumCanaryL2 = maximumCanaryL2
            }
        }

        /// Paired zero-copy `CoreMLZeroCopySurface` buffers (`[1, hidden, 1, S_pad]` FP16) sharing
        /// physical `IOSurface` pages between Metal and Core ML ANE.
        public struct ZeroCopyBuffers: Sendable {
            public let input: CoreMLZeroCopySurface
            public let output: CoreMLZeroCopySurface
        }

        public let config: Config
        public let coProcessor: CoreMLANECoProcessor

        public init(
            config: Config,
            coProcessor: CoreMLANECoProcessor = CoreMLANECoProcessor()
        ) throws(CoreMLANEError) {
            guard config.hiddenDimension >= 1,
                config.intermediateDimension >= 1,
                config.sequenceLength >= 1
            else {
                throw .invalidShape(channels: config.hiddenDimension, sequence: config.sequenceLength)
            }
            self.config = config
            self.coProcessor = coProcessor
        }

        /// Allocates zero-copy input & output `CoreMLZeroCopySurface` buffers on `device` sized to
        /// `[1, hiddenDimension, 1, paddedSequenceLength]` FP16 (64-byte row aligned).
        public func makeZeroCopyBuffers(device: any MTLDevice) throws(CoreMLANEError) -> ZeroCopyBuffers {
            let sPad = config.paddedSequenceLength
            let input = try CoreMLZeroCopySurface(
                channels: config.hiddenDimension, sequence: sPad, device: device)
            let output = try CoreMLZeroCopySurface(
                channels: config.hiddenDimension, sequence: sPad, device: device)
            return ZeroCopyBuffers(input: input, output: output)
        }

        /// Packs row-major `[sequenceLength, hiddenDimension]` FP32 activations into `[1, hidden, 1, S_pad]`
        /// channel-major FP16 inside `surface` (zero-filling padding columns `sequenceLength ..< S_pad`).
        public func packRowMajorInput(
            _ rowMajorFP32: [Float],
            into surface: CoreMLZeroCopySurface
        ) throws(CoreMLANEError) {
            let hidden = config.hiddenDimension
            let seq = config.sequenceLength
            let sPad = config.paddedSequenceLength
            guard rowMajorFP32.count == seq * hidden,
                surface.channels == hidden,
                surface.sequence == sPad
            else {
                throw .invalidShape(channels: hidden, sequence: seq)
            }
            var channelMajor = [UInt16](repeating: 0, count: hidden * sPad)
            for s in 0 ..< seq {
                let rowBase = s * hidden
                for c in 0 ..< hidden {
                    channelMajor[c * sPad + s] = Float16(rowMajorFP32[rowBase + c]).bitPattern
                }
            }
            try surface.writeChannelMajorFP16(channelMajor)
        }

        /// Unpacks `[1, hidden, 1, S_pad]` channel-major FP16 from `surface` back to row-major
        /// `[sequenceLength, hiddenDimension]` FP32, dropping padding columns `sequenceLength ..< S_pad`.
        public func unpackRowMajorOutput(
            from surface: CoreMLZeroCopySurface
        ) throws(CoreMLANEError) -> [Float] {
            let hidden = config.hiddenDimension
            let seq = config.sequenceLength
            let sPad = config.paddedSequenceLength
            guard surface.channels == hidden, surface.sequence == sPad else {
                throw .invalidShape(channels: surface.channels, sequence: surface.sequence)
            }
            let channelMajor = try surface.readChannelMajorFP16()
            var rowMajor = [Float](repeating: 0, count: seq * hidden)
            for s in 0 ..< seq {
                let rowBase = s * hidden
                for c in 0 ..< hidden {
                    rowMajor[rowBase + c] = Float(Float16(bitPattern: channelMajor[c * sPad + s]))
                }
            }
            return rowMajor
        }

        /// Deterministic SHA-256 cache key binding chip identifier, OS build, model digest, layer index,
        /// dimensions, `S_pad`, and `aneChannels` for persistent `.mlmodelc` reuse in `CoreMLModelCache`.
        public func cacheKey(modelDigest: String, layerIndex: Int) -> String {
            let tag =
                "dynffn-L\(layerIndex)-h\(config.hiddenDimension)"
                + "-f\(config.intermediateDimension)-a\(config.aneChannels)-s\(config.paddedSequenceLength)"
            return CoreMLModelCache.cacheKey(
                modelDigest: modelDigest,
                graphTag: tag,
                chipIdentifier: coProcessor.chipIdentifier)
        }

        /// Pure FP32 SwiGLU reference oracle for 1-token / microbatch numerical canary verification:
        /// `Y = (silu(X @ W_gate^T) * (X @ W_up^T)) @ W_down^T`
        /// - `input`: row-major `[S, hidden]`
        /// - `gateWeights`: row-major `[aneC, hidden]`
        /// - `upWeights`: row-major `[aneC, hidden]`
        /// - `downWeights`: row-major `[hidden, aneC]`
        /// - Returns: row-major `[S, hidden]`.
        public func evaluateReferenceSwiGLU(
            input: [Float],
            gateWeights: [Float],
            upWeights: [Float],
            downWeights: [Float]
        ) throws(CoreMLANEError) -> [Float] {
            let hidden = config.hiddenDimension
            let seq = config.sequenceLength
            let aneC = config.aneChannels
            guard input.count == seq * hidden,
                gateWeights.count == aneC * hidden,
                upWeights.count == aneC * hidden,
                downWeights.count == hidden * aneC
            else {
                throw .invalidShape(channels: aneC, sequence: seq)
            }
            guard aneC > 0 else { return [Float](repeating: 0, count: seq * hidden) }

            var out = [Float](repeating: 0, count: seq * hidden)
            var gated = [Float](repeating: 0, count: aneC)
            for s in 0 ..< seq {
                let inBase = s * hidden
                for c in 0 ..< aneC {
                    let wBase = c * hidden
                    var gAcc: Float = 0
                    var uAcc: Float = 0
                    for h in 0 ..< hidden {
                        let xv = input[inBase + h]
                        gAcc += xv * gateWeights[wBase + h]
                        uAcc += xv * upWeights[wBase + h]
                    }
                    let silu = gAcc / (1.0 + Foundation.exp(-gAcc))
                    gated[c] = silu * uAcc
                }
                let outBase = s * hidden
                for h in 0 ..< hidden {
                    let dBase = h * aneC
                    var acc: Float = 0
                    for c in 0 ..< aneC { acc += gated[c] * downWeights[dBase + c] }
                    out[outBase + h] = acc
                }
            }
            return out
        }

        /// Verifies ANE FFN output against the FP32 SwiGLU reference via `CoreMLComputePlanGate.verifyCanary`,
        /// rejecting NaN/Inf or relative L2 error above `config.maximumCanaryL2` (default `0.02`).
        public func verifyCanary(
            aneOutput: [Float],
            referenceOutput: [Float]
        ) throws(CoreMLANEError) -> CoreMLComputePlanGate.CanaryReport {
            try CoreMLComputePlanGate.verifyCanary(
                observed: aneOutput,
                reference: referenceOutput,
                tolerance: Double(config.maximumCanaryL2))
        }
    }
#endif

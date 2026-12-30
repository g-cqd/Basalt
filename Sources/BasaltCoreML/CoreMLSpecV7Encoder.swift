#if canImport(CoreML) && canImport(CoreVideo) && canImport(IOSurface) && canImport(Metal)
    internal import CoreML
    import Foundation

    /// Self-contained CoreML Specification v7 (`MILSpec.Program`) protobuf wire encoder and MILBlob v2
    /// weight packer (zero third-party dependencies, 100% public CoreML `.mlpackage` format).
    enum CoreMLSpecV7Encoder {
        /// Packs multiple FP16 weight tensors into a single multi-chunk `MILBlob v2` (`weight.bin`)
        /// with 64-byte per-chunk headers (`+64 + 64*i`, `0xDEADBEEF` magic, FP16 dtype tag = 1) and
        /// 64-byte aligned payload offsets. Returns `(blobBytes, headerOffsets)`.
        static func packMultiMILBlobV2(fp16Tensors: [[UInt16]]) -> (bytes: Data, headerOffsets: [UInt64]) {
            let count = fp16Tensors.count
            let headerTableEnd = 64 + 64 * Swift.max(1, count)
            let dataStart = (headerTableEnd + 63) & ~63
            var totalBytes = dataStart
            for tensor in fp16Tensors {
                let raw = tensor.count * 2
                totalBytes += (raw + 63) & ~63
            }
            var data = Data(count: totalBytes)
            writeLE32(&data, at: 0, UInt32(count))  // count
            writeLE32(&data, at: 4, 2)  // storageVersion = 2

            var offsets: [UInt64] = []
            offsets.reserveCapacity(count)
            var dataCursor = dataStart
            for (index, tensor) in fp16Tensors.enumerated() {
                let headerOffset = 64 + 64 * index
                let payloadBytes = tensor.count * 2
                writeLE32(&data, at: headerOffset, 0xDEAD_BEEF)
                writeLE32(&data, at: headerOffset + 4, 1)  // dtype = FP16
                writeLE64(&data, at: headerOffset + 8, UInt64(payloadBytes))
                writeLE64(&data, at: headerOffset + 16, UInt64(dataCursor))
                for (i, bits) in tensor.enumerated() {
                    data[dataCursor + i * 2] = UInt8(bits & 0xFF)
                    data[dataCursor + i * 2 + 1] = UInt8(bits >> 8)
                }
                offsets.append(UInt64(headerOffset))
                dataCursor += (payloadBytes + 63) & ~63
            }
            return (data, offsets)
        }

        static func packMILBlobV2(fp16: [UInt16]) -> Data {
            packMultiMILBlobV2(fp16Tensors: [fp16]).bytes
        }

        static func manifestJSON() -> String {
            let rootID = UUID().uuidString.uppercased()
            let weightsID = UUID().uuidString.uppercased()
            return """
                {
                  "fileFormatVersion": "1.0.0",
                  "itemInfoEntries": {
                    "\(rootID)": {
                      "author": "com.apple.CoreML",
                      "description": "CoreML Model Specification",
                      "name": "model.mlmodel",
                      "path": "com.apple.CoreML/model.mlmodel"
                    },
                    "\(weightsID)": {
                      "author": "com.apple.CoreML",
                      "description": "CoreML Model Weights",
                      "name": "weights",
                      "path": "com.apple.CoreML/weights"
                    }
                  },
                  "rootModelIdentifier": "\(rootID)"
                }
                """
        }

        /// Encodes a full 3-projection SwiGLU FFN `MILSpec.Program` (`CoreML6` opset):
        /// `gate = conv(x, wg); sig = sigmoid(gate); silu = mul(gate, sig);`
        /// `up = conv(x, wu); act = mul(silu, up); y = conv(act, wd)`.
        static func encodeSwiGLUFFNModel(
            hidden: Int,
            intermediate: Int,
            sequence: Int,
            weightOffsets: (gate: UInt64, up: UInt64, down: UInt64)
        ) -> Data {
            let path = "@model_path/weights/weight.bin"
            let ffnDims = [1, intermediate, 1, sequence]
            let outDims = [1, hidden, 1, sequence]
            var ops: [Data] = [
                pbBlobConst("wg", dims: [intermediate, hidden, 1, 1], path: path, offset: weightOffsets.gate),
                pbBlobConst("wu", dims: [intermediate, hidden, 1, 1], path: path, offset: weightOffsets.up),
                pbBlobConst("wd", dims: [hidden, intermediate, 1, 1], path: path, offset: weightOffsets.down)
            ]
            ops.append(contentsOf: pbConvParamConsts())
            ops.append(contentsOf: [
                pbConv1x1(name: "gate", input: "x", weight: "wg", outputDims: ffnDims),
                pbOp(
                    "sigmoid", inputs: [("x", pbArg("gate"))],
                    outputs: [pbNamedType("sig", pbTensorType(10, ffnDims))],
                    attrs: [("name", pbImmStr("sig"))]),
                pbOp(
                    "mul", inputs: [("x", pbArg("gate")), ("y", pbArg("sig"))],
                    outputs: [pbNamedType("silu", pbTensorType(10, ffnDims))],
                    attrs: [("name", pbImmStr("silu"))]),
                pbConv1x1(name: "up", input: "x", weight: "wu", outputDims: ffnDims),
                pbOp(
                    "mul", inputs: [("x", pbArg("silu")), ("y", pbArg("up"))],
                    outputs: [pbNamedType("act", pbTensorType(10, ffnDims))],
                    attrs: [("name", pbImmStr("act"))]),
                pbConv1x1(name: "y", input: "act", weight: "wd", outputDims: outDims)
            ])
            return wrapSingleIOProgram(ops: ops, inDims: outDims, outDims: outDims)
        }

        static func encodeConv1x1Model(inChannels: Int, outChannels: Int, sequence: Int) -> Data {
            let inDims = [1, inChannels, 1, sequence]
            let outDims = [1, outChannels, 1, sequence]
            var ops: [Data] = [
                pbBlobConst(
                    "w", dims: [outChannels, inChannels, 1, 1],
                    path: "@model_path/weights/weight.bin", offset: 64)
            ]
            ops.append(contentsOf: pbConvParamConsts())
            ops.append(pbConv1x1(name: "y", input: "x", weight: "w", outputDims: outDims))
            return wrapSingleIOProgram(ops: ops, inDims: inDims, outDims: outDims)
        }

        private static func pbBlobConst(_ name: String, dims: [Int], path: String, offset: UInt64) -> Data {
            pbOp(
                "const", inputs: [],
                outputs: [pbNamedType(name, pbTensorType(10, dims))],
                attrs: [("name", pbImmStr(name)), ("val", pbBlobFP16(dims, path, offset))])
        }

        private static func pbConvParamConsts() -> [Data] {
            [
                pbOp(
                    "const", inputs: [], outputs: [pbNamedType("st", pbTensorType(23, [2]))],
                    attrs: [("name", pbImmStr("st")), ("val", pbImmI32Vec([1, 1]))]),
                pbOp(
                    "const", inputs: [], outputs: [pbNamedType("pt", pbTensorType(2, []))],
                    attrs: [("name", pbImmStr("pt")), ("val", pbImmStr("valid"))]),
                pbOp(
                    "const", inputs: [], outputs: [pbNamedType("pd", pbTensorType(23, [4]))],
                    attrs: [("name", pbImmStr("pd")), ("val", pbImmI32Vec([0, 0, 0, 0]))]),
                pbOp(
                    "const", inputs: [], outputs: [pbNamedType("dl", pbTensorType(23, [2]))],
                    attrs: [("name", pbImmStr("dl")), ("val", pbImmI32Vec([1, 1]))]),
                pbOp(
                    "const", inputs: [], outputs: [pbNamedType("g", pbTensorType(23, []))],
                    attrs: [("name", pbImmStr("g")), ("val", pbImmI32Scalar(1))])
            ]
        }

        private static func pbConv1x1(name: String, input: String, weight: String, outputDims: [Int]) -> Data {
            pbOp(
                "conv",
                inputs: [
                    ("x", pbArg(input)), ("weight", pbArg(weight)), ("strides", pbArg("st")),
                    ("pad_type", pbArg("pt")), ("pad", pbArg("pd")),
                    ("dilations", pbArg("dl")), ("groups", pbArg("g"))
                ],
                outputs: [pbNamedType(name, pbTensorType(10, outputDims))],
                attrs: [("name", pbImmStr(name))])
        }

        private static func wrapSingleIOProgram(ops: [Data], inDims: [Int], outDims: [Int]) -> Data {
            var block = pbStr(2, "y")
            for op in ops { block.append(pbBytes(3, op)) }
            var fn = pbBytes(1, pbNamedType("x", pbTensorType(10, inDims)))
            fn.append(pbStr(2, "CoreML6"))
            fn.append(pbMap(3, "CoreML6", block))
            var prog = pbVarintField(1, 1)
            prog.append(pbMap(2, "main", fn))
            var desc = pbBytes(1, pbFeature("x", inDims))
            desc.append(pbBytes(10, pbFeature("y", outDims)))
            var model = pbVarintField(1, 7)
            model.append(pbBytes(2, desc))
            model.append(pbBytes(502, prog))
            return model
        }

        private static func pbVarint(_ v: UInt64) -> Data {
            var n = v
            var out = Data()
            while true {
                let low = UInt8(n & 0x7F)
                n >>= 7
                out.append(n == 0 ? low : (low | 0x80))
                if n == 0 { break }
            }
            return out
        }

        private static func pbVarintField(_ f: UInt64, _ v: UInt64) -> Data { pbVarint(f << 3) + pbVarint(v) }
        private static func pbBytes(_ f: UInt64, _ b: Data) -> Data {
            pbVarint((f << 3) | 2) + pbVarint(UInt64(b.count)) + b
        }
        private static func pbStr(_ f: UInt64, _ s: String) -> Data { pbBytes(f, Data(s.utf8)) }
        private static func pbMap(_ f: UInt64, _ k: String, _ v: Data) -> Data {
            pbBytes(f, pbStr(1, k) + pbBytes(2, v))
        }
        private static func pbArg(_ n: String) -> Data { pbBytes(1, pbStr(1, n)) }
        private static func pbNamedType(_ n: String, _ t: Data) -> Data { pbStr(1, n) + pbBytes(2, t) }

        private static func pbFeature(_ name: String, _ shape: [Int]) -> Data {
            var packed = Data()
            for d in shape { packed.append(pbVarint(UInt64(d))) }
            return pbStr(1, name) + pbBytes(3, pbBytes(5, pbBytes(1, packed) + pbVarintField(2, 65_552)))
        }

        private static func pbTensorType(_ dtype: UInt64, _ shape: [Int]) -> Data {
            var body = pbVarintField(1, dtype) + pbVarintField(2, UInt64(shape.count))
            for d in shape { body.append(pbBytes(3, pbBytes(1, pbVarintField(1, UInt64(d))))) }
            return pbBytes(1, body)
        }

        private static func pbBlobFP16(_ shape: [Int], _ path: String, _ offset: UInt64) -> Data {
            pbBytes(2, pbTensorType(10, shape)) + pbBytes(5, pbStr(1, path) + pbVarintField(2, offset))
        }

        private static func pbImmStr(_ s: String) -> Data {
            pbBytes(2, pbTensorType(2, [])) + pbBytes(3, pbBytes(1, pbBytes(4, pbStr(1, s))))
        }

        private static func pbImmI32Vec(_ vals: [Int32]) -> Data {
            var packed = Data()
            for v in vals { packed.append(pbVarint(UInt64(UInt32(bitPattern: v)))) }
            return pbBytes(2, pbTensorType(23, [vals.count]))
                + pbBytes(3, pbBytes(1, pbBytes(2, pbBytes(1, packed))))
        }

        private static func pbImmI32Scalar(_ val: Int32) -> Data {
            let enc = pbVarint(UInt64(UInt32(bitPattern: val)))
            return pbBytes(2, pbTensorType(23, [])) + pbBytes(3, pbBytes(1, pbBytes(2, pbBytes(1, enc))))
        }

        private static func pbOp(
            _ type: String, inputs: [(String, Data)], outputs: [Data], attrs: [(String, Data)]
        ) -> Data {
            var out = pbStr(1, type)
            for (k, a) in inputs { out.append(pbMap(2, k, a)) }
            for o in outputs { out.append(pbBytes(3, o)) }
            for (k, v) in attrs { out.append(pbMap(5, k, v)) }
            return out
        }

        private static func writeLE32(_ data: inout Data, at offset: Int, _ v: UInt32) {
            for i in 0 ..< 4 { data[offset + i] = UInt8((v >> (8 * i)) & 0xFF) }
        }

        private static func writeLE64(_ data: inout Data, at offset: Int, _ v: UInt64) {
            for i in 0 ..< 8 { data[offset + i] = UInt8((v >> (8 * i)) & 0xFF) }
        }
    }
#endif

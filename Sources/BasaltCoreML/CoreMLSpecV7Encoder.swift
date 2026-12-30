#if canImport(CoreML) && canImport(CoreVideo) && canImport(IOSurface) && canImport(Metal)
    internal import CoreML
    import Foundation

    /// Self-contained CoreML Specification v7 (`MILSpec.Program`) protobuf wire encoder and MILBlob v2
    /// weight packer (zero third-party dependencies, 100% public CoreML `.mlpackage` format).
    enum CoreMLSpecV7Encoder {
        static func packMILBlobV2(fp16: [UInt16]) -> Data {
            let payloadBytes = fp16.count * 2
            var data = Data(count: 128 + payloadBytes)
            writeLE32(&data, at: 0, 1)  // count = 1
            writeLE32(&data, at: 4, 2)  // storageVersion = 2
            writeLE32(&data, at: 64, 0xDEAD_BEEF)  // chunk magic
            writeLE32(&data, at: 68, 1)  // dtype = FP16
            writeLE64(&data, at: 72, UInt64(payloadBytes))
            writeLE64(&data, at: 80, 128)  // absolute data offset
            for (i, bits) in fp16.enumerated() {
                data[128 + i * 2] = UInt8(bits & 0xFF)
                data[128 + i * 2 + 1] = UInt8(bits >> 8)
            }
            return data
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

        static func encodeConv1x1Model(inChannels: Int, outChannels: Int, sequence: Int) -> Data {
            let ops: [Data] = [
                pbOp(
                    "const", inputs: [],
                    outputs: [pbNamedType("w", pbTensorType(10, [outChannels, inChannels, 1, 1]))],
                    attrs: [
                        ("name", pbImmStr("w")),
                        ("val", pbBlobFP16([outChannels, inChannels, 1, 1], "@model_path/weights/weight.bin", 64))
                    ]),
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
                    attrs: [("name", pbImmStr("g")), ("val", pbImmI32Scalar(1))]),
                pbOp(
                    "conv",
                    inputs: [
                        ("x", pbArg("x")), ("weight", pbArg("w")), ("strides", pbArg("st")),
                        ("pad_type", pbArg("pt")), ("pad", pbArg("pd")),
                        ("dilations", pbArg("dl")), ("groups", pbArg("g"))
                    ],
                    outputs: [pbNamedType("y", pbTensorType(10, [1, outChannels, 1, sequence]))],
                    attrs: [("name", pbImmStr("y"))])
            ]
            var block = pbStr(2, "y")
            for op in ops { block.append(pbBytes(3, op)) }
            var fn = pbBytes(1, pbNamedType("x", pbTensorType(10, [1, inChannels, 1, sequence])))
            fn.append(pbStr(2, "CoreML6"))
            fn.append(pbMap(3, "CoreML6", block))
            var prog = pbVarintField(1, 1)
            prog.append(pbMap(2, "main", fn))
            var desc = pbBytes(1, pbFeature("x", [1, inChannels, 1, sequence]))
            desc.append(pbBytes(10, pbFeature("y", [1, outChannels, 1, sequence])))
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

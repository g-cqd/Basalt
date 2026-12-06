import Foundation
public import simd

/// Pure-ANE analytic SDF sphere-tracing raymarcher (100% ANE, 0% GPU) executed via
/// `ANEShaderChain` (`e5rt_execution_stream`):
///
/// Packs all `W * H` primary rays into an NCHW tensor `[1, 6, H, W]` (origin xyz + direction xyz)
/// and executes `steps` unrolled sphere-tracing iterations + analytic surface normal + Lambert/sky
/// shading directly on Apple Neural Engine hardware in a single submission.
public final class ANERaymarcher: Sendable {
    public struct Scene: Sendable, Equatable {
        public let sphereCenter: SIMD3<Float>
        public let sphereRadius: Float
        public let lightDirection: SIMD3<Float>
        public let ambient: Float

        public init(
            sphereCenter: SIMD3<Float> = SIMD3<Float>(0, 0, -2.5),
            sphereRadius: Float = 1.0,
            lightDirection: SIMD3<Float> = simd_normalize(SIMD3<Float>(0.5, 0.7, 0.5)),
            ambient: Float = 0.12
        ) {
            self.sphereCenter = sphereCenter
            self.sphereRadius = sphereRadius
            self.lightDirection = simd_normalize(lightDirection)
            self.ambient = ambient
        }
    }

    public struct Camera: Sendable, Equatable {
        public let origin: SIMD3<Float>
        public let forward: SIMD3<Float>
        public let up: SIMD3<Float>
        public let verticalFOVRadians: Float

        public init(
            origin: SIMD3<Float>,
            forward: SIMD3<Float>,
            up: SIMD3<Float>,
            verticalFOVRadians: Float = .pi / 3.0
        ) {
            self.origin = origin
            self.forward = simd_normalize(forward)
            self.up = simd_normalize(up)
            self.verticalFOVRadians = verticalFOVRadians
        }

        /// Computes the unit primary ray direction for pixel `(px, py)` in a `width x height` image.
        public func rayDirection(px: Int, py: Int, width: Int, height: Int) -> SIMD3<Float> {
            let right = simd_normalize(simd_cross(forward, up))
            let camUp = simd_cross(right, forward)
            let aspect = Float(width) / Float(Swift.max(height, 1))
            let halfH = tan(verticalFOVRadians * 0.5)
            let halfW = halfH * aspect
            let u = ((Float(px) + 0.5) / Float(width) * 2.0 - 1.0) * halfW
            let v = (1.0 - (Float(py) + 0.5) / Float(height) * 2.0) * halfH
            return simd_normalize(forward + right * u + camUp * v)
        }
    }

    public struct Frame: Sendable {
        public let width: Int
        public let height: Int
        /// Interleaved RGB pixels `[r, g, b, ...]` of length `width * height * 3`.
        public let rgb: [Float]
        /// Per-pixel ray distance `t` of length `width * height`.
        public let depth: [Float]
        public let milliseconds: Double
    }

    public let width: Int
    public let height: Int
    public let steps: Int
    public let scene: Scene
    private let chain: ANEShaderChain

    public static var isAvailable: Bool { ANEShaderChain.isAvailable }

    public init(
        width: Int = 64,
        height: Int = 64,
        steps: Int = 16,
        scene: Scene = Scene()
    ) throws(SiliconError) {
        guard width > 0, height > 0, steps > 0 else {
            throw .invalidShape("ANERaymarcher requires positive width, height, and steps")
        }
        self.width = width
        self.height = height
        self.steps = steps
        self.scene = scene

        let mil = Self.buildMIL(width: width, height: height, steps: steps, scene: scene)
        // DeviceMask.ane (0x4): 100% pure ANE compilation & execution, 0% GPU.
        self.chain = try ANEShaderChain(stages: [.init(milText: mil)], deviceMask: .ane)
    }

    /// Traces all `width * height` primary rays on ANE and returns interleaved RGB + depth buffers.
    public func render(camera: Camera) throws(SiliconError) -> Frame {
        let pixels = width * height
        var input = [Float16](repeating: 0, count: 6 * pixels)
        for py in 0 ..< height {
            for px in 0 ..< width {
                let p = py * width + px
                let d = camera.rayDirection(px: px, py: py, width: width, height: height)
                input[0 * pixels + p] = Float16(camera.origin.x)
                input[1 * pixels + p] = Float16(camera.origin.y)
                input[2 * pixels + p] = Float16(camera.origin.z)
                input[3 * pixels + p] = Float16(d.x)
                input[4 * pixels + p] = Float16(d.y)
                input[5 * pixels + p] = Float16(d.z)
            }
        }
        let inData = input.withUnsafeBytes { raw in unsafe Data(raw) }

        let t0 = ContinuousClock.now
        let outFP16 = try chain.run(inputs: [("x", inData)], outputFP16Count: 4 * pixels)
        let elapsed = ContinuousClock.now - t0
        let ms =
            Double(elapsed.components.seconds) * 1000.0
            + Double(elapsed.components.attoseconds) * 1e-15
        var rgb = [Float](repeating: 0, count: 3 * pixels)
        var depth = [Float](repeating: 0, count: pixels)
        for p in 0 ..< pixels {
            rgb[p * 3 + 0] = Float(outFP16[0 * pixels + p])
            rgb[p * 3 + 1] = Float(outFP16[1 * pixels + p])
            rgb[p * 3 + 2] = Float(outFP16[2 * pixels + p])
            depth[p] = Float(outFP16[3 * pixels + p])
        }
        return Frame(width: width, height: height, rgb: rgb, depth: depth, milliseconds: ms)
    }

    private struct MarchFinal {
        let t: String
        let qx: String
        let qy: String
        let qz: String
        let dist: String
    }

    static func buildMIL(width: Int, height: Int, steps: Int, scene: Scene) -> String {
        let s1 = "[1, 1, \(height), \(width)]"
        var lines: [String] = [
            "program(1.3)",
            #"[buildInfo = dict<string, string>({{"coremltools-version", "9.0"}})]"#,
            "{",
            "  func main<ios18>(tensor<fp16, [1, 6, \(height), \(width)]> x) {"
        ]
        appendRayInputsAndConstants(&lines, width: width, height: height, scene: scene, s1: s1)
        let finalState = appendRaymarchSteps(&lines, steps: steps, s1: s1)
        appendShading(&lines, state: finalState, width: width, height: height, s1: s1)
        lines.append("  } -> (out);")
        lines.append("}")
        return lines.joined(separator: "\n")
    }

    private static func emitOp(
        _ lines: inout [String], _ lhs: String, _ op: String, _ args: String, shape: String
    ) {
        lines.append(
            "    tensor<fp16, \(shape)> \(lhs) = \(op)(\(args))[name=string(\"\(lhs)\")];")
    }

    private static func appendRayInputsAndConstants(
        _ lines: inout [String], width: Int, height: Int, scene: Scene, s1: String
    ) {
        for c in 0 ..< 6 {
            lines.append(
                "    tensor<int32, [4]> b\(c) = const()[name=string(\"b\(c)\"), val=tensor<int32, [4]>([0, \(c), 0, 0])];"
            )
            lines.append(
                "    tensor<int32, [4]> e\(c) = const()[name=string(\"e\(c)\"), val=tensor<int32, [4]>([1, \(c + 1), \(height), \(width)])];"
            )
        }
        for (c, nm) in ["ox", "oy", "oz", "dx", "dy", "dz"].enumerated() {
            emitOp(&lines, nm, "slice_by_index", "begin=b\(c), end=e\(c), x=x", shape: s1)
        }
        let scalars: [(String, Float)] = [
            ("cx", scene.sphereCenter.x), ("cy", scene.sphereCenter.y), ("cz", scene.sphereCenter.z),
            ("rad", scene.sphereRadius), ("invR", 1.0 / Swift.max(scene.sphereRadius, 1e-4)),
            ("lx", scene.lightDirection.x), ("ly", scene.lightDirection.y),
            ("lz", scene.lightDirection.z), ("amb", scene.ambient),
            ("zero", 0.0), ("one", 1.0), ("tMax", 12.0), ("eps", 1e-4),
            ("hitCut", 0.05), ("hitGain", 25.0),
            ("albR", 0.88), ("albG", 0.42), ("albB", 0.28),
            ("skyR", 0.08), ("skyG", 0.14), ("skyB", 0.26)
        ]
        for (name, val) in scalars {
            lines.append("    fp16 \(name) = const()[name=string(\"\(name)\"), val=fp16(\(val))];")
        }
        lines.append(#"    int32 axC = const()[name=string("axC"), val=int32(1)];"#)
        lines.append(#"    bool ilF = const()[name=string("ilF"), val=bool(false)];"#)
    }

    private static func appendRaymarchSteps(
        _ lines: inout [String], steps: Int, s1: String
    ) -> MarchFinal {
        emitOp(&lines, "t0", "mul", "x=ox, y=zero", shape: s1)
        var state = MarchFinal(t: "t0", qx: "ox", qy: "oy", qz: "oz", dist: "t0")
        for s in 0 ..< steps {
            let k = "s\(s)"
            emitOp(&lines, "\(k)_mx", "mul", "x=dx, y=\(state.t)", shape: s1)
            emitOp(&lines, "\(k)_my", "mul", "x=dy, y=\(state.t)", shape: s1)
            emitOp(&lines, "\(k)_mz", "mul", "x=dz, y=\(state.t)", shape: s1)
            emitOp(&lines, "\(k)_px", "add", "x=ox, y=\(k)_mx", shape: s1)
            emitOp(&lines, "\(k)_py", "add", "x=oy, y=\(k)_my", shape: s1)
            emitOp(&lines, "\(k)_pz", "add", "x=oz, y=\(k)_mz", shape: s1)
            emitOp(&lines, "\(k)_qx", "sub", "x=\(k)_px, y=cx", shape: s1)
            emitOp(&lines, "\(k)_qy", "sub", "x=\(k)_py, y=cy", shape: s1)
            emitOp(&lines, "\(k)_qz", "sub", "x=\(k)_pz, y=cz", shape: s1)
            emitOp(&lines, "\(k)_x2", "mul", "x=\(k)_qx, y=\(k)_qx", shape: s1)
            emitOp(&lines, "\(k)_y2", "mul", "x=\(k)_qy, y=\(k)_qy", shape: s1)
            emitOp(&lines, "\(k)_z2", "mul", "x=\(k)_qz, y=\(k)_qz", shape: s1)
            emitOp(&lines, "\(k)_xy", "add", "x=\(k)_x2, y=\(k)_y2", shape: s1)
            emitOp(&lines, "\(k)_ze", "add", "x=\(k)_z2, y=eps", shape: s1)
            emitOp(&lines, "\(k)_r2", "add", "x=\(k)_xy, y=\(k)_ze", shape: s1)
            emitOp(&lines, "\(k)_len", "sqrt", "x=\(k)_r2", shape: s1)
            emitOp(&lines, "\(k)_d", "sub", "x=\(k)_len, y=rad", shape: s1)
            emitOp(&lines, "\(k)_dp", "maximum", "x=\(k)_d, y=zero", shape: s1)
            emitOp(&lines, "\(k)_ts", "add", "x=\(state.t), y=\(k)_dp", shape: s1)
            emitOp(&lines, "\(k)_tn", "minimum", "x=\(k)_ts, y=tMax", shape: s1)
            state = MarchFinal(
                t: "\(k)_tn", qx: "\(k)_qx", qy: "\(k)_qy", qz: "\(k)_qz", dist: "\(k)_d")
        }
        return state
    }

    private static func appendShading(
        _ lines: inout [String], state: MarchFinal, width: Int, height: Int, s1: String
    ) {
        emitOp(&lines, "nx", "mul", "x=\(state.qx), y=invR", shape: s1)
        emitOp(&lines, "ny", "mul", "x=\(state.qy), y=invR", shape: s1)
        emitOp(&lines, "nz", "mul", "x=\(state.qz), y=invR", shape: s1)
        emitOp(&lines, "nlx", "mul", "x=nx, y=lx", shape: s1)
        emitOp(&lines, "nly", "mul", "x=ny, y=ly", shape: s1)
        emitOp(&lines, "nlz", "mul", "x=nz, y=lz", shape: s1)
        emitOp(&lines, "nlxy", "add", "x=nlx, y=nly", shape: s1)
        emitOp(&lines, "ndl", "add", "x=nlxy, y=nlz", shape: s1)
        emitOp(&lines, "diff", "maximum", "x=ndl, y=zero", shape: s1)
        emitOp(&lines, "shA", "add", "x=diff, y=amb", shape: s1)
        emitOp(&lines, "shade", "minimum", "x=shA, y=one", shape: s1)
        emitOp(&lines, "hDiff", "sub", "x=hitCut, y=\(state.dist)", shape: s1)
        emitOp(&lines, "hLogit", "mul", "x=hDiff, y=hitGain", shape: s1)
        emitOp(&lines, "hitM", "sigmoid", "x=hLogit", shape: s1)
        emitOp(&lines, "missM", "sub", "x=one, y=hitM", shape: s1)
        for (ch, alb, sky) in [("R", "albR", "skyR"), ("G", "albG", "skyG"), ("B", "albB", "skyB")] {
            emitOp(&lines, "s\(ch)", "mul", "x=shade, y=\(alb)", shape: s1)
            emitOp(&lines, "h\(ch)", "mul", "x=s\(ch), y=hitM", shape: s1)
            emitOp(&lines, "m\(ch)", "mul", "x=\(sky), y=missM", shape: s1)
            emitOp(&lines, "out\(ch)", "add", "x=h\(ch), y=m\(ch)", shape: s1)
        }
        emitOp(
            &lines, "out", "concat", "axis=axC, interleave=ilF, values=(outR, outG, outB, \(state.t))",
            shape: "[1, 4, \(height), \(width)]")
    }
}

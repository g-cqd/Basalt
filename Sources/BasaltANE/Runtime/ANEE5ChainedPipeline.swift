public import BasaltCore
import CBasaltANE
public import Foundation
import Synchronization

/// Chained multi-stage ANE execution stream backed by Espresso's `e5rt_execution_stream`
/// (inspired by Coyote's `mil_infer/src/ane_pipeline.rs`):
/// - Compiles 1..N MIL stages onto ONE `e5rt` execution stream.
/// - Connects stage `i`'s `"out"` to stage `i+1`'s `"x"` via ping-pong buffers (zero host copies
///   between shards).
/// - Broadcasts shared per-step inputs (`qcos`, `qsin`, `kcos`, `ksin`, `mask`, `slot_oh`,
///   `slot_keep`) to every stage without duplicating memory.
/// - Binds MIL `state<tensor<fp16, ...>>` KV buffers as resident inout buffers updated in-place on
///   device, executing the full multi-stage transformer in **one host submission per token**.
public final class ANEE5ChainedPipeline: Sendable {
    public struct DeviceMask: Sendable, Equatable {
        public let rawValue: UInt64
        public init(rawValue: UInt64) { self.rawValue = rawValue }
        public static let cpu = DeviceMask(rawValue: 0x1)
        public static let gpu = DeviceMask(rawValue: 0x2)
        public static let ane = DeviceMask(rawValue: 0x4)
        public static let aneAndCPU = DeviceMask(rawValue: 0x5)
        public static let auto = DeviceMask(rawValue: 0x7)
    }

    @safe private struct HandleBox: ~Copyable {
        let raw: OpaquePointer
        init(_ raw: OpaquePointer) { unsafe self.raw = raw }
        deinit { unsafe basalt_e5rt_pipeline_destroy(raw) }
    }

    public let stageCount: Int
    public let stateBufferCount: Int
    private let state: Mutex<HandleBox>

    public static var isAvailable: Bool {
        basalt_e5rt_probe() == 0
    }

    public init(
        programs: [MILProgram],
        deviceMask: DeviceMask = .aneAndCPU
    ) throws(EngineError) {
        guard !programs.isEmpty else {
            throw EngineError.invalidShape(dimensions: [0])
        }
        guard Self.isAvailable else {
            throw EngineError.unsupportedOperation(
                backend: "ane.e5rt", operation: "Espresso e5rt symbols unavailable on this host")
        }

        var errBuf = [CChar](repeating: 0, count: 512)
        guard
            let created = unsafe Self.createRawPipeline(
                programs: programs, deviceMask: deviceMask.rawValue, errBuf: &errBuf)
        else {
            throw EngineError.unsupportedOperation(
                backend: "ane.e5rt", operation: Self.cString(errBuf))
        }
        self.stageCount = programs.count
        self.stateBufferCount = Int(unsafe basalt_e5rt_pipeline_state_count(created))
        self.state = unsafe Mutex(HandleBox(created))
    }

    public func writeInput(_ name: String, data: Data) throws(EngineError) {
        let rc: Int32 = state.withLock { box in
            name.withCString { cname in
                unsafe data.withUnsafeBytes { raw in
                    unsafe basalt_e5rt_pipeline_write_input(
                        box.raw, cname, raw.baseAddress, data.count)
                }
            }
        }
        guard rc == 0 else {
            throw EngineError.unsupportedOperation(
                backend: "ane.e5rt", operation: "writeInput(\(name), \(data.count)B) failed (\(rc))")
        }
    }

    public func readOutput(byteCount: Int) throws(EngineError) -> Data {
        var out = Data(count: byteCount)
        let rc: Int32 = state.withLock { box in
            unsafe out.withUnsafeMutableBytes { raw in
                unsafe basalt_e5rt_pipeline_read_output(box.raw, raw.baseAddress, byteCount)
            }
        }
        guard rc == 0 else {
            throw EngineError.unsupportedOperation(
                backend: "ane.e5rt", operation: "readOutput(\(byteCount)B) failed (\(rc))")
        }
        return out
    }

    public func zeroStates() throws(EngineError) {
        let rc = state.withLock { box in unsafe basalt_e5rt_pipeline_zero_states(box.raw) }
        guard rc == 0 else {
            throw EngineError.unsupportedOperation(
                backend: "ane.e5rt", operation: "zeroStates failed (\(rc))")
        }
    }

    public func writeState(_ name: String, data: Data) throws(EngineError) {
        let rc: Int32 = state.withLock { box in
            name.withCString { cname in
                unsafe data.withUnsafeBytes { raw in
                    unsafe basalt_e5rt_pipeline_write_state(
                        box.raw, cname, raw.baseAddress, data.count)
                }
            }
        }
        guard rc == 0 else {
            throw EngineError.unsupportedOperation(
                backend: "ane.e5rt", operation: "writeState(\(name)) failed (\(rc))")
        }
    }

    public func readState(_ name: String, byteCount: Int) throws(EngineError) -> Data {
        var out = Data(count: byteCount)
        let rc: Int32 = state.withLock { box in
            name.withCString { cname in
                unsafe out.withUnsafeMutableBytes { raw in
                    unsafe basalt_e5rt_pipeline_read_state(
                        box.raw, cname, raw.baseAddress, byteCount)
                }
            }
        }
        guard rc == 0 else {
            throw EngineError.unsupportedOperation(
                backend: "ane.e5rt", operation: "readState(\(name)) failed (\(rc))")
        }
        return out
    }

    /// Executes every encoded stage in the chained stream with ONE host submission.
    public func execute() throws(EngineError) {
        var errBuf = [CChar](repeating: 0, count: 512)
        let rc = state.withLock { box in
            unsafe basalt_e5rt_pipeline_execute(box.raw, &errBuf, errBuf.count)
        }
        guard rc == 0 else {
            throw EngineError.unsupportedOperation(
                backend: "ane.e5rt", operation: Self.cString(errBuf))
        }
    }

    private static func createRawPipeline(
        programs: [MILProgram], deviceMask: UInt64, errBuf: inout [CChar]
    ) -> OpaquePointer? {
        var milBytes: [UInt8] = []
        var milOffsets: [Int] = []
        var milLengths: [Int] = []
        var weightBytes: [UInt8] = []
        var weightOffsets: [Int] = []
        var weightLengths: [Int] = []
        for program in programs {
            milOffsets.append(milBytes.count)
            let utf8 = Array(program.text.utf8)
            milLengths.append(utf8.count)
            milBytes.append(contentsOf: utf8)

            weightOffsets.append(weightBytes.count)
            weightLengths.append(program.weights.count)
            weightBytes.append(contentsOf: program.weights)
        }
        if weightBytes.isEmpty { weightBytes.append(0) }
        return milBytes.withUnsafeBufferPointer { mb in
            milOffsets.withUnsafeBufferPointer { mo in
                milLengths.withUnsafeBufferPointer { ml in
                    weightBytes.withUnsafeBufferPointer { wb in
                        weightOffsets.withUnsafeBufferPointer { wo in
                            weightLengths.withUnsafeBufferPointer { wl in
                                unsafe basalt_e5rt_pipeline_create(
                                    Int32(programs.count),
                                    mb.baseAddress, mo.baseAddress, ml.baseAddress,
                                    wb.baseAddress, wo.baseAddress, wl.baseAddress,
                                    deviceMask,
                                    &errBuf, errBuf.count)
                            }
                        }
                    }
                }
            }
        }
    }

    private static func cString(_ buffer: [CChar]) -> String {
        let bytes = buffer.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }
        return String(decoding: bytes, as: UTF8.self)
    }
}

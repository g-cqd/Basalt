import CBasaltANE
public import Foundation
import Synchronization

/// Multi-stage chained Apple Neural Engine stream backed by Espresso's `e5rt_execution_stream`:
/// compiles 1..N MIL stages onto one stream with ping-pong `x` <-> `out` hidden buffers, shared
/// read-only step inputs, and resident `state<>` inout buffers executed in **one host submit**.
public final class ANEShaderChain: Sendable {
    /// One MIL stage inside a chained ANE stream.
    public struct Stage: Sendable {
        public let milText: String
        public let weightsBlob: Data

        public init(milText: String, weightsBlob: Data = Data()) {
            self.milText = milText
            self.weightsBlob = weightsBlob
        }
    }

    /// Espresso compute-device mask controlling ANE/CPU/GPU placement.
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

    /// `true` when Espresso's `e5rt_*` runtime is available on this macOS build.
    public static var isAvailable: Bool { basalt_e5rt_probe() == 0 }

    // @dl:accept -- standalone BasaltSilicon target intentionally has zero dependency on BasaltANE; both wrap CBasaltANE directly
    public init(
        stages: [Stage],
        deviceMask: DeviceMask = .aneAndCPU
    ) throws(SiliconError) {
        guard !stages.isEmpty else {
            throw .invalidShape("ANEShaderChain requires at least one stage")
        }
        guard Self.isAvailable else { throw .aneUnavailable }
        var errBuf = [CChar](repeating: 0, count: 512)
        guard
            let created = unsafe Self.createRaw(
                stages: stages, deviceMask: deviceMask.rawValue, errBuf: &errBuf)
        else {
            throw .loadFailed(Self.cString(errBuf))
        }
        self.stageCount = stages.count
        self.stateBufferCount = Int(unsafe basalt_e5rt_pipeline_state_count(created))
        self.state = unsafe Mutex(HandleBox(created))
    }

    /// Writes `inputs`, executes every stage, and reads `outputFP16Count` output elements as one
    /// transaction under the chain's lock, so concurrent callers sharing a chain can never
    /// interleave each other's inputs, executions, or outputs.
    ///
    /// Prefer this over separate `writeInput` / `execute` / `readOutput` calls whenever more than
    /// one task may drive the same chain.
    public func run(
        inputs: [(name: String, data: Data)], outputFP16Count: Int
    ) throws(SiliconError) -> [Float16] {
        var out = [Float16](repeating: 0, count: outputFP16Count)
        var errBuf = [CChar](repeating: 0, count: 512)
        let failure: String? = state.withLock { box -> String? in
            for input in inputs {
                let rc = unsafe Self.write(input.name, input.data, to: box.raw)
                if rc != 0 { return "ANEShaderChain.run: writeInput(\(input.name)) failed (\(rc))" }
            }
            let executed = unsafe basalt_e5rt_pipeline_execute(box.raw, &errBuf, errBuf.count)
            if executed != 0 { return Self.cString(errBuf) }
            let read = out.withUnsafeMutableBytes { raw in
                unsafe basalt_e5rt_pipeline_read_output(box.raw, raw.baseAddress, raw.count)
            }
            return read == 0 ? nil : "ANEShaderChain.run: readOutput failed (\(read))"
        }
        if let failure { throw .executionFailed(failure) }
        return out
    }

    public func writeInput(_ name: String, data: Data) throws(SiliconError) {
        let rc: Int32 = state.withLock { box in unsafe Self.write(name, data, to: box.raw) }
        guard rc == 0 else {
            throw .executionFailed("ANEShaderChain.writeInput(\(name)) failed (\(rc))")
        }
    }

    private static func write(_ name: String, _ data: Data, to raw: OpaquePointer) -> Int32 {
        name.withCString { cname in
            unsafe data.withUnsafeBytes { bytes in
                unsafe basalt_e5rt_pipeline_write_input(raw, cname, bytes.baseAddress, data.count)
            }
        }
    }

    public func readOutput(byteCount: Int) throws(SiliconError) -> Data {
        var out = Data(count: byteCount)
        let rc: Int32 = state.withLock { box in
            unsafe out.withUnsafeMutableBytes { raw in
                unsafe basalt_e5rt_pipeline_read_output(box.raw, raw.baseAddress, byteCount)
            }
        }
        guard rc == 0 else {
            throw .executionFailed("ANEShaderChain.readOutput(\(byteCount)B) failed (\(rc))")
        }
        return out
    }

    public func readOutputFP16(count: Int) throws(SiliconError) -> [Float16] {
        let bytes = try readOutput(byteCount: count * MemoryLayout<Float16>.stride)
        return unsafe bytes.withUnsafeBytes { raw in
            unsafe Array(raw.bindMemory(to: Float16.self))
        }
    }

    public func zeroStates() throws(SiliconError) {
        let rc = state.withLock { box in unsafe basalt_e5rt_pipeline_zero_states(box.raw) }
        guard rc == 0 else {
            throw .executionFailed("ANEShaderChain.zeroStates failed (\(rc))")
        }
    }

    public func writeState(_ name: String, data: Data) throws(SiliconError) {
        let rc: Int32 = state.withLock { box in
            name.withCString { cname in
                unsafe data.withUnsafeBytes { raw in
                    unsafe basalt_e5rt_pipeline_write_state(
                        box.raw, cname, raw.baseAddress, data.count)
                }
            }
        }
        guard rc == 0 else {
            throw .executionFailed("ANEShaderChain.writeState(\(name)) failed (\(rc))")
        }
    }

    public func readState(_ name: String, byteCount: Int) throws(SiliconError) -> Data {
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
            throw .executionFailed("ANEShaderChain.readState(\(name)) failed (\(rc))")
        }
        return out
    }

    /// Executes every chained stage in one host submission.
    public func execute() throws(SiliconError) {
        var errBuf = [CChar](repeating: 0, count: 512)
        let rc = state.withLock { box in
            unsafe basalt_e5rt_pipeline_execute(box.raw, &errBuf, errBuf.count)
        }
        guard rc == 0 else {
            throw .executionFailed(Self.cString(errBuf))
        }
    }

    private static func createRaw(
        stages: [Stage], deviceMask: UInt64, errBuf: inout [CChar]
    ) -> OpaquePointer? {
        var milBytes: [UInt8] = []
        var milOffsets: [Int] = []
        var milLengths: [Int] = []
        var weightBytes: [UInt8] = []
        var weightOffsets: [Int] = []
        var weightLengths: [Int] = []
        for stage in stages {
            milOffsets.append(milBytes.count)
            let utf8 = Array(stage.milText.utf8)
            milLengths.append(utf8.count)
            milBytes.append(contentsOf: utf8)

            weightOffsets.append(weightBytes.count)
            weightLengths.append(stage.weightsBlob.count)
            weightBytes.append(contentsOf: stage.weightsBlob)
        }
        if weightBytes.isEmpty { weightBytes.append(0) }
        return milBytes.withUnsafeBufferPointer { mb in
            milOffsets.withUnsafeBufferPointer { mo in
                milLengths.withUnsafeBufferPointer { ml in
                    weightBytes.withUnsafeBufferPointer { wb in
                        weightOffsets.withUnsafeBufferPointer { wo in
                            weightLengths.withUnsafeBufferPointer { wl in
                                unsafe basalt_e5rt_pipeline_create(
                                    Int32(stages.count),
                                    mb.baseAddress, mo.baseAddress, ml.baseAddress,
                                    wb.baseAddress, wo.baseAddress, wl.baseAddress,
                                    deviceMask, &errBuf, errBuf.count)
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

public import BasaltCore
import Metal

/// Metal GPU executor for `Sparse24Format.Matrix` (`metalSPARSE`, arXiv:2611.14545, Oct 2026).
extension MetalBackend {
    private struct Sparse24Params: Sendable {
        var rowCount: UInt32
        var columns: UInt32
        var groupsPerRow: UInt32
        var metaBytesPerRow: UInt32
    }

    /// Evaluates `y = W_2:4 · x` on Apple GPU using `sparse24_gemv_f16` (4 rows/threadgroup, 128 threads).
    public func sparse24GEMV(_ matrix: Sparse24Format.Matrix, vector: [Float]) throws(EngineError) -> [Float] {
        guard vector.count == matrix.columns else {
            throw EngineError.shapeMismatch(expected: [matrix.columns], actual: [vector.count])
        }
        guard let fn = context.library.makeFunction(name: "sparse24_gemv_f16"),
            let pso = try? context.device.makeComputePipelineState(function: fn)
        else {
            throw EngineError.unsupportedOperation(
                backend: identifier.rawValue, operation: "sparse24_gemv_f16")
        }
        let valBytes = matrix.values.count * MemoryLayout<Float16>.stride
        let metaBytes = matrix.metadata.count
        let xBytes = vector.count * MemoryLayout<Float>.stride
        let yBytes = matrix.rows * MemoryLayout<Float>.stride

        guard
            let valBuf = matrix.values.withUnsafeBytes({ raw in
                unsafe context.device.makeBuffer(
                    bytes: raw.baseAddress!, length: Swift.max(valBytes, 4), options: .storageModeShared)
            }),
            let metaBuf = matrix.metadata.withUnsafeBytes({ raw in
                unsafe context.device.makeBuffer(
                    bytes: raw.baseAddress!, length: Swift.max(metaBytes, 4),
                    options: .storageModeShared)
            }),
            let xBuf = vector.withUnsafeBytes({ raw in
                unsafe context.device.makeBuffer(
                    bytes: raw.baseAddress!, length: Swift.max(xBytes, 4),
                    options: .storageModeShared)
            }),
            let yBuf = context.device.makeBuffer(
                length: Swift.max(yBytes, 4), options: .storageModeShared),
            let cb = context.queue.makeCommandBuffer(),
            let enc = cb.makeComputeCommandEncoder()
        else {
            throw EngineError.allocationTooLarge(
                requested: valBytes + metaBytes + xBytes + yBytes,
                limit: capabilities.maxAllocationBytes)
        }

        let groupsPerRow = matrix.columns / 4
        var params = Sparse24Params(
            rowCount: UInt32(matrix.rows), columns: UInt32(matrix.columns),
            groupsPerRow: UInt32(groupsPerRow), metaBytesPerRow: UInt32((groupsPerRow + 1) / 2))
        enc.setComputePipelineState(pso)
        enc.setBuffer(valBuf, offset: 0, index: 0)
        enc.setBuffer(metaBuf, offset: 0, index: 1)
        enc.setBuffer(xBuf, offset: 0, index: 2)
        enc.setBuffer(yBuf, offset: 0, index: 3)
        unsafe enc.setBytes(&params, length: MemoryLayout<Sparse24Params>.stride, index: 4)
        enc.dispatchThreadgroups(
            MTLSize(width: (matrix.rows + 3) / 4, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()

        var out = [Float](repeating: 0, count: matrix.rows)
        let ptr = unsafe yBuf.contents().bindMemory(to: Float.self, capacity: matrix.rows)
        for i in 0 ..< matrix.rows { out[i] = unsafe ptr[i] }
        return out
    }
}

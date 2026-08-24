import BasaltCore
import BasaltMPS
import Foundation
import Metal
import MetalPerformanceShadersGraph

extension MPSGraphBackend {
    /// `output = input · weightsᵀ (+ bias)`, in the layout documented on
    /// ``MatrixMultiplyRequest``.
    ///
    /// The graph is three nodes: transpose the weights, multiply, cast the result
    /// to fp32. The transpose is a *graph* node rather than a memory move, so the
    /// framework folds it into the multiply's own addressing and the weight buffer
    /// is still a zero-copy wrap of the model's mapped pages.
    ///
    /// The cast is what keeps the fp16 path from throwing away its accumulator.
    /// It costs nothing measurable and it was checked rather than assumed:
    /// summing 4095 ones through the fp16 graph and casting returns exactly
    /// `4095.0`, which fp16 cannot represent, so the accumulation is fp32 and the
    /// only thing the cast changes is that the fp32 sum survives to the caller.
    ///
    /// - Throws: ``EngineError/shapeMismatch(expected:actual:)`` for an output
    ///   that is not `m * n` fp32 elements,
    ///   ``EngineError/unsupportedQuantisation(_:)`` for a packing with no
    ///   `MPSDataType`, ``EngineError/allocationTooLarge(requested:limit:)`` past
    ///   the device's single-allocation ceiling, or
    ///   ``EngineError/unsupportedOperation(backend:operation:)`` when the
    ///   framework refuses to compile or to run.
    /// - Complexity: O(*m* · *n* · *k*) arithmetic. One compile per distinct
    ///   shape, amortised by ``MPSGraphExecutableCache`` and movable off the first
    ///   token with ``prewarm(_:)``.
    public func matrixMultiply(
        _ request: MatrixMultiplyRequest, into output: inout MutableTensor
    ) throws(EngineError) {
        let shape = request.descriptor
        guard output.elementCount == shape.rows * shape.columns, output.dataType == .float32
        else {
            throw EngineError.shapeMismatch(
                expected: [shape.rows * shape.columns], actual: [output.elementCount])
        }
        guard shape.rows > 0, shape.columns > 0, shape.inner > 0 else { return }
        guard let element = MPSElementType.of(request.weights.quantisation),
            let key = MPSGraphExecutableCache.Key(shape)
        else {
            throw EngineError.unsupportedQuantisation(
                "no MPSDataType for \(request.weights.quantisation)")
        }
        let outputBytes = shape.rows * shape.columns * TensorDataType.float32.byteWidth
        guard request.weights.bytes.count <= capabilities.maxAllocationBytes,
            outputBytes <= capabilities.maxAllocationBytes
        else {
            throw EngineError.allocationTooLarge(
                requested: Swift.max(request.weights.bytes.count, outputBytes),
                limit: capabilities.maxAllocationBytes)
        }
        guard let compiled = compile(key) else {
            throw EngineError.unsupportedOperation(
                backend: identifier.rawValue,
                operation: "MPSGraph refused to compile \(shape.description) at "
                    + "\(placement) placement")
        }

        let activations = try MPSMatrixBackend.materialise(request.input, as: element.element)
        var failure: EngineError?
        var produced: Data?
        // `offsetAlignment: pageSize` is how this backend says "offset zero or
        // copy". Not a performance choice: `MPSGraphTensorData` has no offset
        // initialiser, and the `MPSMatrix` route that does take one *drops it* —
        // demonstrated by the mid-page test, which reads the wrong weights at an
        // element-aligned lead and the right ones at every lead once the wrap is
        // confined to tensors that begin exactly on a page. A tensor inside a
        // mapped file rarely does, so this backend usually copies its weights,
        // and saying so is better than silently reading from the page boundary.
        let wrapped: Void? = context.withWeightBuffer(
            request.weights.bytes, offsetAlignment: MPSContext.pageSize
        ) { buffer, _ in
            guard let left = context.copiedBuffer(activations),
                let result = context.emptyBuffer(byteCount: outputBytes),
                let commands = context.queue.makeCommandBuffer()
            else {
                failure = .allocationTooLarge(
                    requested: outputBytes, limit: capabilities.maxAllocationBytes)
                return
            }
            let inputs = MPSGraphTensorData(
                left, shape: [NSNumber(value: shape.rows), NSNumber(value: shape.inner)],
                dataType: element.mps)
            let weights = MPSGraphTensorData(
                buffer,
                shape: [NSNumber(value: shape.columns), NSNumber(value: shape.inner)],
                dataType: element.mps)
            let results = MPSGraphTensorData(
                result, shape: [NSNumber(value: shape.rows), NSNumber(value: shape.columns)],
                dataType: .float32)
            let graphCommands = MPSCommandBuffer(commandBuffer: commands)
            compiled.executable.encode(
                to: graphCommands, inputs: [inputs, weights], results: [results],
                executionDescriptor: nil)
            graphCommands.commit()
            graphCommands.waitUntilCompleted()
            if let error = commands.error {
                failure = .unsupportedOperation(
                    backend: identifier.rawValue,
                    operation: "\(shape.description) failed: \(error.localizedDescription)")
                return
            }
            produced = unsafe Data(bytes: result.contents(), count: outputBytes)
        }
        if let failure { throw failure }
        guard wrapped != nil, let produced else {
            throw EngineError.unsupportedOperation(
                backend: identifier.rawValue,
                operation: "could not wrap \(request.weights.descriptor.name) as an MTLBuffer")
        }
        output = try MutableTensor(dataType: .float32, shape: output.shape, bytes: produced)
        try MPSMatrixBackend.addBias(request, to: &output)
    }

    /// Compiles every shape a run is about to use, so the first token does not.
    ///
    /// The reason ``ComputeBackend/prewarm(_:)`` exists. A per-shape compile is
    /// invisible in steady state and is the whole of the first call, so leaving it
    /// there would put a compile inside the latency a reader actually experiences.
    /// Shapes this backend cannot run are skipped rather than refused: `prewarm`
    /// is a hint, and a hint that throws is a hint nobody can pass a mixed list to.
    ///
    /// - Complexity: one compile per distinct shape, on the calling task.
    public func prewarm(_ operations: [OperationDescriptor]) async throws(EngineError) {
        for operation in operations {
            guard operation.kind == .gemm || operation.kind == .gemv,
                let key = MPSGraphExecutableCache.Key(operation)
            else { continue }
            _ = compile(key)
        }
    }

    /// The executable for `key`, building it on a miss.
    ///
    /// - Complexity: O(1) on a hit.
    private func compile(
        _ key: MPSGraphExecutableCache.Key
    ) -> MPSGraphExecutableCache.Compiled? {
        executables.executable(for: key) {
            guard let descriptor = placement.descriptor() else { return nil }
            let element: MPSDataType = key.element == .float16 ? .float16 : .float32
            let activationShape = [NSNumber(value: key.rows), NSNumber(value: key.inner)]
            let weightShape = [NSNumber(value: key.columns), NSNumber(value: key.inner)]
            let graph = MPSGraph()
            let a = graph.placeholder(
                shape: activationShape, dataType: element, name: "activations")
            let w = graph.placeholder(shape: weightShape, dataType: element, name: "weights")
            // `n` rows of `k` transposed to `k` x `n` — a graph node, so the
            // framework folds it into the multiply's addressing rather than
            // materialising a second copy of the weights.
            let wt = graph.transposeTensor(w, dimension: 0, withDimension: 1, name: "weightsT")
            let product = graph.matrixMultiplication(primary: a, secondary: wt, name: "product")
            let widened = graph.cast(product, to: .float32, name: "result")
            let feeds: [MPSGraphTensor: MPSGraphShapedType] = [
                a: MPSGraphShapedType(shape: activationShape, dataType: element),
                w: MPSGraphShapedType(shape: weightShape, dataType: element),
            ]
            let executable = graph.compile(
                with: MPSGraphDevice(mtlDevice: context.device), feeds: feeds,
                targetTensors: [widened], targetOperations: nil,
                compilationDescriptor: descriptor)
            return MPSGraphExecutableCache.Compiled(executable: executable)
        }
    }
}

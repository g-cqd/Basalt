public import BasaltCore
import BasaltMPS
import Foundation
import Metal
import MetalPerformanceShadersGraph

extension MPSGraphBackend {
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

        let activations = try MPSMatrixBackend.materialise(request.input, as: key.activationElement)
        var failure: EngineError?
        var produced: Data?
        // `offsetAlignment: pageSize` means "offset zero or copy": `MPSGraphTensorData` has no offset initialiser, and the `MPSMatrix` route that does take one silently drops it, reading the wrong weights for any tensor not page-aligned — which a mapped file rarely is, so this backend usually copies.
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
                dataType: key.activationElement == .float16 ? .float16 : .float32)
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

    public func prewarm(_ operations: [OperationDescriptor]) async throws(EngineError) {
        for operation in operations {
            guard operation.kind == .gemm || operation.kind == .gemv,
                let key = MPSGraphExecutableCache.Key(operation)
            else { continue }
            _ = compile(key)
        }
    }

    private func compile(
        _ key: MPSGraphExecutableCache.Key
    ) -> MPSGraphExecutableCache.Compiled? {
        executables.executable(for: key) {
            guard let descriptor = placement.descriptor() else { return nil }
            let element: MPSDataType = key.element == .float16 ? .float16 : .float32
            let activation: MPSDataType = key.activationElement == .float16 ? .float16 : .float32
            let activationShape = [NSNumber(value: key.rows), NSNumber(value: key.inner)]
            let weightShape = [NSNumber(value: key.columns), NSNumber(value: key.inner)]
            let graph = MPSGraph()
            let a = graph.placeholder(
                shape: activationShape, dataType: activation, name: "activations")
            let w = graph.placeholder(shape: weightShape, dataType: element, name: "weights")
            let mixed = key.activationElement != key.element
            let left = mixed ? graph.cast(a, to: .float32, name: "activationsF32") : a
            let right = mixed ? graph.cast(w, to: .float32, name: "weightsF32") : w
            let wt = graph.transposeTensor(right, dimension: 0, withDimension: 1, name: "weightsT")
            let product = graph.matrixMultiplication(primary: left, secondary: wt, name: "product")
            let widened = graph.cast(product, to: .float32, name: "result")
            let feeds: [MPSGraphTensor: MPSGraphShapedType] = [
                a: MPSGraphShapedType(shape: activationShape, dataType: activation),
                w: MPSGraphShapedType(shape: weightShape, dataType: element)
            ]
            let executable = graph.compile(
                with: MPSGraphDevice(mtlDevice: context.device), feeds: feeds,
                targetTensors: [widened], targetOperations: nil,
                compilationDescriptor: descriptor)
            return MPSGraphExecutableCache.Compiled(executable: executable)
        }
    }
}

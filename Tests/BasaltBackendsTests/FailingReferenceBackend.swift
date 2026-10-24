import BasaltBackends
import BasaltCore
import Synchronization

/// A real scalar backend that fails once at a named projection, after preceding operators have run normally.
final class FailingReferenceBackend: ComputeBackend {
    static let failure = EngineError.unsupportedOperation(backend: "injected failure", operation: "matrixMultiply")

    private struct State {
        var tensor: String?
        var matrixCalls = 0
    }

    private let state: Mutex<State>
    private let reference = ReferenceBackend()

    init(at tensor: String) { state = Mutex(State(tensor: tensor)) }

    var matrixCalls: Int { state.withLock { $0.matrixCalls } }
    var identifier: BackendIdentifier { reference.identifier }
    var capabilities: BackendCapabilities { reference.capabilities }

    func matrixMultiply(_ request: MatrixMultiplyRequest, into output: inout MutableTensor) throws(EngineError) {
        let fail = state.withLock { state in
            state.matrixCalls += 1
            guard state.tensor == request.weights.descriptor.name else { return false }
            state.tensor = nil
            return true
        }
        if fail { throw Self.failure }
        try reference.matrixMultiply(request, into: &output)
    }

    func rmsNorm(_ request: NormalisationRequest, into output: inout MutableTensor) throws(EngineError) {
        try reference.rmsNorm(request, into: &output)
    }

    func softmax(_ request: SoftmaxRequest, into output: inout MutableTensor) throws(EngineError) {
        try reference.softmax(request, into: &output)
    }

    func rotaryEmbedding(_ request: RotaryRequest, into output: inout MutableTensor) throws(EngineError) {
        try reference.rotaryEmbedding(request, into: &output)
    }

    func activation(_ request: ActivationRequest, into output: inout MutableTensor) throws(EngineError) {
        try reference.activation(request, into: &output)
    }

    func dequantise(_ view: TensorView, into output: inout MutableTensor) throws(EngineError) {
        try reference.dequantise(view, into: &output)
    }
}

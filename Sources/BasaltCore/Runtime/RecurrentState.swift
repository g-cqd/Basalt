import Synchronization

/// What a hybrid model's linear-attention blocks carry between tokens, sized before anything is allocated.
public struct RecurrentStateShape: Sendable, Hashable {
    public let geometry: LinearAttentionGeometry

    /// Linear-attention blocks, which is not the model's block count.
    public let layerCount: Int

    public init(geometry: LinearAttentionGeometry, layerCount: Int) {
        self.geometry = geometry
        self.layerCount = layerCount
    }

    /// Fixed for the life of a sequence: a context of ten tokens and one of a hundred thousand hold the same.
    public var byteCount: Int { layerCount * geometry.stateByteCountPerLayer }
}

/// The recurrent state of every linear-attention block, for one sequence.
///
/// This is the one thing in the engine that cannot be rewound. A key/value cache drops its newest positions and
/// is exactly what it was; a delta-rule state has folded every token into one matrix and keeps no record of
/// which. So the store counts the tokens it has taken and a caller that wants an earlier state gets a refusal
/// (see ``KeyValueCache/truncate(toLength:)``), not a state that is quietly one token too far on.
public final class RecurrentStateStore: Sendable {
    public let shape: RecurrentStateShape

    private struct Storage {
        var convolution: [MutableTensor]
        var delta: [MutableTensor]
        var consumed = 0
        var intact = true
    }

    private let storage: Mutex<Storage>

    public init(shape: RecurrentStateShape) throws(EngineError) {
        self.shape = shape
        let convolution = try TensorShape([shape.geometry.convolutionStateCount])
        let delta = try TensorShape([shape.geometry.deltaStateCount])
        self.storage = Mutex(
            Storage(
                convolution: (0 ..< shape.layerCount)
                    .map { _ in
                        MutableTensor(dataType: .float32, shape: convolution)
                    },
                delta: (0 ..< shape.layerCount)
                    .map { _ in
                        MutableTensor(dataType: .float32, shape: delta)
                    }))
    }

    /// Tokens folded in so far, counted once per sequence and not once per block.
    public var consumedTokenCount: Int { storage.withLock { $0.consumed } }

    /// False after a host forward failed with potentially partial writes. Tensors remain readable for diagnostics;
    /// reset is required before inference. A device cache separately tracks failures of its submissions.
    public var isIntact: Bool { storage.withLock { $0.intact } }

    public func invalidateAfterFailure() { storage.withLock { $0.intact = false } }

    /// Records that `count` tokens went through every block; the stack calls this once per forward pass.
    public func advance(by count: Int) { storage.withLock { $0.consumed += count } }

    /// Hands one block's two tensors to `body` to read and rewrite. The lock is held for the call, which is the
    /// whole of one block's work for these tokens, and no other block's state is touched.
    public func withState<Result: ~Copyable, Failure: Error>(
        ofRecurrentLayer slot: Int,
        _ body: (_ convolution: inout MutableTensor, _ delta: inout MutableTensor) throws(Failure)
            -> Result
    ) throws(Failure) -> Result {
        try storage.withLock { (state) throws(Failure) -> Result in
            try body(&state.convolution[slot], &state.delta[slot])
        }
    }

    /// Back to the state before the first token.
    public func reset() {
        storage.withLock { state in
            for slot in state.convolution.indices {
                state.convolution[slot]
                    .withMutableSpan(of: Float.self) { span in
                        for index in 0 ..< span.count { span[index] = 0 }
                    }
                state.delta[slot]
                    .withMutableSpan(of: Float.self) { span in
                        for index in 0 ..< span.count { span[index] = 0 }
                    }
            }
            state.consumed = 0
            state.intact = true
        }
    }
}

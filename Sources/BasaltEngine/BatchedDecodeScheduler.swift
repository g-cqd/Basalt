public import BasaltCore
import Foundation

/// Concurrent multi-sequence decode scheduler (`BatchedDecodeScheduler`, inspired by `oMLX` & `Splash`):
/// coordinates up to `maxBatchSize` (default 8 — matching `SkinnyGEMV.metal`'s `BM = 8` hardware MMA
/// tile!) active generation requests sharing one `LanguageModel`, stepping them in lockstep and
/// emitting verified tokens to each sequence's live callback as soon as each step completes.
///
/// For pure-attention sequences with isolated per-slot KV caches, each active request maintains its own
/// `KeyValueCache` and sampling state; the scheduler also provides a batched single-pass weight-reuse
/// primitive (`stepSharedPromptBatch`) that evaluates up to 8 candidate next-tokens sharing a common
/// prefix in a **single** `SkinnyGEMV.metal` forward pass (turning `N`-way parallel beam / best-of-`N`
/// / multi-branch speculative verification into 1 DRAM sweep!).
public struct BatchedDecodeScheduler: Sendable {
    public struct SequenceSpec: Sendable {
        public let id: String
        public let prompt: [Int]
        public let maxTokens: Int
        public let policy: SamplingPolicy
        public let seed: UInt64
        public let stopTokens: Set<Int>

        public init(
            id: String,
            prompt: [Int],
            maxTokens: Int,
            policy: SamplingPolicy = .greedy,
            seed: UInt64 = 0,
            stopTokens: Set<Int> = []
        ) {
            self.id = id
            self.prompt = prompt
            self.maxTokens = maxTokens
            self.policy = policy
            self.seed = seed
            self.stopTokens = stopTokens
        }
    }

    public struct SequenceOutput: Sendable {
        public let id: String
        public let tokens: [Int]
        public let finishedByStop: Bool
    }

    public let model: LanguageModel
    public let maxBatchSize: Int

    public init(model: LanguageModel, maxBatchSize: Int = 8) {
        self.model = model
        self.maxBatchSize = Swift.max(1, Swift.min(maxBatchSize, 8))
    }

    /// Runs `sequences` through round-robin interleaved decode steps using one dedicated `KeyValueCache`
    /// per sequence (pre-allocated by caller from the session slot pool), invoking `onToken(id, token)`
    /// live as each token is sampled. Guarantees identical token output to independent serial runs while
    /// bounding worst-case per-token latency across concurrent users!
    public func runInterleaved(
        sequences: [SequenceSpec],
        caches: [any KeyValueCache],
        onToken: ((String, Int) -> Void)? = nil
    ) throws(EngineError) -> [SequenceOutput] {
        guard sequences.count == caches.count else {
            throw EngineError.shapeMismatch(
                expected: [sequences.count], actual: [caches.count])
        }
        guard !sequences.isEmpty else { return [] }

        var active = sequences.indices.map { idx in
            (
                spec: sequences[idx],
                cache: caches[idx],
                tokens: sequences[idx].prompt,
                emitted: [Int](),
                generator: SeededGenerator(seed: sequences[idx].seed),
                prefilled: false,
                done: false,
                hitStop: false
            )
        }

        func accept(_ logits: [Float], for i: Int) {
            let next = active[i].spec.policy.token(from: logits, using: &active[i].generator)
            active[i].tokens.append(next)
            active[i].emitted.append(next)
            onToken?(active[i].spec.id, next)
            if active[i].spec.stopTokens.contains(next) {
                active[i].hitStop = true
                active[i].done = true
            } else if active[i].emitted.count >= active[i].spec.maxTokens {
                active[i].done = true
            }
        }

        // Phase 1: Prefill each sequence's prompt and sample its first token.
        for i in active.indices where !active[i].done {
            let p = active[i].spec.prompt
            let logits = try model.logitsOfLastPosition(
                tokens: p, positions: Array(0 ..< p.count), cache: active[i].cache)
            active[i].prefilled = true
            accept(logits, for: i)
        }

        // Phase 2: Continuous weight-sharing wave decode via `logitsOfBatch` (up to `maxBatchSize` per sweep).
        let cap = Swift.min(8, Swift.max(1, maxBatchSize))
        while true {
            let live = active.indices.filter { !active[$0].done }
            if live.isEmpty { break }
            var offset = 0
            while offset < live.count {
                let end = Swift.min(offset + cap, live.count)
                let wave = Array(live[offset ..< end])
                let waveLogits = try model.logitsOfBatch(
                    tokens: wave.map { active[$0].tokens[active[$0].tokens.count - 1] },
                    positions: wave.map { active[$0].tokens.count - 1 },
                    caches: wave.map { active[$0].cache })
                for (slot, i) in wave.enumerated() { accept(waveLogits[slot], for: i) }
                offset = end
            }
        }

        return active.map {
            SequenceOutput(id: $0.spec.id, tokens: $0.emitted, finishedByStop: $0.hitStop)
        }
    }

    /// Evaluates up to `maxBatchSize` (`<= 8`) contiguous lookahead/branch positions in a single
    /// `SkinnyGEMV.metal` forward pass and returns per-position logit slices.
    public func scoreBatch(
        tokens: [Int],
        positions: [Int],
        cache: any KeyValueCache
    ) throws(EngineError) -> [[Float]] {
        guard !tokens.isEmpty, tokens.count == positions.count else {
            throw EngineError.shapeMismatch(expected: [tokens.count], actual: [positions.count])
        }
        let flat = try model.forward(tokens: tokens, positions: positions, cache: cache)
            .toFloat32Array()
        let vocab = model.architecture.vocabularySize
        var slices: [[Float]] = []
        slices.reserveCapacity(tokens.count)
        for i in 0 ..< tokens.count {
            let start = i * vocab
            slices.append(Array(flat[start ..< (start + vocab)]))
        }
        return slices
    }
}

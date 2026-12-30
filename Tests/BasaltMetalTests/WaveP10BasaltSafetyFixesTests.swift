import Foundation
import Metal
import Testing

@testable import BasaltCore
@testable import BasaltMetal

@Suite("Wave P10 — Basalt P0 Safety Fixes (O_NOFOLLOW MappedFile, Transactional KV Snapshot, FastLmHead NaN Guard)")
struct WaveP10BasaltSafetyFixesTests {
    // MARK: - MappedFile O_NOFOLLOW & S_IFREG Atomicity

    @Test("MappedFile(contentsOf:allowSymlinks: false) rejects symlinks and directories atomically without TOCTOU")
    func mappedFileRejectsSymlinkWhenDisallowed() throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("basalt-mapped-nofollow-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let targetURL = dir.appendingPathComponent("shard-00001-of-00002.gguf")
        let payload = Data([0x47, 0x47, 0x55, 0x46, 0x03, 0x00, 0x00, 0x00])
        try payload.write(to: targetURL)

        let symlinkURL = dir.appendingPathComponent("shard-00002-of-00002.gguf")
        try FileManager.default.createSymbolicLink(at: symlinkURL, withDestinationURL: targetURL)

        // Regular file succeeds with allowSymlinks: false.
        let regular = try MappedFile(contentsOf: targetURL, allowSymlinks: false)
        #expect(regular.bytes == payload)

        // Symlink succeeds when allowSymlinks: true (default user alias behavior).
        let followed = try MappedFile(contentsOf: symlinkURL, allowSymlinks: true)
        #expect(followed.bytes == payload)

        // Symlink MUST be rejected atomically with O_NOFOLLOW when allowSymlinks: false.
        #expect(throws: EngineError.self) {
            _ = try MappedFile(contentsOf: symlinkURL, allowSymlinks: false)
        }

        // Non-regular file (directory) MUST be rejected by fstat S_IFREG verification.
        #expect(throws: EngineError.self) {
            _ = try MappedFile(contentsOf: dir, allowSymlinks: false)
        }
    }

    // MARK: - Transactional & Bounds-Checked MetalKeyValueCache Snapshot Restoration

    @Test(
        "MetalKeyValueCache.restorePrefixSnapshot rejects negative, oversized, and truncated snapshots without corrupting resident cache"
    )
    func kvSnapshotRestoreIsTransactionalAndBounded() throws {
        guard let backend = MetalFixtures.backend() else { return }

        let shape = try KeyValueCacheShape(
            layerCount: 2, keyValueHeadCount: 2, headDimension: 64, capacity: 32,
            storage: .none(.float16), eviction: .refuse, budgetBytes: 1 << 24)
        let cache = try MetalKeyValueCache(shape: shape, on: backend)

        // Populate a valid resident prefix so we can verify zero corruption after rejected restores.
        let initialTokens = 6
        let kVals = GraphFixtures.values(count: initialTokens * 2 * 64, seed: 701, scale: 1.0)
        let vVals = GraphFixtures.values(count: initialTokens * 2 * 64, seed: 702, scale: 1.0)
        var kTen = MutableTensor(dataType: .float32, shape: try TensorShape([2 * 64, initialTokens]))
        var vTen = MutableTensor(dataType: .float32, shape: try TensorShape([2 * 64, initialTokens]))
        kTen.withMutableSpan(of: Float.self) { dst in for i in 0 ..< kVals.count { dst[i] = kVals[i] } }
        vTen.withMutableSpan(of: Float.self) { dst in for i in 0 ..< vVals.count { dst[i] = vVals[i] } }
        for layer in 0 ..< 2 {
            try cache.append(
                keys: try kTen.view(named: "k"), values: try vTen.view(named: "v"),
                layer: layer, tokenCount: initialTokens)
        }

        let baseline = try cache.exportPrefixSnapshot(
            modelFingerprint: "p10-tx", tokens: Array(1 ... initialTokens))
        var baselineKeys = MutableTensor(dataType: .float32, shape: try TensorShape([64, initialTokens]))
        try cache.read(.keys, layer: 0, head: 0, into: &baselineKeys)
        let baselineKeyFloats = try baselineKeys.toFloat32Array()

        // 1. Negative layerLength must throw EngineError and leave resident cache untouched.
        let negativePayload = SSDPrefixCacheStore.SnapshotPayload(
            modelFingerprint: baseline.modelFingerprint,
            tokens: baseline.tokens,
            layerCount: baseline.layerCount,
            keyValueHeadCount: baseline.keyValueHeadCount,
            headDimension: baseline.headDimension,
            storageName: baseline.storageName,
            layerLengths: [-1, initialTokens],
            keyPlaneBytes: baseline.keyPlaneBytes,
            valuePlaneBytes: baseline.valuePlaneBytes)
        #expect(throws: EngineError.self) {
            try cache.restorePrefixSnapshot(negativePayload)
        }

        // 2. Oversized layerLength (> capacity) must throw EngineError and leave resident cache untouched.
        let oversizedPayload = SSDPrefixCacheStore.SnapshotPayload(
            modelFingerprint: baseline.modelFingerprint,
            tokens: baseline.tokens,
            layerCount: baseline.layerCount,
            keyValueHeadCount: baseline.keyValueHeadCount,
            headDimension: baseline.headDimension,
            storageName: baseline.storageName,
            layerLengths: [shape.capacity + 1, initialTokens],
            keyPlaneBytes: baseline.keyPlaneBytes,
            valuePlaneBytes: baseline.valuePlaneBytes)
        #expect(throws: EngineError.self) {
            try cache.restorePrefixSnapshot(oversizedPayload)
        }

        // 3. Truncated keyPlaneBytes must throw BEFORE reset(), preserving resident lengths & data.
        let truncatedPayload = SSDPrefixCacheStore.SnapshotPayload(
            modelFingerprint: baseline.modelFingerprint,
            tokens: baseline.tokens,
            layerCount: baseline.layerCount,
            keyValueHeadCount: baseline.keyValueHeadCount,
            headDimension: baseline.headDimension,
            storageName: baseline.storageName,
            layerLengths: baseline.layerLengths,
            keyPlaneBytes: Data(baseline.keyPlaneBytes.prefix(Swift.max(0, baseline.keyPlaneBytes.count - 16))),
            valuePlaneBytes: baseline.valuePlaneBytes)
        #expect(throws: EngineError.self) {
            try cache.restorePrefixSnapshot(truncatedPayload)
        }

        // 4. Incomplete recurrent fields must throw BEFORE reset().
        let halfRecurrentPayload = SSDPrefixCacheStore.SnapshotPayload(
            modelFingerprint: baseline.modelFingerprint,
            tokens: baseline.tokens,
            layerCount: baseline.layerCount,
            keyValueHeadCount: baseline.keyValueHeadCount,
            headDimension: baseline.headDimension,
            storageName: baseline.storageName,
            layerLengths: baseline.layerLengths,
            keyPlaneBytes: baseline.keyPlaneBytes,
            valuePlaneBytes: baseline.valuePlaneBytes,
            recurrentConsumed: 6,
            recurrentConvolutionBytes: nil,
            recurrentDeltaRHT8Bytes: nil)
        #expect(throws: EngineError.self) {
            try cache.restorePrefixSnapshot(halfRecurrentPayload)
        }

        // Verify resident cache survived all 4 rejected restores with zero mutation.
        #expect(cache.length(ofLayer: 0) == initialTokens)
        #expect(cache.length(ofLayer: 1) == initialTokens)
        var afterKeys = MutableTensor(dataType: .float32, shape: try TensorShape([64, initialTokens]))
        try cache.read(.keys, layer: 0, head: 0, into: &afterKeys)
        #expect(try afterKeys.toFloat32Array() == baselineKeyFloats)
    }

    // MARK: - FastLmHead NaN Upper-Bound Exact Fallback Guard

    @Test("FastLmHead.shouldVerifyCandidate never skips NaN upper bounds or NaN bestLogit")
    func fastLmHeadNaNUpperBoundAlwaysTriggersExactVerification() throws {
        // Core IEEE-754 regression: `NaN >= x` is false, whereas `!(NaN < x)` is true.
        #expect(FastLmHead.shouldVerifyCandidate(upperBound: .nan, bestLogit: 10.0))
        #expect(FastLmHead.shouldVerifyCandidate(upperBound: -100.0, bestLogit: .nan))
        #expect(FastLmHead.shouldVerifyCandidate(upperBound: .nan, bestLogit: .nan))
        #expect(FastLmHead.shouldVerifyCandidate(upperBound: .infinity, bestLogit: 10.0))
        #expect(FastLmHead.shouldVerifyCandidate(upperBound: 9.99995, bestLogit: 10.0))
        #expect(!FastLmHead.shouldVerifyCandidate(upperBound: 9.5, bestLogit: 10.0))

        // Live GPU FastLmHead check: a NaN hidden input produces NaN upper bounds, which MUST
        // trigger exact fallback over all unscreened vocabulary rows instead of silently skipping.
        guard let backend = MetalFixtures.backend() else { return }
        let dim = 32
        let vocab = 64
        let candidateCount = 8
        let weightVals = GraphFixtures.values(count: dim * vocab, seed: 911, scale: 0.5)
        var wTen = MutableTensor(dataType: .float32, shape: try TensorShape([dim, vocab]))
        wTen.withMutableSpan(of: Float.self) { dst in for i in 0 ..< weightVals.count { dst[i] = weightVals[i] } }
        let head = try FastLmHead(
            weights: try wTen.view(named: "lm_head.weight"),
            on: backend,
            candidateCount: candidateCount,
            sketchDimension: 16)

        var nanHidden = [Float](repeating: 0.1, count: dim)
        nanHidden[0] = .nan
        let res = try head.selectArgMax(hidden: nanHidden, exactFallback: true)
        #expect(res.usedExactFallback)
        #expect(res.evaluatedCandidates == vocab)
    }
}

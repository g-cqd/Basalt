public import BasaltCore
import Foundation
import Metal

extension MetalKeyValueCache {
    /// Exports the resident prefix `[0 ..< prefixLength]` of this GPU KV cache (plus any hybrid
    /// Gated DeltaNet recurrent state compressed ~4× with `RHTStateCodec`) into a portable
    /// `SSDPrefixCacheStore.SnapshotPayload` suitable for cold-SSD persistence across turns or restarts.
    public func exportPrefixSnapshot(
        modelFingerprint: String,
        tokens: [Int]
    ) throws(EngineError) -> SSDPrefixCacheStore.SnapshotPayload {
        try requireRecurrentStateIntact()
        guard kiviOffsets == nil, tqOffsets == nil else {
            throw EngineError.unsupportedQuantisation(
                "SSD prefix snapshots require uncompressed f16 or f32 MetalKeyValueCache")
        }
        let elemWidth = elementType.byteWidth
        let layerCount = shape.layerCount
        let kvHeads = shape.keyValueHeadCount
        let headDim = shape.headDimension

        var layerLengths: [Int] = []
        layerLengths.reserveCapacity(layerCount)
        var totalKeyBytes = 0
        for layer in 0 ..< layerCount {
            guard evictedCount(ofLayer: layer) == 0 else {
                throw EngineError.unsupportedArchitecture(
                    feature: "SSD snapshot of an evicted sliding window",
                    detail: "layer \(layer) already evicted \(evictedCount(ofLayer: layer)) positions")
            }
            let len = Swift.min(length(ofLayer: layer), tokens.count)
            layerLengths.append(len)
            totalKeyBytes += kvHeads * len * headDim * elemWidth
        }

        var keyData = Data(capacity: totalKeyBytes)
        var valData = Data(capacity: totalKeyBytes)
        let keyBase = unsafe planes.keys.contents()
        let valBase = unsafe planes.values.contents()
        for layer in 0 ..< layerCount {
            let len = layerLengths[layer]
            guard len > 0 else { continue }
            let runBytes = len * headDim * elemWidth
            for head in 0 ..< kvHeads {
                let byteOff = offset(layer: layer, head: head, slot: 0) * elemWidth
                unsafe keyData.append(
                    keyBase.advanced(by: byteOff).assumingMemoryBound(to: UInt8.self),
                    count: runBytes)
                unsafe valData.append(
                    valBase.advanced(by: byteOff).assumingMemoryBound(to: UInt8.self),
                    count: runBytes)
            }
        }

        var recConsumed: Int?
        var recConvBytes: Data?
        var recDeltaRHT8: Data?
        if let planes = recurrentPlanes, let store = recurrentStore, let recShape = shape.recurrent {
            try claimRecurrentStateForDevice()
            recConsumed = store.consumedTokenCount
            recConvBytes = unsafe Data(
                bytes: planes.convolution.contents(), count: planes.convolution.length)
            let totalFloats = planes.delta.length / MemoryLayout<Float>.stride
            let deltaFloats: [Float] = unsafe Array(
                UnsafeBufferPointer(
                    start: planes.delta.contents().assumingMemoryBound(to: Float.self),
                    count: totalFloats))
            let keyDim = recShape.geometry.keyHeadDimension
            let rows = totalFloats / Swift.max(keyDim, 1)
            if rows > 0, keyDim > 0 {
                let compressed = RHTStateCodec.compress(
                    deltaFloats, rows: rows, columns: keyDim)
                recDeltaRHT8 = RHTStateCodec.encodeBinary(compressed)
            }
        }

        return SSDPrefixCacheStore.SnapshotPayload(
            modelFingerprint: modelFingerprint,
            tokens: tokens,
            layerCount: layerCount,
            keyValueHeadCount: kvHeads,
            headDimension: headDim,
            storageName: "\(shape.storage)",
            layerLengths: layerLengths,
            keyPlaneBytes: keyData,
            valuePlaneBytes: valData,
            recurrentConsumed: recConsumed,
            recurrentConvolutionBytes: recConvBytes,
            recurrentDeltaRHT8Bytes: recDeltaRHT8)
    }

    /// Restores a previously exported `SSDPrefixCacheStore.SnapshotPayload` directly into this GPU
    /// `MetalKeyValueCache` (decompressing RHT-INT8 Gated DeltaNet matrices when present), leaving the
    /// cache ready to continue prefilling from `payload.tokens.count`.
    public func restorePrefixSnapshot(
        _ payload: SSDPrefixCacheStore.SnapshotPayload
    ) throws(EngineError) {
        guard kiviOffsets == nil, tqOffsets == nil else {
            throw EngineError.unsupportedQuantisation(
                "SSD prefix restore requires uncompressed f16 or f32 MetalKeyValueCache")
        }
        guard payload.layerCount == shape.layerCount,
            payload.keyValueHeadCount == shape.keyValueHeadCount,
            payload.headDimension == shape.headDimension,
            payload.storageName == "\(shape.storage)",
            payload.layerLengths.count == shape.layerCount
        else {
            throw EngineError.shapeMismatch(
                expected: [shape.layerCount, shape.keyValueHeadCount, shape.headDimension],
                actual: [payload.layerCount, payload.keyValueHeadCount, payload.headDimension])
        }
        for len in payload.layerLengths where len > shape.capacity {
            throw EngineError.cacheCapacityExceeded(requested: len, capacity: shape.capacity)
        }

        reset()
        try restoreKVPlanes(from: payload)
        try restoreRecurrentPlanes(from: payload)
    }

    private func restoreKVPlanes(
        from payload: SSDPrefixCacheStore.SnapshotPayload
    ) throws(EngineError) {
        let elemWidth = elementType.byteWidth
        let kvHeads = shape.keyValueHeadCount
        let headDim = shape.headDimension
        let keyBase = unsafe planes.keys.contents()
        let valBase = unsafe planes.values.contents()
        let keyBytes = [UInt8](payload.keyPlaneBytes)
        let valBytes = [UInt8](payload.valuePlaneBytes)
        var cursor = 0
        for layer in 0 ..< shape.layerCount {
            let len = payload.layerLengths[layer]
            guard len > 0 else { continue }
            let runBytes = len * headDim * elemWidth
            for head in 0 ..< kvHeads {
                guard cursor + runBytes <= keyBytes.count, cursor + runBytes <= valBytes.count else {
                    throw EngineError.malformedField("truncated SSD KV snapshot plane")
                }
                let byteOff = offset(layer: layer, head: head, slot: 0) * elemWidth
                keyBytes.withUnsafeBytes { raw in
                    guard let src = raw.baseAddress else { return }
                    unsafe memcpy(keyBase.advanced(by: byteOff), src.advanced(by: cursor), runBytes)
                }
                valBytes.withUnsafeBytes { raw in
                    guard let src = raw.baseAddress else { return }
                    unsafe memcpy(valBase.advanced(by: byteOff), src.advanced(by: cursor), runBytes)
                }
                cursor += runBytes
            }
            commit(layer: layer, tokenCount: len)
        }
    }

    private func restoreRecurrentPlanes(
        from payload: SSDPrefixCacheStore.SnapshotPayload
    ) throws(EngineError) {
        guard let consumed = payload.recurrentConsumed,
            let convBytes = payload.recurrentConvolutionBytes,
            let deltaRHT8 = payload.recurrentDeltaRHT8Bytes,
            let planes = recurrentPlanes, let store = recurrentStore
        else { return }
        guard convBytes.count == planes.convolution.length else {
            throw EngineError.malformedField("SSD snapshot convolution byte count mismatch")
        }
        let decodedMatrix = try RHTStateCodec.decodeBinary(deltaRHT8)
        let restoredDelta = RHTStateCodec.decompress(decodedMatrix)
        guard restoredDelta.count * MemoryLayout<Float>.stride == planes.delta.length else {
            throw EngineError.malformedField("SSD snapshot delta element count mismatch")
        }
        let convArray = [UInt8](convBytes)
        convArray.withUnsafeBytes { raw in
            guard let ptr = raw.baseAddress else { return }
            unsafe memcpy(planes.convolution.contents(), ptr, planes.convolution.length)
        }
        restoredDelta.withUnsafeBytes { raw in
            guard let ptr = raw.baseAddress else { return }
            unsafe memcpy(planes.delta.contents(), ptr, planes.delta.length)
        }
        markRestoredRecurrentDeviceState(consumed: consumed, store: store)
    }
}

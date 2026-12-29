public import BasaltCore
import Foundation
import Metal

extension MetalKeyValueCache {
    /// Exports the resident prefix `[0 ..< prefixLength]` of this GPU KV cache (supporting `float16`,
    /// `float32`, `kivi4`, `kivi2`, `tq4`, and `tq2`, plus any hybrid Gated DeltaNet recurrent state
    /// compressed ~4× with `RHTStateCodec`) into a portable `SSDPrefixCacheStore.SnapshotPayload`.
    public func exportPrefixSnapshot(
        modelFingerprint: String,
        tokens: [Int]
    ) throws(EngineError) -> SSDPrefixCacheStore.SnapshotPayload {
        try requireRecurrentStateIntact()
        let layerCount = shape.layerCount
        let kvHeads = shape.keyValueHeadCount
        let headDim = shape.headDimension

        var layerLengths: [Int] = []
        layerLengths.reserveCapacity(layerCount)
        for layer in 0 ..< layerCount {
            guard evictedCount(ofLayer: layer) == 0 else {
                throw EngineError.unsupportedArchitecture(
                    feature: "SSD snapshot of an evicted sliding window",
                    detail: "layer \(layer) already evicted \(evictedCount(ofLayer: layer)) positions")
            }
            layerLengths.append(Swift.min(length(ofLayer: layer), tokens.count))
        }

        let (keyData, valData): (Data, Data)
        if let kivi = kiviOffsets {
            (keyData, valData) = exportKIVIPlanes(kivi: kivi, layerLengths: layerLengths)
        } else if let tq = tqOffsets {
            (keyData, valData) = exportTQPlanes(tq: tq, layerLengths: layerLengths)
        } else {
            (keyData, valData) = exportFloatPlanes(layerLengths: layerLengths)
        }

        let recurrent = try exportRecurrentSnapshot()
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
            recurrentConsumed: recurrent.consumed,
            recurrentConvolutionBytes: recurrent.convolution,
            recurrentDeltaRHT8Bytes: recurrent.deltaRHT8)
    }

    /// Restores a previously exported `SSDPrefixCacheStore.SnapshotPayload` directly into this GPU
    /// `MetalKeyValueCache` (`float16`, `float32`, `kivi4`, `kivi2`, `tq4`, `tq2`, plus RHT-INT8
    /// Gated DeltaNet matrices when present), leaving the cache ready to continue from `payload.tokens.count`.
    public func restorePrefixSnapshot(
        _ payload: SSDPrefixCacheStore.SnapshotPayload
    ) throws(EngineError) {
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
        for (layer, len) in payload.layerLengths.enumerated() {
            let cap = shape.capacity(ofLayer: layer)
            if len > cap {
                throw EngineError.cacheCapacityExceeded(requested: len, capacity: cap)
            }
        }

        reset()
        if let kivi = kiviOffsets {
            try restoreKIVIPlanes(kivi: kivi, from: payload)
        } else if let tq = tqOffsets {
            try restoreTQPlanes(tq: tq, from: payload)
        } else {
            try restoreFloatPlanes(from: payload)
        }
        try restoreRecurrentPlanes(from: payload)
    }

    private func exportFloatPlanes(layerLengths: [Int]) -> (Data, Data) {
        let elemWidth = elementType.byteWidth
        let kvHeads = shape.keyValueHeadCount
        let headDim = shape.headDimension
        let totalBytes = layerLengths.reduce(0) { $0 + kvHeads * $1 * headDim * elemWidth }
        var keyData = Data(capacity: totalBytes)
        var valData = Data(capacity: totalBytes)
        let keyBase = unsafe planes.keys.contents()
        let valBase = unsafe planes.values.contents()
        for layer in 0 ..< shape.layerCount {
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
        return (keyData, valData)
    }

    private func exportKIVIPlanes(
        kivi: MetalKIVILayout.Offsets, layerLengths: [Int]
    ) -> (Data, Data) {
        let kvHeads = shape.keyValueHeadCount
        let dim = shape.headDimension
        let cap = shape.capacity
        let group = MetalKIVILayout.groupSize
        let keyBase = unsafe planes.keys.contents().assumingMemoryBound(to: UInt8.self)
        let valBase = unsafe planes.values.contents().assumingMemoryBound(to: UInt8.self)
        var keyData = Data()
        var valData = Data()
        for layer in 0 ..< shape.layerCount {
            let len = layerLengths[layer]
            guard len > 0 else { continue }
            let usedBlocks = (len + group - 1) / group
            let packedBytes = usedBlocks * dim * kivi.bytesPerChan
            let paramBytes = usedBlocks * dim * 4
            let resBytes = group * dim * 2
            let ownBytes = group * 4
            let vPackedBytes = len * kivi.bytesPerValHead
            let vParamBytes = len * kivi.headGroups * 4
            for head in 0 ..< kvHeads {
                let plane = layer * kvHeads + head
                let kpOff = plane * kivi.slotBlocks * dim * kivi.bytesPerChan
                let kmOff = kivi.keyParamsOffset + plane * kivi.slotBlocks * dim * 4
                let krOff = kivi.keyResidualOffset + plane * resBytes
                let koOff = kivi.keyOwnerOffset + plane * ownBytes
                unsafe keyData.append(keyBase.advanced(by: kpOff), count: packedBytes)
                unsafe keyData.append(keyBase.advanced(by: kmOff), count: paramBytes)
                unsafe keyData.append(keyBase.advanced(by: krOff), count: resBytes)
                unsafe keyData.append(keyBase.advanced(by: koOff), count: ownBytes)

                let vpOff = plane * cap * kivi.bytesPerValHead
                let vmOff = kivi.valParamsOffset + plane * cap * kivi.headGroups * 4
                unsafe valData.append(valBase.advanced(by: vpOff), count: vPackedBytes)
                unsafe valData.append(valBase.advanced(by: vmOff), count: vParamBytes)
            }
        }
        return (keyData, valData)
    }

    private func exportTQPlanes(
        tq: MetalTurboQuantLayout.Offsets, layerLengths: [Int]
    ) -> (Data, Data) {
        let kvHeads = shape.keyValueHeadCount
        let cap = shape.capacity
        let keyBase = unsafe planes.keys.contents().assumingMemoryBound(to: UInt8.self)
        let valBase = unsafe planes.values.contents().assumingMemoryBound(to: UInt8.self)
        var keyData = Data()
        var valData = Data()
        for layer in 0 ..< shape.layerCount {
            let len = layerLengths[layer]
            guard len > 0 else { continue }
            let packedBytes = len * tq.bytesPerSlot
            let scaleBytes = len * 2
            for head in 0 ..< kvHeads {
                let plane = layer * kvHeads + head
                let pOff = plane * cap * tq.bytesPerSlot
                let sOff = tq.scalesOffset + plane * cap * 2
                unsafe keyData.append(keyBase.advanced(by: pOff), count: packedBytes)
                unsafe keyData.append(keyBase.advanced(by: sOff), count: scaleBytes)
                unsafe valData.append(valBase.advanced(by: pOff), count: packedBytes)
                unsafe valData.append(valBase.advanced(by: sOff), count: scaleBytes)
            }
        }
        return (keyData, valData)
    }

    private func exportRecurrentSnapshot() throws(EngineError) -> (
        consumed: Int?, convolution: Data?, deltaRHT8: Data?
    ) {
        guard let planes = recurrentPlanes, let store = recurrentStore, let recShape = shape.recurrent
        else { return (nil, nil, nil) }
        try claimRecurrentStateForDevice()
        let recConvBytes = unsafe Data(
            bytes: planes.convolution.contents(), count: planes.convolution.length)
        let totalFloats = planes.delta.length / MemoryLayout<Float>.stride
        let deltaFloats: [Float] = unsafe Array(
            UnsafeBufferPointer(
                start: planes.delta.contents().assumingMemoryBound(to: Float.self),
                count: totalFloats))
        let keyDim = recShape.geometry.keyHeadDimension
        let rows = totalFloats / Swift.max(keyDim, 1)
        let recDeltaRHT8: Data? =
            (rows > 0 && keyDim > 0)
            ? RHTStateCodec.encodeBinary(
                RHTStateCodec.compress(deltaFloats, rows: rows, columns: keyDim))
            : nil
        return (store.consumedTokenCount, recConvBytes, recDeltaRHT8)
    }

    private func restoreFloatPlanes(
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

    private func restoreKIVIPlanes(
        kivi: MetalKIVILayout.Offsets, from payload: SSDPrefixCacheStore.SnapshotPayload
    ) throws(EngineError) {
        let kvHeads = shape.keyValueHeadCount
        let dim = shape.headDimension
        let cap = shape.capacity
        let group = MetalKIVILayout.groupSize
        let keyBase = unsafe planes.keys.contents()
        let valBase = unsafe planes.values.contents()
        let keyBytes = [UInt8](payload.keyPlaneBytes)
        let valBytes = [UInt8](payload.valuePlaneBytes)
        var kCursor = 0
        var vCursor = 0
        for layer in 0 ..< shape.layerCount {
            let len = payload.layerLengths[layer]
            guard len > 0 else { continue }
            let usedBlocks = (len + group - 1) / group
            let packedBytes = usedBlocks * dim * kivi.bytesPerChan
            let paramBytes = usedBlocks * dim * 4
            let resBytes = group * dim * 2
            let ownBytes = group * 4
            let vPackedBytes = len * kivi.bytesPerValHead
            let vParamBytes = len * kivi.headGroups * 4
            for head in 0 ..< kvHeads {
                guard kCursor + packedBytes + paramBytes + resBytes + ownBytes <= keyBytes.count,
                    vCursor + vPackedBytes + vParamBytes <= valBytes.count
                else {
                    throw EngineError.malformedField("truncated SSD KIVI snapshot plane")
                }
                let plane = layer * kvHeads + head
                unsafe Self.copySlice(
                    keyBytes, from: kCursor, count: packedBytes, to: keyBase,
                    offset: plane * kivi.slotBlocks * dim * kivi.bytesPerChan)
                kCursor += packedBytes
                unsafe Self.copySlice(
                    keyBytes, from: kCursor, count: paramBytes, to: keyBase,
                    offset: kivi.keyParamsOffset + plane * kivi.slotBlocks * dim * 4)
                kCursor += paramBytes
                unsafe Self.copySlice(
                    keyBytes, from: kCursor, count: resBytes, to: keyBase,
                    offset: kivi.keyResidualOffset + plane * resBytes)
                kCursor += resBytes
                unsafe Self.copySlice(
                    keyBytes, from: kCursor, count: ownBytes, to: keyBase,
                    offset: kivi.keyOwnerOffset + plane * ownBytes)
                kCursor += ownBytes

                unsafe Self.copySlice(
                    valBytes, from: vCursor, count: vPackedBytes, to: valBase,
                    offset: plane * cap * kivi.bytesPerValHead)
                vCursor += vPackedBytes
                unsafe Self.copySlice(
                    valBytes, from: vCursor, count: vParamBytes, to: valBase,
                    offset: kivi.valParamsOffset + plane * cap * kivi.headGroups * 4)
                vCursor += vParamBytes
            }
            commit(layer: layer, tokenCount: len)
        }
    }

    private func restoreTQPlanes(
        tq: MetalTurboQuantLayout.Offsets, from payload: SSDPrefixCacheStore.SnapshotPayload
    ) throws(EngineError) {
        let kvHeads = shape.keyValueHeadCount
        let cap = shape.capacity
        let keyBase = unsafe planes.keys.contents()
        let valBase = unsafe planes.values.contents()
        let keyBytes = [UInt8](payload.keyPlaneBytes)
        let valBytes = [UInt8](payload.valuePlaneBytes)
        var cursor = 0
        for layer in 0 ..< shape.layerCount {
            let len = payload.layerLengths[layer]
            guard len > 0 else { continue }
            let packedBytes = len * tq.bytesPerSlot
            let scaleBytes = len * 2
            for head in 0 ..< kvHeads {
                guard cursor + packedBytes + scaleBytes <= keyBytes.count,
                    cursor + packedBytes + scaleBytes <= valBytes.count
                else {
                    throw EngineError.malformedField("truncated SSD TurboQuant snapshot plane")
                }
                let plane = layer * kvHeads + head
                let pOff = plane * cap * tq.bytesPerSlot
                let sOff = tq.scalesOffset + plane * cap * 2
                unsafe Self.copySlice(keyBytes, from: cursor, count: packedBytes, to: keyBase, offset: pOff)
                unsafe Self.copySlice(valBytes, from: cursor, count: packedBytes, to: valBase, offset: pOff)
                cursor += packedBytes
                unsafe Self.copySlice(keyBytes, from: cursor, count: scaleBytes, to: keyBase, offset: sOff)
                unsafe Self.copySlice(valBytes, from: cursor, count: scaleBytes, to: valBase, offset: sOff)
                cursor += scaleBytes
            }
            commit(layer: layer, tokenCount: len)
        }
    }

    private static func copySlice(
        _ src: [UInt8], from cursor: Int, count: Int,
        to dst: UnsafeMutableRawPointer, offset: Int
    ) {
        guard count > 0 else { return }
        src.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            unsafe memcpy(dst.advanced(by: offset), base.advanced(by: cursor), count)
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

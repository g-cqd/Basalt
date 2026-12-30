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
            guard len >= 0 else {
                throw EngineError.malformedField(
                    "negative SSD snapshot length \(len) for layer \(layer)")
            }
            let cap = shape.capacity(ofLayer: layer)
            if len > cap {
                throw EngineError.cacheCapacityExceeded(requested: len, capacity: cap)
            }
        }

        // Validate every plane slice, destination MTLBuffer range, and recurrent payload BEFORE
        // calling `reset()` so a truncated, oversized, or corrupted snapshot leaves any existing
        // resident cache completely intact (transactional restore).
        let keyBytes = [UInt8](payload.keyPlaneBytes)
        let valBytes = [UInt8](payload.valuePlaneBytes)
        let copyPlan: [PlaneCopyOp]
        if let kivi = kiviOffsets {
            copyPlan = try planKIVIRestore(
                kivi: kivi, layerLengths: payload.layerLengths, keyCount: keyBytes.count,
                valCount: valBytes.count)
        } else if let tq = tqOffsets {
            copyPlan = try planTQRestore(
                tq: tq, layerLengths: payload.layerLengths, keyCount: keyBytes.count,
                valCount: valBytes.count)
        } else {
            copyPlan = try planFloatRestore(
                layerLengths: payload.layerLengths, keyCount: keyBytes.count,
                valCount: valBytes.count)
        }
        let preparedRecurrent = try prepareRecurrentRestore(from: payload)

        reset()
        try executeCopyPlan(copyPlan, keyBytes: keyBytes, valBytes: valBytes)
        for (layer, len) in payload.layerLengths.enumerated() where len > 0 {
            commit(layer: layer, tokenCount: len)
        }
        if let preparedRecurrent {
            applyRecurrentRestore(preparedRecurrent)
        }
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

    private struct PlaneCopyOp {
        let isKey: Bool
        let srcOffset: Int
        let dstOffset: Int
        let count: Int
    }

    private struct PreparedRecurrentRestore {
        let consumed: Int
        let convBytes: [UInt8]
        let restoredDelta: [Float]
    }

    private static func appendValidatedOp(
        _ ops: inout [PlaneCopyOp], _ op: PlaneCopyOp,
        srcCount: Int, dstLength: Int, label: String
    ) throws(EngineError) {
        try validateSliceRange(
            srcCount: srcCount, cursor: op.srcOffset, count: op.count,
            dstLength: dstLength, offset: op.dstOffset, label: label)
        ops.append(op)
    }

    private func planFloatRestore(
        layerLengths: [Int], keyCount: Int, valCount: Int
    ) throws(EngineError) -> [PlaneCopyOp] {
        let elemWidth = elementType.byteWidth
        let kvHeads = shape.keyValueHeadCount
        let headDim = shape.headDimension
        let keyBufLen = planes.keys.length
        let valBufLen = planes.values.length
        var ops: [PlaneCopyOp] = []
        var cursor = 0
        for layer in 0 ..< shape.layerCount {
            let len = layerLengths[layer]
            guard len > 0 else { continue }
            let runBytes = len * headDim * elemWidth
            for head in 0 ..< kvHeads {
                let byteOff = offset(layer: layer, head: head, slot: 0) * elemWidth
                try Self.appendValidatedOp(
                    &ops, PlaneCopyOp(isKey: true, srcOffset: cursor, dstOffset: byteOff, count: runBytes),
                    srcCount: keyCount, dstLength: keyBufLen, label: "SSD KV key snapshot plane")
                try Self.appendValidatedOp(
                    &ops, PlaneCopyOp(isKey: false, srcOffset: cursor, dstOffset: byteOff, count: runBytes),
                    srcCount: valCount, dstLength: valBufLen, label: "SSD KV value snapshot plane")
                cursor += runBytes
            }
        }
        return ops
    }

    private func planKIVIRestore(
        kivi: MetalKIVILayout.Offsets, layerLengths: [Int], keyCount: Int, valCount: Int
    ) throws(EngineError) -> [PlaneCopyOp] {
        let kvHeads = shape.keyValueHeadCount
        let dim = shape.headDimension
        let cap = shape.capacity
        let group = MetalKIVILayout.groupSize
        let keyBufLen = planes.keys.length
        let valBufLen = planes.values.length
        var ops: [PlaneCopyOp] = []
        var kCursor = 0
        var vCursor = 0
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
                try Self.appendValidatedOp(
                    &ops,
                    PlaneCopyOp(
                        isKey: true, srcOffset: kCursor,
                        dstOffset: plane * kivi.slotBlocks * dim * kivi.bytesPerChan, count: packedBytes),
                    srcCount: keyCount, dstLength: keyBufLen, label: "SSD KIVI key packed plane")
                kCursor += packedBytes
                try Self.appendValidatedOp(
                    &ops,
                    PlaneCopyOp(
                        isKey: true, srcOffset: kCursor,
                        dstOffset: kivi.keyParamsOffset + plane * kivi.slotBlocks * dim * 4, count: paramBytes),
                    srcCount: keyCount, dstLength: keyBufLen, label: "SSD KIVI key param plane")
                kCursor += paramBytes
                try Self.appendValidatedOp(
                    &ops,
                    PlaneCopyOp(
                        isKey: true, srcOffset: kCursor,
                        dstOffset: kivi.keyResidualOffset + plane * resBytes, count: resBytes),
                    srcCount: keyCount, dstLength: keyBufLen, label: "SSD KIVI key residual plane")
                kCursor += resBytes
                try Self.appendValidatedOp(
                    &ops,
                    PlaneCopyOp(
                        isKey: true, srcOffset: kCursor,
                        dstOffset: kivi.keyOwnerOffset + plane * ownBytes, count: ownBytes),
                    srcCount: keyCount, dstLength: keyBufLen, label: "SSD KIVI key owner plane")
                kCursor += ownBytes
                try Self.appendValidatedOp(
                    &ops,
                    PlaneCopyOp(
                        isKey: false, srcOffset: vCursor,
                        dstOffset: plane * cap * kivi.bytesPerValHead, count: vPackedBytes),
                    srcCount: valCount, dstLength: valBufLen, label: "SSD KIVI value packed plane")
                vCursor += vPackedBytes
                try Self.appendValidatedOp(
                    &ops,
                    PlaneCopyOp(
                        isKey: false, srcOffset: vCursor,
                        dstOffset: kivi.valParamsOffset + plane * cap * kivi.headGroups * 4, count: vParamBytes),
                    srcCount: valCount, dstLength: valBufLen, label: "SSD KIVI value param plane")
                vCursor += vParamBytes
            }
        }
        return ops
    }

    private func planTQRestore(
        tq: MetalTurboQuantLayout.Offsets, layerLengths: [Int], keyCount: Int, valCount: Int
    ) throws(EngineError) -> [PlaneCopyOp] {
        let kvHeads = shape.keyValueHeadCount
        let cap = shape.capacity
        let keyBufLen = planes.keys.length
        let valBufLen = planes.values.length
        var ops: [PlaneCopyOp] = []
        var cursor = 0
        for layer in 0 ..< shape.layerCount {
            let len = layerLengths[layer]
            guard len > 0 else { continue }
            let packedBytes = len * tq.bytesPerSlot
            let scaleBytes = len * 2
            for head in 0 ..< kvHeads {
                let plane = layer * kvHeads + head
                let pOff = plane * cap * tq.bytesPerSlot
                let sOff = tq.scalesOffset + plane * cap * 2
                try Self.appendValidatedOp(
                    &ops, PlaneCopyOp(isKey: true, srcOffset: cursor, dstOffset: pOff, count: packedBytes),
                    srcCount: keyCount, dstLength: keyBufLen, label: "SSD TurboQuant key packed plane")
                try Self.appendValidatedOp(
                    &ops, PlaneCopyOp(isKey: false, srcOffset: cursor, dstOffset: pOff, count: packedBytes),
                    srcCount: valCount, dstLength: valBufLen, label: "SSD TurboQuant value packed plane")
                cursor += packedBytes
                try Self.appendValidatedOp(
                    &ops, PlaneCopyOp(isKey: true, srcOffset: cursor, dstOffset: sOff, count: scaleBytes),
                    srcCount: keyCount, dstLength: keyBufLen, label: "SSD TurboQuant key scale plane")
                try Self.appendValidatedOp(
                    &ops, PlaneCopyOp(isKey: false, srcOffset: cursor, dstOffset: sOff, count: scaleBytes),
                    srcCount: valCount, dstLength: valBufLen, label: "SSD TurboQuant value scale plane")
                cursor += scaleBytes
            }
        }
        return ops
    }

    private func executeCopyPlan(
        _ ops: [PlaneCopyOp], keyBytes: [UInt8], valBytes: [UInt8]
    ) throws(EngineError) {
        let keyBase = unsafe planes.keys.contents()
        let valBase = unsafe planes.values.contents()
        let keyBufLen = planes.keys.length
        let valBufLen = planes.values.length
        for op in ops {
            if op.isKey {
                try unsafe Self.copySlice(
                    keyBytes, from: op.srcOffset, count: op.count,
                    to: keyBase, bufferLength: keyBufLen, offset: op.dstOffset)
            } else {
                try unsafe Self.copySlice(
                    valBytes, from: op.srcOffset, count: op.count,
                    to: valBase, bufferLength: valBufLen, offset: op.dstOffset)
            }
        }
    }

    private static func validateSliceRange(
        srcCount: Int, cursor: Int, count: Int,
        dstLength: Int, offset: Int, label: String
    ) throws(EngineError) {
        guard count >= 0, cursor >= 0, cursor <= srcCount, count <= srcCount - cursor else {
            throw EngineError.malformedField("truncated \(label)")
        }
        guard offset >= 0, offset <= dstLength, count <= dstLength - offset else {
            throw EngineError.malformedField(
                "\(label) destination range [\(offset)..<\(offset)+\(count)] exceeds buffer length \(dstLength)")
        }
    }

    private static func copySlice(
        _ src: [UInt8], from cursor: Int, count: Int,
        to dst: UnsafeMutableRawPointer, bufferLength: Int, offset: Int
    ) throws(EngineError) {
        try validateSliceRange(
            srcCount: src.count, cursor: cursor, count: count,
            dstLength: bufferLength, offset: offset, label: "SSD KV snapshot slice")
        guard count > 0 else { return }
        src.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            unsafe memcpy(dst.advanced(by: offset), base.advanced(by: cursor), count)
        }
    }

    private func prepareRecurrentRestore(
        from payload: SSDPrefixCacheStore.SnapshotPayload
    ) throws(EngineError) -> PreparedRecurrentRestore? {
        let hasAnyRecurrent =
            payload.recurrentConsumed != nil
            || payload.recurrentConvolutionBytes != nil
            || payload.recurrentDeltaRHT8Bytes != nil
        guard hasAnyRecurrent else { return nil }
        guard let consumed = payload.recurrentConsumed,
            let convBytes = payload.recurrentConvolutionBytes,
            let deltaRHT8 = payload.recurrentDeltaRHT8Bytes
        else {
            throw EngineError.malformedField("incomplete SSD recurrent snapshot fields")
        }
        guard consumed >= 0 else {
            throw EngineError.malformedField("negative SSD recurrent consumed count \(consumed)")
        }
        guard let planes = recurrentPlanes, recurrentStore != nil else { return nil }
        guard convBytes.count == planes.convolution.length else {
            throw EngineError.malformedField("SSD snapshot convolution byte count mismatch")
        }
        let decodedMatrix = try RHTStateCodec.decodeBinary(deltaRHT8)
        let restoredDelta = RHTStateCodec.decompress(decodedMatrix)
        guard restoredDelta.count * MemoryLayout<Float>.stride == planes.delta.length else {
            throw EngineError.malformedField("SSD snapshot delta element count mismatch")
        }
        return PreparedRecurrentRestore(
            consumed: consumed,
            convBytes: [UInt8](convBytes),
            restoredDelta: restoredDelta)
    }

    private func applyRecurrentRestore(_ prepared: PreparedRecurrentRestore) {
        guard let planes = recurrentPlanes, let store = recurrentStore else { return }
        prepared.convBytes.withUnsafeBytes { raw in
            guard let ptr = raw.baseAddress else { return }
            unsafe memcpy(planes.convolution.contents(), ptr, planes.convolution.length)
        }
        prepared.restoredDelta.withUnsafeBytes { raw in
            guard let ptr = raw.baseAddress else { return }
            unsafe memcpy(planes.delta.contents(), ptr, planes.delta.length)
        }
        markRestoredRecurrentDeviceState(consumed: prepared.consumed, store: store)
    }
}

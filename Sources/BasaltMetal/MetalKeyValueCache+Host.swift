import BasaltCore
import Metal

/// The host half of the device cache: the two ``KeyValueCache`` methods a caller
/// that is *not* a compiled region uses.
///
/// Both exist so that one cache serves both paths. Prefill runs the
/// per-operation path — where 211 round trips are 4% of the wall time rather
/// than 95% — and fills the cache through ``append(keys:values:layer:tokenCount:)``
/// from the host; the compiled decode region then appends to the same buffers on
/// the device. And ``read(_:layer:head:into:)`` is what makes this type
/// checkable at all: it is the only way to compare a device cache against
/// ``InMemoryKeyValueCache`` element for element.
///
/// Neither is on the decode path, which is why neither is optimised. The device
/// cache's whole purpose is that a decode step never calls them.
extension MetalKeyValueCache {
    /// Appends one step's keys and values, from the host.
    ///
    /// - Complexity: O(*tokenCount* · *kvHeads* · *headDim*). Nothing is
    ///   allocated in the cache; the two `materialisedFloat32` copies are the
    ///   caller's operands being widened.
    public func append(
        keys: TensorView, values: TensorView, layer: Int, tokenCount: Int
    ) throws(EngineError) {
        try validate(layer: layer, head: 0)
        let width = shape.keyValueHeadCount * shape.headDimension
        let expected = tokenCount * width
        guard keys.elementCount == expected, values.elementCount == expected else {
            throw EngineError.shapeMismatch(
                expected: [expected],
                actual: [keys.elementCount == expected ? values.elementCount : keys.elementCount])
        }
        let plan = try plan(layer: layer, tokenCount: tokenCount)
        let keyValues = try keys.materialisedFloat32()
        let valueValues = try values.materialisedFloat32()
        switch elementType {
        case .float16:
            scatter(keyValues, valueValues, as: Float16.self, layer: layer,
                tokenCount: tokenCount, startSlot: plan.slot)
        default:
            scatter(keyValues, valueValues, as: Float.self, layer: layer,
                tokenCount: tokenCount, startSlot: plan.slot)
        }
        commit(layer: layer, tokenCount: tokenCount)
    }

    /// Reads one head's plane, oldest position first, in the layout
    /// ``KeyValueCache`` documents.
    ///
    /// Keys come out as they are stored. **Values are transposed here**, from the
    /// position-major layout the attention kernel wants into the element-major
    /// one the protocol promises. That transpose is the price of the layout
    /// choice and it is paid on the path that does not matter: at 795 positions
    /// and three key/value heads a whole prefill's reads measured 0.2% of its
    /// wall time.
    ///
    /// - Complexity: O(*length* · *headDim*).
    public func read(
        _ plane: KeyValuePlane, layer: Int, head: Int, into destination: inout MutableTensor
    ) throws(EngineError) {
        try validate(layer: layer, head: head)
        guard destination.dataType == .float32 else {
            throw EngineError.unsupportedQuantisation(
                "key/value cache reads into f32, not \(destination.dataType.rawValue)")
        }
        let resident = length(ofLayer: layer)
        let needed = resident * shape.headDimension
        guard destination.elementCount >= needed else {
            throw EngineError.shapeMismatch(
                expected: [needed], actual: [destination.elementCount])
        }
        guard resident > 0 else { return }
        // The oldest resident position: slot zero until a rolling window has
        // wrapped, and the seam elsewhere afterwards.
        let start = oldestSlot(ofLayer: layer, resident: resident)
        switch elementType {
        case .float16:
            gather(plane, as: Float16.self, layer: layer, head: head, start: start,
                length: resident, into: &destination)
        default:
            gather(plane, as: Float.self, layer: layer, head: head, start: start,
                length: resident, into: &destination)
        }
    }

    /// Ring slot of the oldest resident position of `layer`.
    ///
    /// - Complexity: O(1).
    private func oldestSlot(ofLayer layer: Int, resident: Int) -> Int {
        // `plan(layer:tokenCount:)` reports the same quantity for the step it is
        // about to take; this is the same arithmetic against what is there now.
        (nextSlot(ofLayer: layer) + shape.capacity - resident) % shape.capacity
    }

    // MARK: - Element access

    /// Writes one step into both planes, wrapping at the end of the ring.
    ///
    /// Both planes share one offset, which is the whole benefit of storing values
    /// position-major: one index expression, two stores.
    ///
    /// - Complexity: O(*tokenCount* · *kvHeads* · *headDim*).
    private func scatter<Element: BinaryFloatingPoint>(
        _ keys: [Float], _ values: [Float], as: Element.Type, layer: Int, tokenCount: Int,
        startSlot: Int
    ) {
        let heads = shape.keyValueHeadCount
        let dimension = shape.headDimension
        let width = heads * dimension
        unsafe withPlanes(as: Element.self) { keyStore, valueStore in
            for token in 0..<tokenCount {
                let slot = (startSlot + token) % shape.capacity
                for head in 0..<heads {
                    let base = offset(layer: layer, head: head, slot: slot)
                    let source = token * width + head * dimension
                    for element in 0..<dimension {
                        unsafe keyStore[base + element] = Element(keys[source + element])
                        unsafe valueStore[base + element] = Element(values[source + element])
                    }
                }
            }
        }
    }

    /// Copies one head's plane out, unwrapping the ring.
    ///
    /// - Complexity: O(*length* · *headDim*).
    private func gather<Element: BinaryFloatingPoint>(
        _ plane: KeyValuePlane, as: Element.Type, layer: Int, head: Int, start: Int, length: Int,
        into destination: inout MutableTensor
    ) {
        let dimension = shape.headDimension
        let capacity = shape.capacity
        unsafe withPlanes(as: Element.self) { keyStore, valueStore in
            let source = unsafe plane == .keys ? keyStore : valueStore
            destination.withMutableSpan(of: Float.self) { out in
                for position in 0..<length {
                    let base = offset(
                        layer: layer, head: head, slot: (start + position) % capacity)
                    for element in 0..<dimension {
                        let value = Float(unsafe source[base + element])
                        switch plane {
                        // `[position][element]`, which is how it is stored.
                        case .keys: out[position * dimension + element] = value
                        // `[element][position]`, which is what the protocol
                        // promises and what a host reduction contracts over.
                        case .values: out[element * length + position] = value
                        }
                    }
                }
            }
        }
    }

    /// Borrows both planes as typed buffers.
    ///
    /// The one unsafe seam in this file. `storageModeShared` means the pointer is
    /// the same memory the GPU addresses, and every caller here runs either under
    /// the cache's own lock or after a `waitUntilCompleted`, so no write races a
    /// kernel.
    ///
    /// - Complexity: O(1) to establish.
    private func withPlanes<Element, R>(
        as: Element.Type, _ body: (UnsafeMutableBufferPointer<Element>,
            UnsafeMutableBufferPointer<Element>) -> R
    ) -> R {
        let count = planes.keys.length / MemoryLayout<Element>.stride
        let keyStore = unsafe planes.keys.contents().bindMemory(to: Element.self, capacity: count)
        let valueStore = unsafe planes.values.contents()
            .bindMemory(to: Element.self, capacity: count)
        return unsafe body(
            UnsafeMutableBufferPointer(start: keyStore, count: count),
            UnsafeMutableBufferPointer(start: valueStore, count: count))
    }
}

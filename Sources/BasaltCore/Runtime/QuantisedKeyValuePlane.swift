/// int8 storage for one key/value plane, with one fp16 scale per group.
///
/// **Why this exists.** At long context the cache, not the weights, is what
/// decode streams: an 8B grouped-query model at 32K holds 4.29 GB of fp16 cache
/// against roughly 4.52 GB of 4-bit weights, and decode sits at 96-104% of the
/// memory roof, so halving the cache's bit rate is very nearly a 24% cut in the
/// per-token read at that length. That is a token-rate lever of the same kind as
/// quantising the weights, and it is the only one that grows with the
/// conversation.
///
/// ### The group is one position's slice of one head, never a run of positions
///
/// This is the design decision, and it is forced rather than chosen. A cache is
/// appended one position at a time and never rewritten. If a group spanned
/// positions — the obvious choice for the value plane, whose contiguous axis
/// *is* the position axis — then every append would land inside a group whose
/// scale is not yet final, and keeping the scale correct would mean a
/// read-modify-write of the whole group on every token, with the stored int8
/// values re-rounded through a second scale each time. That is unbounded error
/// growth in exchange for a bounded byte saving.
///
/// Grouping along the *element* axis instead means an append writes only whole
/// groups, computes each scale once, and never revisits one. Nothing is
/// re-rounded, the O(1)-per-position append survives, and the cache keeps its
/// bounded-allocation guarantee.
///
/// **Group size is 32**, taken from ``QuantisationScheme/q8_0`` rather than
/// invented, which is what makes the byte accounting exact rather than
/// approximate: 32 int8 under one fp16 scale is 34 bytes, so
/// ``KeyValueCacheShape/bytesPerToken`` — which already computes
/// `q8_0.byteCount(forElements:)` — is the true footprint of this layout with no
/// change to the shape layer. 1.0625 bytes per element against fp16's 2 is a
/// **46.9%** cut in cache traffic.
///
/// The quality cost of grouping this way is real and measured rather than
/// assumed: a key vector's outliers are known to concentrate in particular
/// *channels*, so a per-channel group would quantise keys better than this
/// per-position one does. A per-channel group is a run of positions, which is
/// exactly what an append-only cache cannot maintain without the rewrite above.
/// The divergence this trade actually costs is reported by the suite rather than
/// argued about here.
///
/// ### The scale plane mirrors its data plane
///
/// Each plane's scales are laid out in the same order as the data they scale, so
/// a reduction streams both contiguously and the scale lookup adds no stride:
///
/// - keys: data `[layer][head][position][element]`, scales
///   `[layer][head][position][group]`
/// - values: data `[layer][head][element][position]`, scales
///   `[layer][head][group][position]`
///
/// A single shared scale plane would have had to pick one of those two orders
/// and pay a strided read on the other, on every token of every layer.
struct QuantisedKeyValuePlane: Sendable {
    /// Elements under one scale.
    let groupSize: Int

    /// Groups spanning one head's width. Exact — ``KeyValueCacheShape``
    /// refuses a head width that is not a whole number of blocks, because a
    /// position that straddled a group could not be written without decoding
    /// its neighbour.
    let groupsPerHead: Int

    private let shape: KeyValueCacheShape

    /// The largest magnitude an int8 code may represent.
    ///
    /// 127 and not 128: the range is used symmetrically so that zero is exactly
    /// representable, which matters because a masked or padded position is
    /// exactly zero and must dequantise back to exactly zero. `Int8.min` is
    /// therefore never produced.
    private static let maximumCode: Float = 127

    /// - Parameter shape: must carry ``QuantisationScheme/q8_0``.
    init(shape: KeyValueCacheShape) {
        self.shape = shape
        self.groupSize = Swift.max(shape.storage.blockElementCount, 1)
        self.groupsPerHead = shape.headDimension / Swift.max(shape.storage.blockElementCount, 1)
    }

    /// Scale elements one plane needs, across every layer and head.
    var scaleElementCount: Int {
        groupsPerHead * shape.capacity * shape.keyValueHeadCount * shape.layerCount
    }

    /// Scale plane extents, innermost first, mirroring `plane`'s own layout.
    func scaleShape(_ plane: KeyValuePlane) throws(EngineError) -> TensorShape {
        let outer = [shape.keyValueHeadCount, shape.layerCount]
        return switch plane {
        case .keys: try TensorShape([groupsPerHead, shape.capacity] + outer)
        case .values: try TensorShape([shape.capacity, groupsPerHead] + outer)
        }
    }

    // MARK: - Indexing

    /// Where one element of one position lives in the data plane.
    ///
    /// Identical to the unquantised layout — only the element width changes —
    /// so a quantised cache and an fp16 one address the same position the same
    /// way, and the ring arithmetic above is shared rather than duplicated.
    private func dataIndex(
        _ plane: KeyValuePlane, base: Int, slot: Int, element: Int
    ) -> Int {
        switch plane {
        case .keys: (base * shape.capacity + slot) * shape.headDimension + element
        case .values: (base * shape.headDimension + element) * shape.capacity + slot
        }
    }

    /// Where one group's scale lives, in the order that plane is streamed in.
    private func scaleIndex(
        _ plane: KeyValuePlane, base: Int, slot: Int, group: Int
    ) -> Int {
        switch plane {
        case .keys: (base * shape.capacity + slot) * groupsPerHead + group
        case .values: (base * groupsPerHead + group) * shape.capacity + slot
        }
    }

    // MARK: - Write

    /// Quantises one step of `plane` into the ring, wrapping at the end.
    ///
    /// - Parameters:
    ///   - source: `tokenCount` rows of `kvHeads * headDim`, as the projections
    ///     produce them.
    ///   - startSlot: ring slot the step's first position goes into.
    /// - Complexity: O(*tokenCount* · *kvHeads* · *headDim*), two passes over
    ///   each group — one for its magnitude, one to encode. No allocation.
    func scatter(
        _ source: [Float], plane: KeyValuePlane, into data: inout MutableTensor,
        scales: inout MutableTensor, layer: Int, tokenCount: Int, startSlot: Int
    ) {
        let heads = shape.keyValueHeadCount
        let dimension = shape.headDimension
        let capacity = shape.capacity
        let width = heads * dimension
        data.withMutableSpan(of: Int8.self) { destination in
            scales.withMutableSpan(of: Float16.self) { scaleOut in
                for token in 0..<tokenCount {
                    let slot = (startSlot + token) % capacity
                    for head in 0..<heads {
                        let base = layer * heads + head
                        let row = token * width + head * dimension
                        for group in 0..<groupsPerHead {
                            let first = group * groupSize
                            var magnitude: Float = 0
                            for offset in 0..<groupSize {
                                magnitude = Swift.max(
                                    magnitude, Swift.abs(source[row + first + offset]))
                            }
                            // Rounded to fp16 *before* the codes are computed,
                            // so the reciprocal below is the reciprocal of the
                            // scale a read will actually apply. Quantising
                            // against the fp32 scale and storing the fp16 one
                            // would put a systematic error on every element that
                            // no amount of care in the read could undo.
                            let stored = Float16(magnitude / Self.maximumCode)
                            let scale = Float(stored)
                            // A group of exact zeros has no scale; encoding it
                            // as zero codes under a zero scale reads back as
                            // exact zeros, which is what an unwritten or masked
                            // position must give.
                            let reciprocal = scale > 0 ? 1 / scale : 0
                            scaleOut[scaleIndex(plane, base: base, slot: slot, group: group)] =
                                stored
                            for offset in 0..<groupSize {
                                let element = first + offset
                                let code = (source[row + element] * reciprocal)
                                    .rounded(.toNearestOrAwayFromZero)
                                destination[
                                    dataIndex(plane, base: base, slot: slot, element: element)] =
                                    Int8(
                                        Swift.min(
                                            Swift.max(code, -Self.maximumCode), Self.maximumCode))
                            }
                        }
                    }
                }
            }
        }
    }

    // MARK: - Read

    /// Dequantises one head's plane out in oldest-first order, unwrapping the
    /// ring, into the layout ``KeyValuePlane`` documents.
    ///
    /// - Complexity: O(*length* · *headDim*).
    func gather(
        _ data: MutableTensor, scales: MutableTensor, plane: KeyValuePlane,
        layer: Int, head: Int, start: Int, length: Int, into destination: inout MutableTensor
    ) {
        let dimension = shape.headDimension
        let capacity = shape.capacity
        let base = layer * shape.keyValueHeadCount + head
        data.withSpan(of: Int8.self) { source in
            scales.withSpan(of: Float16.self) { scaleIn in
                destination.withMutableSpan(of: Float.self) { out in
                    for position in 0..<length {
                        let slot = (start + position) % capacity
                        for element in 0..<dimension {
                            let scale = Float(
                                scaleIn[
                                    scaleIndex(
                                        plane, base: base, slot: slot,
                                        group: element / groupSize)])
                            let code = Float(
                                source[dataIndex(plane, base: base, slot: slot, element: element)])
                            let to =
                                switch plane {
                                case .keys: position * dimension + element
                                case .values: element * length + position
                                }
                            out[to] = code * scale
                        }
                    }
                }
            }
        }
    }
}

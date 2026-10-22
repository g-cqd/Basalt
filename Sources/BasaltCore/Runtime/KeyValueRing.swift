/// Where an append lands in one layer's ring: `count` positions written from slot `start`, wrapping at the
/// cache's capacity.
package struct KeyValueRingSpan: Sendable {
    package let layer: Int
    package let start: Int
    package let count: Int

    package init(layer: Int, start: Int, count: Int) {
        self.layer = layer
        self.start = start
        self.count = count
    }
}

/// What a read unwraps: `length` positions of one head of one layer, oldest first, the oldest at slot `start`.
package struct KeyValueRingWindow: Sendable {
    package let layer: Int
    package let head: Int
    package let start: Int
    package let length: Int

    package init(layer: Int, head: Int, start: Int, length: Int) {
        self.layer = layer
        self.head = head
        self.start = start
        self.length = length
    }
}

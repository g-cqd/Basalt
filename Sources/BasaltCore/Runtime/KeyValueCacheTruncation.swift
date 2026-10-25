/// Shared host/device truncation policy. Lengths are resident counts; recurrent positions are absolute.
package enum KeyValueCacheTruncation {
    /// Converts an absolute end to a resident count without resurrecting an evicted prefix.
    package static func residentLength(atPosition position: Int, resident: Int, evicted: Int) throws(EngineError) -> Int
    {
        guard position >= 0, resident >= 0, evicted >= 0 else {
            throw EngineError.invalidShape(dimensions: [position, resident, evicted])
        }
        let (keeping, overflow) = position.subtractingReportingOverflow(evicted)
        guard !overflow else { throw EngineError.invalidShape(dimensions: [position, evicted]) }
        guard keeping >= 0, keeping <= resident else {
            throw EngineError.shapeMismatch(expected: [resident], actual: [keeping])
        }
        return keeping
    }

    /// Validates every slot before mutation. Recurrence is read lazily so a true KV no-op does not
    /// hand out mutable device state or discard a checkpoint. Empty KV storage cannot rewind recurrence.
    package static func validatePosition(
        _ position: Int, residents: [Int], evicted: [Int],
        recurrentPosition: @autoclosure () -> Int?
    ) throws(EngineError) -> [Int] {
        guard position >= 0, residents.count == evicted.count else {
            throw EngineError.invalidShape(dimensions: [position, residents.count, evicted.count])
        }
        var keeping: [Int] = []
        for layer in residents.indices {
            keeping.append(
                try residentLength(atPosition: position, resident: residents[layer], evicted: evicted[layer]))
        }
        if keeping.isEmpty {
            let current = recurrentPosition() ?? 0
            guard position == current else {
                throw EngineError.unsupportedArchitecture(
                    feature: "rewinding a recurrent state",
                    detail: "without KV slots a trim cannot move the recurrent position from \(current) to \(position)")
            }
        }
        guard keeping != residents else { return keeping }
        let current = recurrentPosition()
        for layer in residents.indices {
            try validate(
                keeping: keeping[layer], resident: residents[layer], evicted: evicted[layer], recurrentPosition: current
            )
        }
        return keeping
    }

    package static func validate(
        keeping length: Int, resident: Int, evicted: Int, recurrentPosition: Int?
    ) throws(EngineError) {
        guard length >= 0, length <= resident else {
            throw EngineError.shapeMismatch(expected: [resident], actual: [length])
        }
        // A true no-op cannot put either half ahead, even while layers disagree during a forward.
        guard length != resident, let recurrentPosition else { return }
        let (absoluteEnd, overflow) = evicted.addingReportingOverflow(length)
        guard evicted >= 0, !overflow else {
            throw EngineError.invalidShape(dimensions: [evicted, length])
        }
        guard absoluteEnd == recurrentPosition else {
            throw EngineError.unsupportedArchitecture(
                feature: "rewinding a recurrent state",
                detail: "the recurrent state describes \(recurrentPosition) absolute positions, but keeping "
                    + "\(length) resident after \(evicted) evicted would end at \(absoluteEnd). "
                    + "Restore the recurrent state first, or reset the cache")
        }
    }
}

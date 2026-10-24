/// Shared host/device truncation policy. Lengths are resident counts; recurrent positions are absolute.
package enum KeyValueCacheTruncation {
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

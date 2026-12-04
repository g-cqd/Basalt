import BasaltCore

extension JSONGrammar {
    /// Returns the inclusive upper index of candidate keys reachable starting from `startIndex`
    /// (every leading optional property plus the first required property after them, or the last property
    /// if all remaining properties are optional).
    private func candidateKeyEnd(start: Int, required: [Bool]) -> Int {
        var end = start
        while end < required.count - 1, !required[end] {
            end += 1
        }
        return end
    }

    func beforeKey(canClose: Bool, _ byte: UInt8, _ next: State) -> State? {
        guard case .object(let node, let startIndex)? = next.stack.last,
            case .object(let keys, let required, _) = nodes[node]
        else { return nil }
        if byte == UInt8(ascii: "}") {
            return canClose ? closed(next) : nil
        }
        guard startIndex < keys.count, byte == UInt8(ascii: "\"") else { return nil }
        let endIndex = candidateKeyEnd(start: startIndex, required: required)
        var state = next
        if startIndex == endIndex {
            state.mode = .key(offset: 1)
        } else {
            state.mode = .keyMatch(start: startIndex, end: endIndex, offset: 1)
        }
        return state
    }

    func keyByte(_ offset: Int, _ byte: UInt8, _ next: State) -> State? {
        guard case .object(let node, let index)? = next.stack.last,
            case .object(let keys, _, _) = nodes[node], byte == keys[index][offset]
        else { return nil }
        var state = next
        state.mode = offset + 1 == keys[index].count ? .afterKey : .key(offset: offset + 1)
        return state
    }

    /// Disambiguates among candidate keys `[start ... end]` (when one or more leading properties are
    /// optional) by narrowing to those whose byte at `offset` equals `byte`. Because JSON object keys
    /// are quoted (`"name"`) and distinct, no key is a prefix of another, so matching `"` at the end
    /// always resolves to a single unique property index!
    func keyMatchByte(start: Int, end: Int, offset: Int, _ byte: UInt8, _ next: State) -> State? {
        guard case .object(let node, let activeStart)? = next.stack.last,
            case .object(let keys, _, _) = nodes[node]
        else { return nil }
        // Because candidate indices `[start ... end]` may not share a contiguous prefix in arbitrary order,
        // verify the already-matched prefix `[0 ..< offset]` against `keys[activeStart]` (the first surviving
        // candidate recorded in the frame) and check `keys[i][offset] == byte`.
        let reference = keys[activeStart]
        var firstMatch: Int?
        var lastMatch = start
        var matchCount = 0
        for i in start ... end {
            let candidate = keys[i]
            guard candidate.count > offset, candidate[offset] == byte else { continue }
            var prefixMatches = true
            for p in 1 ..< offset where candidate[p] != reference[p] {
                prefixMatches = false
                break
            }
            if prefixMatches {
                firstMatch = firstMatch ?? i
                lastMatch = i
                matchCount += 1
            }
        }
        guard let first = firstMatch else { return nil }
        var state = next
        state.stack[state.stack.count - 1] = .object(node: node, index: first)
        if matchCount == 1 {
            state.mode = offset + 1 == keys[first].count ? .afterKey : .key(offset: offset + 1)
        } else {
            state.mode = .keyMatch(start: first, end: lastMatch, offset: offset + 1)
        }
        return state
    }

    func afterKey(_ byte: UInt8, _ next: State) -> State? {
        guard byte == UInt8(ascii: ":"), case .object(let node, let index)? = next.stack.last,
            case .object(_, _, let children) = nodes[node]
        else { return nil }
        var state = next
        state.mode = .value(children[index])
        return state
    }

    func arrayStart(_ byte: UInt8, _ next: State) -> State? {
        guard case .array(let node, _)? = next.stack.last,
            case .array(let item, let minimum, let maximum) = nodes[node]
        else { return nil }
        if byte == UInt8(ascii: "]") { return minimum == 0 ? closed(next) : nil }
        guard maximum >= 1 else { return nil }
        var state = next
        state.stack[state.stack.count - 1] = .array(node: node, count: 1)
        return startValue(item, byte, state)
    }

    /// The byte after a value, which the container around it decides.
    func afterValue(_ byte: UInt8, _ next: State) -> State? {
        var state = next
        switch next.stack.last {
            case .object(let node, let index)?:
                guard case .object(let keys, let required, _) = nodes[node] else { return nil }
                let nextIndex = index + 1
                let hasRemainingRequired =
                    nextIndex < required.count && required[nextIndex...].contains(true)
                if byte == UInt8(ascii: ",") {
                    guard nextIndex < keys.count else { return nil }
                    state.stack[state.stack.count - 1] = .object(node: node, index: nextIndex)
                    // After a comma, another key MUST follow (no trailing comma in JSON).
                    state.mode = .beforeKey(canClose: false)
                    return state
                }
                return byte == UInt8(ascii: "}") && !hasRemainingRequired ? closed(next) : nil
            case .array(let node, let count)?:
                guard case .array(let item, let minimum, let maximum) = nodes[node] else { return nil }
                if byte == UInt8(ascii: ",") {
                    guard count < maximum else { return nil }
                    state.stack[state.stack.count - 1] = .array(node: node, count: count + 1)
                    state.mode = .value(item)
                    return state
                }
                return byte == UInt8(ascii: "]") && count >= minimum ? closed(next) : nil
            case nil:
                return nil
        }
    }
}

import BasaltCore

extension JSONGrammar {
    func beforeKey(_ byte: UInt8, _ next: State) -> State? {
        guard case .object(let node, _)? = next.stack.last, case .object(let keys, _) = nodes[node] else {
            return nil
        }
        if keys.isEmpty { return byte == UInt8(ascii: "}") ? closed(next) : nil }
        guard byte == UInt8(ascii: "\"") else { return nil }
        var state = next
        state.mode = .key(offset: 1)
        return state
    }

    func keyByte(_ offset: Int, _ byte: UInt8, _ next: State) -> State? {
        guard case .object(let node, let index)? = next.stack.last,
            case .object(let keys, _) = nodes[node], byte == keys[index][offset]
        else { return nil }
        var state = next
        state.mode = offset + 1 == keys[index].count ? .afterKey : .key(offset: offset + 1)
        return state
    }

    func afterKey(_ byte: UInt8, _ next: State) -> State? {
        guard byte == UInt8(ascii: ":"), case .object(let node, let index)? = next.stack.last,
            case .object(_, let children) = nodes[node]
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
                guard case .object(let keys, _) = nodes[node] else { return nil }
                if byte == UInt8(ascii: ",") {
                    guard index + 1 < keys.count else { return nil }
                    state.stack[state.stack.count - 1] = .object(node: node, index: index + 1)
                    state.mode = .beforeKey
                    return state
                }
                // Every property is required, so the object may only close once the last key has a value.
                return byte == UInt8(ascii: "}") && index + 1 == keys.count ? closed(next) : nil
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

import BasaltEngine
import Foundation
import Synchronization

/// Bounded LRU store for OpenAI `/v1/responses` server-side state (`previous_response_id`, `GET`/`DELETE`).
/// Owned per router instance (no ambient global state) and strictly bounded so memory stays predictable.
final class ResponsesStore: Sendable {
    struct Entry: Sendable {
        let response: OpenAIResponsesResponse
        let turns: [BasaltEngineSession.Turn]
        var lastAccess: UInt64
    }

    private struct State: Sendable {
        var entries: [String: Entry] = [:]
        var tick: UInt64 = 0
    }

    let capacity: Int
    private let state = Mutex(State())

    init(capacity: Int = 256) {
        self.capacity = Swift.max(1, capacity)
    }

    func save(id: String, response: OpenAIResponsesResponse, turns: [BasaltEngineSession.Turn]) {
        state.withLock { s in
            s.tick &+= 1
            s.entries[id] = Entry(response: response, turns: turns, lastAccess: s.tick)
            while s.entries.count > capacity,
                let victim = s.entries.min(by: { $0.value.lastAccess < $1.value.lastAccess })?.key
            {
                s.entries.removeValue(forKey: victim)
            }
        }
    }

    func lookup(_ id: String) -> Entry? {
        state.withLock { s in
            guard var entry = s.entries[id] else { return nil }
            s.tick &+= 1
            entry.lastAccess = s.tick
            s.entries[id] = entry
            return entry
        }
    }

    @discardableResult
    func delete(_ id: String) -> Bool {
        state.withLock { $0.entries.removeValue(forKey: id) != nil }
    }

    var count: Int { state.withLock { $0.entries.count } }
}

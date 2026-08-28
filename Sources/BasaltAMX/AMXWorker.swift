import BasaltCore
import Foundation

// AMX enable bit is per thread (SIGILL if wrong thread); this proof token is minted only on the pinned worker thread and is `~Copyable`/non-`Sendable` so it cannot travel elsewhere.
struct AMXThreadToken: ~Copyable {
    fileprivate init() {}
}

// @unchecked Sendable: exactly one thread touches `work` at a time; `ready`/`finished` semaphores are the happens-before edges in both directions.
private final class JobSlot: @unchecked Sendable {
    var work: ((borrowing AMXThreadToken) -> Void)?
}

// Pinned to one dedicated thread because the AMX enable bit is per-thread and `await` can migrate a cooperative-pool thread mid-kernel; Sendable because `run(_:)` callers are serialised by an admission semaphore.
final class AMXWorker: Sendable {
    // Singleton: one AMX coprocessor block exists per cluster regardless of instance count.
    static let shared = AMXWorker()

    private let slot = JobSlot()
    private let ready = DispatchSemaphore(value: 0)
    private let finished = DispatchSemaphore(value: 0)
    private let admission = DispatchSemaphore(value: 1)

    private init() {
        let slot = slot
        let ready = ready
        let finished = finished
        let thread = Thread { Self.serve(slot: slot, ready: ready, finished: finished) }
        thread.name = "basalt.amx.worker"
        thread.qualityOfService = .userInitiated
        // Covers the kernel's 4 KiB Z tile plus a 128-byte staging buffer.
        thread.stackSize = 512 * 1024
        thread.start()
    }

    private static func serve(
        slot: JobSlot, ready: DispatchSemaphore, finished: DispatchSemaphore
    ) {
        let token = AMXThreadToken()
        while true {
            ready.wait()
            slot.work?(token)
            slot.work = nil
            finished.signal()
        }
    }

    // Caller blocks for the duration, which is what makes handing a non-`Sendable` closure to the worker thread sound.
    func run<R>(
        _ body: (borrowing AMXThreadToken) throws(EngineError) -> R
    ) throws(EngineError) -> R {
        admission.wait()
        defer { admission.signal() }
        let outcome = Outcome<R>()
        withoutActuallyEscaping(body) { escaping in
            slot.work = { token in
                do throws(EngineError) {
                    outcome.value = try escaping(token)
                } catch {
                    outcome.failure = error
                }
            }
            ready.signal()
            finished.wait()
        }
        if let failure = outcome.failure { throw failure }
        guard let value = outcome.value else {
            throw EngineError.unsupportedOperation(
                backend: "cpu.amx", operation: "worker returned without a result")
        }
        return value
    }
}

// @unchecked Sendable for the same handshake as JobSlot: written on the worker thread before `finished` is signalled, read after.
private final class Outcome<R>: @unchecked Sendable {
    var value: R?
    var failure: EngineError?
}

import BasaltCore
import Foundation

/// Evidence, carried in the type system, that the holder is executing on the
/// thread that owns an AMX enable bit.
///
/// **This exists so the threading rule is a compile error rather than a comment.**
/// The coprocessor's enable bit is per thread: an AMX instruction on a thread
/// that never executed `set` takes SIGILL, and a Swift `async` function that
/// enables it before an `await` may well resume on a different cooperative-pool
/// thread and trap on the next instruction.
///
/// Two properties together make the wrong call unwritable rather than merely
/// discouraged:
///
/// - The microkernel is reached only through ``multiply(activations:panels:rows:columns:inner:)``,
///   a method on this type, so calling it needs a value of this type.
/// - This initialiser is `fileprivate` and is called in exactly one place — the
///   body of the pinned worker thread below — and the type is `~Copyable` and
///   non-`Sendable`, so the value cannot be stored, duplicated, or sent
///   somewhere it did not come from.
///
/// The C entry point itself is walled off the same way, by Swift's *file-scoped*
/// imports: `CBasaltAMX` is imported in `AMXKernel.swift` for the microkernel and
/// nowhere else that could issue one, so no other file in this module can even
/// name it. See that file.
///
/// `~Copyable` rather than a plain marker struct so it cannot be squirrelled
/// into a property and produced later on the wrong thread, and non-`Sendable`
/// so it cannot cross an isolation boundary at all.
///
/// **It deliberately does not touch the enable bit itself**, and finding out why
/// cost a SIGILL. An earlier version took the bit in `init` and released it in
/// `deinit`, so that the worker thread "owned" it for its whole life. That traps
/// on the first kernel: the enable bit is a *state transition*, not a flag —
/// `set` on a thread that is already enabled is an illegal instruction, and so is
/// `clr` on a thread that is not. Since the lifted microkernel brackets its own
/// `set`/`clr` around one synchronous call, anything else that touches the bit
/// makes the pair unbalanced. So the bit's lifetime is exactly one kernel call,
/// and this type carries no state at all — it carries a *proof*, which is the
/// only thing that was ever needed.
struct AMXThreadToken: ~Copyable {
    fileprivate init() {}
}

/// The box a job travels in.
///
/// Unchecked because the compiler cannot see the handshake that makes it safe:
/// a submitter holds ``AMXWorker/admission``, writes the slot, signals `ready`
/// and then blocks on `finished` until the worker has run it and cleared the
/// slot. Exactly one thread touches the slot at any instant, and the two
/// semaphores are the happens-before edges in both directions.
private final class JobSlot: @unchecked Sendable {
    var work: ((borrowing AMXThreadToken) -> Void)?
}

/// One dedicated, pinned thread that runs every matrix kernel in this module.
///
/// **Why a thread of its own and not a queue or a task.** Three reasons, all of
/// them recorded measurements or verified behaviour rather than preference:
///
/// 1. *The enable bit is per thread and `await` moves threads.* The kernel takes
///    the bit and releases it inside one synchronous call, so what has to be
///    guaranteed is that the call really is synchronous and really is on a thread
///    that will not move under it. A dedicated non-cooperative thread has no
///    continuations and cannot migrate; a cooperative-pool thread with an `await`
///    anywhere near it can, and the next matrix instruction is SIGILL.
///    ``ComputeBackend``'s primitives are synchronous precisely so this can hold.
/// 2. *The block is per cluster, not per core.* Aggregate throughput measured
///    1.2x at two threads and collapsed to **0.42x at eight** as the cores
///    thrashed one shared block. A single worker is not a throttle; it is the
///    fastest configuration that was measured.
/// 3. *The efficiency cluster's block is about 8.9x weaker.* `.userInitiated`
///    keeps the worker on the performance cluster, which the cooperative pool
///    would not guarantee for work submitted at an arbitrary priority.
///
/// **Why one worker and not one per cluster.** ``HardwareProbe/performanceClusterCount``
/// is reported honestly in ``BackendCapabilities/execution`` because it is a
/// fact about the machine, but this backend drives a single cluster. Splitting a
/// GEMM's output columns across clusters is correct by construction and
/// completely unexercised on a one-cluster part, and an unverified numerical
/// path is worth less here than a slower verified one. The seam to add it is
/// this type; nothing above it would change.
///
/// ### Concurrency
/// `Sendable`. Callers of ``run(_:)`` are serialised by an admission semaphore
/// and block until their job completes, so a backend value may be shared by any
/// number of tasks and each of them still sees a synchronous call.
final class AMXWorker: Sendable {
    /// The process-wide worker, started on first use.
    ///
    /// A singleton because the thing it serialises access to is a singleton:
    /// there is one coprocessor block per cluster whether one backend value
    /// exists or fifty, and a per-instance worker would put fifty threads onto
    /// one block — the 0.42x configuration.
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
        // The kernel puts a 4 KiB Z tile and a 128-byte staging buffer on the
        // stack and recurses nowhere; the default would do, and this is stated
        // so a future kernel with a larger tile fails loudly at the constant
        // rather than quietly in a guard page.
        thread.stackSize = 512 * 1024
        thread.start()
    }

    /// The worker thread's whole life: mint the token, then serve jobs.
    ///
    /// Never returns. The thread is a process-lifetime resource like a thread
    /// pool. That is also what makes the token's scope exactly right: it is born
    /// on this thread and never leaves it, so possessing one is possessing proof
    /// of being here.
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

    /// Runs `body` on the worker thread and returns what it produced.
    ///
    /// The caller blocks for the duration, which is what makes the handoff of a
    /// non-`Sendable` closure sound and what lets ``ComputeBackend``'s
    /// synchronous primitives sit on top of a thread they do not own.
    ///
    /// - Complexity: two semaphore round trips plus whatever `body` costs. There
    ///   is no queue: a second caller waits at the admission gate rather than
    ///   piling work onto the coprocessor.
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
            // Unreachable: the worker either assigns a value or a failure before
            // signalling. Stated as a throw rather than a trap because a library
            // that traps on its own invariant takes the host down with it.
            throw EngineError.unsupportedOperation(
                backend: "cpu.amx", operation: "worker returned without a result")
        }
        return value
    }
}

/// Where a job leaves its answer.
///
/// Unchecked for the same reason as ``JobSlot``, and with the same handshake
/// behind it: written on the worker thread before `finished` is signalled, read
/// on the submitting thread after `finished` returns.
private final class Outcome<R>: @unchecked Sendable {
    var value: R?
    var failure: EngineError?
}

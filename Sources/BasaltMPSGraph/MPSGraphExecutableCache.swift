import BasaltCore
import BasaltMPS
import Foundation
import MetalPerformanceShadersGraph
import Synchronization

/// One compiled graph per shape, kept between calls.
///
/// **Why a cache is not optional here.** MPSGraph's unit of execution is an
/// `MPSGraphExecutable` compiled against fixed shapes, and compiling one is
/// orders of magnitude more expensive than running it. A transformer sees the
/// same handful of projection shapes on every layer of every token, so compiling
/// per call would mean paying a compile per matrix multiply forever. This is
/// precisely the cost ``ComputeBackend/prewarm(_:)`` exists to move out of the
/// first token the reader waits for.
///
/// The key is the shape and the precision, and nothing else: two projections with
/// the same `m`, `n`, `k` and element type are the same executable whatever the
/// weights are, because the weights are *inputs* rather than constants here.
/// (Compiling them in as constants is what took the same silicon from 5115 to
/// 9534 GFLOP/s, and it is a different design — one executable per *tensor* — that
/// belongs to a compiled-region backend, not to a per-operation one.)
///
/// ### Concurrency
/// `Sendable` by holding everything behind a `Mutex`. `MPSGraphExecutable` is not
/// annotated `Sendable`, which is why the lock is what makes storing one across
/// calls legitimate rather than merely convenient.
final class MPSGraphExecutableCache: Sendable {
    /// A compiled graph that may leave the lock's isolation region.
    ///
    /// Unchecked on a narrow argument: an executable is immutable once compiled,
    /// and encoding one to a command buffer is the only thing done with it here.
    /// Holding the mutex across the encode-and-wait instead would serialise every
    /// caller behind the GPU, which is a worse trade than an audited escape hatch
    /// confined to one type.
    struct Compiled: @unchecked Sendable {
        let executable: MPSGraphExecutable
    }

    /// What makes two requests the same executable.
    struct Key: Hashable, Sendable {
        let rows: Int
        let columns: Int
        let inner: Int
        let element: TensorDataType
    }

    private let store = Mutex([Key: Compiled]())

    /// The executable for `key`, compiling one on a miss.
    ///
    /// - Parameter build: called under the lock, so two threads that hit the same
    ///   shape at once compile it once. A compile is slow enough that the lock is
    ///   held for a while; that is still cheaper than compiling twice.
    /// - Returns: `nil` when `build` returns `nil`.
    /// - Complexity: O(1) on a hit.
    func executable(for key: Key, build: () -> Compiled?) -> Compiled? {
        store.withLock { store in
            if let existing = store[key] { return existing }
            guard let made = build() else { return nil }
            store[key] = made
            return made
        }
    }

    /// Shapes compiled so far, for tests and diagnostics.
    var count: Int { store.withLock { $0.count } }
}

extension MPSGraphExecutableCache.Key {
    /// The key an operation will look up.
    ///
    /// The element type comes from the *weights*, because that is what decides
    /// which precision the multiply runs at and therefore, on this framework,
    /// which silicon it lands on.
    init?(_ operation: OperationDescriptor) {
        guard let element = MPSElementType.of(operation.weightQuantisation) else { return nil }
        self.init(
            rows: operation.rows, columns: operation.columns, inner: operation.inner,
            element: element.element)
    }
}

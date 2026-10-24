import BasaltCore
import BasaltMPS
import Foundation
import MetalPerformanceShadersGraph
import Synchronization

/// `Sendable` by holding everything behind a `Mutex`; `MPSGraphExecutable` is not `Sendable`, so the lock is what makes storing one across calls legitimate.
final class MPSGraphExecutableCache: Sendable {
    /// `@unchecked`: an executable is immutable once compiled and only ever encoded to a command buffer here — holding the mutex across encode-and-wait instead would serialise every caller behind the GPU.
    struct Compiled: @unchecked Sendable {
        let executable: MPSGraphExecutable
    }

    struct Key: Hashable, Sendable {
        let rows: Int
        let columns: Int
        let inner: Int
        let element: TensorDataType
        let activationElement: TensorDataType
    }

    private let store = Mutex([Key: Compiled]())

    /// `build` runs under the lock, so two threads hitting the same shape at once compile it only once — a compile is slow enough that this is still cheaper than compiling twice.
    func executable(for key: Key, build: () -> Compiled?) -> Compiled? {
        store.withLock { store in
            if let existing = store[key] { return existing }
            guard let made = build() else { return nil }
            store[key] = made
            return made
        }
    }

    var count: Int { store.withLock { $0.count } }
}

extension MPSGraphExecutableCache.Key {
    init?(_ operation: OperationDescriptor) {
        guard let element = MPSElementType.of(operation.weightQuantisation) else { return nil }
        self.init(
            rows: operation.rows, columns: operation.columns, inner: operation.inner,
            element: element.element,
            activationElement: operation.activationType == .float16 ? .float16 : .float32)
    }
}

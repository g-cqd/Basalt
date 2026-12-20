import Foundation

#if canImport(Darwin)
    import Darwin
#elseif canImport(Glibc)
    import Glibc
#elseif canImport(Musl)
    import Musl
#endif

extension MappedFile {
    public func lockResident() throws(EngineError) {
        guard byteCount > 0 else { return }
        let failure: Int32? = unsafe bytes.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return nil }
            return unsafe mlock(base, raw.count) == 0 ? nil : errno
        }
        guard let failure else { return }
        throw EngineError.cannotLockMemory(
            path: path, bytes: byteCount, errno: failure, wiredBytes: Self.wiredBytes(),
            wireLimitBytes: Self.userWireLimit())
    }

    public func unlockResident() {
        guard byteCount > 0 else { return }
        unsafe bytes.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            _ = unsafe munlock(base, raw.count)
        }
    }

    public func residentBytes() -> Int {
        guard byteCount > 0 else { return 0 }
        let page = Int(getpagesize())
        #if canImport(Darwin)
            var vector = [CChar](repeating: 0, count: (byteCount + page - 1) / page)
        #else
            var vector = [UInt8](repeating: 0, count: (byteCount + page - 1) / page)
        #endif
        let ok = unsafe bytes.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return false }
            #if canImport(Darwin)
                return vector.withUnsafeMutableBufferPointer { pages in
                    guard let pages = pages.baseAddress else { return false }
                    return unsafe mincore(base, raw.count, pages) == 0
                }
            #else
                return vector.withUnsafeMutableBufferPointer { pages in
                    guard let pages = pages.baseAddress else { return false }
                    let mut = unsafe UnsafeMutableRawPointer(mutating: base)
                    return unsafe mincore(mut, raw.count, pages) == 0
                }
            #endif
        }
        guard ok else { return 0 }
        return vector.reduce(0) { $0 + Int($1 & 1) } * page
    }

    static func wiredBytes() -> Int? {
        #if canImport(Darwin)
            var stats = vm_statistics64()
            var count = mach_msg_type_number_t(
                MemoryLayout<vm_statistics64>.size / MemoryLayout<integer_t>.size)
            let result = withUnsafeMutablePointer(to: &stats) { pointer in
                unsafe pointer.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { raw in
                    unsafe host_statistics64(mach_host_self(), HOST_VM_INFO64, raw, &count)
                }
            }
            guard result == KERN_SUCCESS else { return nil }
            return Int(stats.wire_count) * Int(getpagesize())
        #else
            return nil
        #endif
    }

    static func userWireLimit() -> Int? {
        #if canImport(Darwin)
            var value: UInt64 = 0
            var size = MemoryLayout<UInt64>.size
            guard unsafe sysctlbyname("vm.user_wire_limit", &value, &size, nil, 0) == 0 else { return nil }
            return Int(value)
        #else
            return nil
        #endif
    }
}

extension ModelWeights {
    /// Locks every file the weights are mapped from (``MappedFile/lockResident()``), unlocking the ones already locked
    /// if a later one is refused. Returns the bytes locked.
    @discardableResult
    public func lockResident() throws(EngineError) -> Int {
        var locked: [MappedFile] = []
        for file in mappedFiles {
            do {
                try file.lockResident()
                locked.append(file)
            } catch {
                for done in locked { done.unlockResident() }
                throw error
            }
        }
        return locked.reduce(0) { $0 + $1.byteCount }
    }
}

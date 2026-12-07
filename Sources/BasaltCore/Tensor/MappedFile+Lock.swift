import Darwin
import Foundation

extension MappedFile {
    /// Faults the whole file in and wires it (`mlock`), so no page is evicted however hard the rest of the machine
    /// presses on memory; llama.cpp's `--mlock`.
    ///
    /// The GPU wires the pages it reads only while it holds them — Metal may let go of a resource under pressure, and
    /// the CPU paths (embedding lookups, the CPU backends) never wire at all — so without a lock a busy machine evicts
    /// weights between tokens and the next token reads them back from disk. Locked, they cost the same memory as the
    /// GPU's own wiring, because both wire the same shared pages: on an M3, locking a 1.07 GB mapping and then reading it
    /// on the GPU wired 1.07 GB in all.
    ///
    /// Locked pages count against the user wire limit (`vm.user_wire_limit`, 13.06 GB of a 16 GB M3) and stay out of
    /// every other process's reach until the file is unmapped, which unlocks them. Lock before the GPU first reads the
    /// weights: the kernel checks a lock's whole size against the limit up front, pages already wired included.
    ///
    /// - Throws: ``EngineError/cannotLockMemory(path:bytes:errno:wiredBytes:wireLimitBytes:)`` when the kernel refuses,
    ///   with what was wired and the limit, so the caller can say why.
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

    /// Releases a lock taken with ``lockResident()``; the pages stay mapped and may be evicted again.
    public func unlockResident() {
        guard byteCount > 0 else { return }
        unsafe bytes.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            _ = unsafe munlock(base, raw.count)
        }
    }

    /// Bytes of this file in RAM now, by `mincore` over the mapping.
    public func residentBytes() -> Int {
        guard byteCount > 0 else { return 0 }
        let page = Int(getpagesize())
        var vector = [CChar](repeating: 0, count: (byteCount + page - 1) / page)
        let ok = unsafe bytes.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return false }
            return vector.withUnsafeMutableBufferPointer { pages in
                guard let pages = pages.baseAddress else { return false }
                return unsafe mincore(base, raw.count, pages) == 0
            }
        }
        guard ok else { return 0 }
        return vector.reduce(0) { $0 + Int($1 & 1) } * page
    }

    /// Wired memory across the machine now (`host_statistics64`), or `nil` if the kernel would not say.
    static func wiredBytes() -> Int? {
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
    }

    /// `vm.user_wire_limit`, or `nil` if it cannot be read.
    static func userWireLimit() -> Int? {
        var value: UInt64 = 0
        var size = MemoryLayout<UInt64>.size
        guard unsafe sysctlbyname("vm.user_wire_limit", &value, &size, nil, 0) == 0 else { return nil }
        return Int(value)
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

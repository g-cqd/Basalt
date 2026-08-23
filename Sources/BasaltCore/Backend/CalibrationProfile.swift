import Foundation

/// A file of measured backend performance, keyed by backend identifier.
///
/// The engine ships with ``CalibrationProfile/appleM1`` because the machine it
/// was built on was measured exhaustively, but nothing in the core depends on
/// those numbers being right — they are data, replaceable by a file, and a
/// backend that finds no entry for itself simply declares itself unmeasured and
/// competes on capability alone.
///
/// The schema is the one the probe harness in `/tmp/mlceiling` emits: a machine
/// and OS-build banner (numbers do not survive an OS update unexamined), then
/// one ``PerformanceProfile`` per backend.
public struct CalibrationProfile: Sendable, Equatable, Codable {
    /// The machine these numbers describe, e.g. `MacBookPro17,1 / Apple M1`.
    public var machine: String

    /// The OS build, e.g. `26A5388g`. Recorded because the spread between
    /// public APIs for the same GEMM is 20x and is entirely a property of the
    /// software stack: a new build can move it without the silicon changing.
    public var osBuild: String

    /// When the probes were run, ISO 8601.
    public var capturedAt: String

    /// One entry per backend.
    public var backends: [String: PerformanceProfile]

    public init(
        machine: String, osBuild: String, capturedAt: String,
        backends: [String: PerformanceProfile]
    ) {
        self.machine = machine
        self.osBuild = osBuild
        self.capturedAt = capturedAt
        self.backends = backends
    }

    /// The profile for `identifier`, or `nil` if this machine was never
    /// measured for it.
    public subscript(identifier: BackendIdentifier) -> PerformanceProfile? {
        backends[identifier.rawValue]
    }

    /// Reads a calibration file.
    ///
    /// - Throws: ``EngineError/invalidCalibration(_:)`` for anything the
    ///   decoder rejects. A malformed calibration must not fall back silently
    ///   to the bundled numbers: that would attribute one machine's
    ///   measurements to another and the dispatcher would choose confidently
    ///   and wrongly.
    public static func load(from url: URL) throws(EngineError) -> CalibrationProfile {
        let data: Data
        do {
            data = try Data(contentsOf: url)
        } catch {
            throw EngineError.unreadableFile(path: url.path, errno: Int32((error as NSError).code))
        }
        do {
            return try JSONDecoder().decode(CalibrationProfile.self, from: data)
        } catch {
            throw EngineError.invalidCalibration("\(url.lastPathComponent): \(error)")
        }
    }

    /// Writes a calibration file, so the harness and the engine agree on the
    /// schema by construction.
    public func write(to url: URL) throws(EngineError) {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        do {
            try encoder.encode(self).write(to: url)
        } catch {
            throw EngineError.invalidCalibration("writing \(url.path): \(error)")
        }
    }
}

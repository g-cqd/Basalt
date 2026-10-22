public import Foundation

/// Measured backend performance, keyed by backend identifier; a backend absent here declares itself unmeasured and competes on capability alone.
public struct CalibrationProfile: Sendable, Equatable, Codable {
    public var machine: String

    /// Recorded because the spread between public APIs for the same GEMM is 20x — a software-stack property, not a silicon one.
    public var osBuild: String

    /// When the probes were run, ISO 8601.
    public var capturedAt: String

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

    public subscript(identifier: BackendIdentifier) -> PerformanceProfile? {
        backends[identifier.rawValue]
    }

    /// Never falls back to the bundled numbers on a bad file: that would attribute one machine's measurements to another and the dispatcher would choose confidently and wrongly.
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

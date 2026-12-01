import AemiJSON
public import Foundation

/// Measured backend performance, keyed by backend identifier; a backend absent here declares itself unmeasured and competes on capability alone.
public struct CalibrationProfile: Sendable, Equatable, Codable {
    public var machine: String

    /// The OS build that supplied this profile; numerical behaviour and performance can change between builds.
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
            return try AemiJSON.JSONDecoder().decode(CalibrationProfile.self, from: [UInt8](data))
        } catch {
            throw EngineError.invalidCalibration("\(url.lastPathComponent): \(error)")
        }
    }

    public func write(to url: URL) throws(EngineError) {
        var encoder = AemiJSON.JSONEncoder()
        encoder.prettyPrinted = true
        encoder.options.keyOrder = .sorted
        do {
            try encoder.encode(self).write(to: url)
        } catch {
            throw EngineError.invalidCalibration("writing \(url.path): \(error)")
        }
    }
}

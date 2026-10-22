// Escaping and formatting for the record this driver writes.
//
// Split from `BasaltRun.swift` so the file that runs a generation is only about
// running one.
import Foundation

/// Hand-rolled because the record is flat, the key order is meaningful when a
/// human diffs two runs, and `JSONEncoder` sorts or randomises depending on
/// options. Escaping covers what actually appears here: model text can contain
/// quotes, backslashes, newlines and control characters.
enum JSON {
    static func escape(_ string: String) -> String {
        var out = ""
        out.reserveCapacity(string.utf8.count + 2)
        for scalar in string.unicodeScalars {
            switch scalar {
                case "\"": out += "\\\""
                case "\\": out += "\\\\"
                case "\n": out += "\\n"
                case "\r": out += "\\r"
                case "\t": out += "\\t"
                default:
                    if scalar.value < 0x20 {
                        out += String(format: "\\u%04x", scalar.value)
                    } else {
                        out.unicodeScalars.append(scalar)
                    }
            }
        }
        return "\"\(out)\""
    }

    static func array(_ values: [Int]) -> String {
        "[" + values.map(String.init).joined(separator: ",") + "]"
    }

    /// Every decode step, at nanosecond resolution. The caller needs the whole
    /// distribution to take a median and an inter-quartile range; a mean
    /// computed here would throw away exactly the information that shows
    /// throttling.
    static func array(_ values: [Double]) -> String {
        "[" + values.map { String(format: "%.9f", $0) }.joined(separator: ",") + "]"
    }
}

// MARK: - Clock

/// `Duration.seconds` exists in `BasaltCore` but is internal to it, so the
/// conversion is spelled out here rather than reaching past an access control
/// boundary.
func seconds(_ duration: Duration) -> Double {
    Double(duration.components.seconds) + Double(duration.components.attoseconds) * 1e-18
}

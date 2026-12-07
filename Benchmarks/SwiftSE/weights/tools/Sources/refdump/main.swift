// Dequantises the first `count` values of each named tensor with Basalt, as JSON: the reference for the numpy decoders.
import BasaltCore
import BasaltFormats
import Foundation

let arguments = CommandLine.arguments
let weights = try GGUFFormat.load(at: URL(fileURLWithPath: arguments[1]))
let count = Int(arguments[2])!
var out: [String: [Float]] = [:]
for name in arguments.dropFirst(3) {
    let values = try weights.view(of: name).materialisedFloat32()
    out[name] = Array(values.prefix(count))
}
let data = try JSONSerialization.data(withJSONObject: out.mapValues { $0.map(Double.init) })
FileHandle.standardOutput.write(data)

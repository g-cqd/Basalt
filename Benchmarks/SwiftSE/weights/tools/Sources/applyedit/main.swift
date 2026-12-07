// Writes an edited GGUF: every `NAME=PATH` replaces tensor NAME with the raw little-endian F16 values in PATH (same
// shape as the original). Usage: applyedit SOURCE.gguf DEST.gguf NAME=PATH ...
import BasaltCore
import BasaltFormats
import Foundation

let arguments = CommandLine.arguments
let source = URL(fileURLWithPath: arguments[1])
let destination = URL(fileURLWithPath: arguments[2])
let weights = try GGUFFormat.load(at: source)
var replacements: [String: TensorView] = [:]
for pair in arguments.dropFirst(3) {
    let parts = pair.split(separator: "=", maxSplits: 1).map(String.init)
    let original = try weights.view(of: parts[0])
    let bytes = try Data(contentsOf: URL(fileURLWithPath: parts[1]))
    let descriptor = try TensorDescriptor(
        name: parts[0], shape: original.descriptor.shape, quantisation: .none(.float16), dataOffset: 0)
    guard bytes.count == descriptor.byteCount else {
        let message = "\(parts[0]): \(bytes.count) bytes, expected \(descriptor.byteCount)\n"
        FileHandle.standardError.write(Data(message.utf8))
        exit(1)
    }
    replacements[parts[0]] = try TensorView(descriptor: descriptor, bytes: bytes)
}
let start = Date()
try GGUFWriter.write(copying: source, replacing: replacements, to: destination)
let seconds = Date().timeIntervalSince(start).formatted(.number.precision(.fractionLength(1)))
print("wrote \(destination.lastPathComponent) with \(replacements.count) replaced tensor(s) in \(seconds) s")

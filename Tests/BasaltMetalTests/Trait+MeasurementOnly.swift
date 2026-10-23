import Foundation
import Testing

extension Trait where Self == ConditionTrait {
    /// For a suite that prints device time, traffic or rates and asserts nothing: skipped, with this reason in the
    /// run's report, unless `BASALT_MEASURE=1` is set. Such a suite checks no behaviour, and run inside the default gate
    /// it competes with the correctness suites for the GPU and for memory (the hybrid one maps the 9B).
    static var measurementOnly: Self {
        .enabled(
            if: ProcessInfo.processInfo.environment["BASALT_MEASURE"] == "1",
            "measurement only, no assertions: set BASALT_MEASURE=1 to run it")
    }
}

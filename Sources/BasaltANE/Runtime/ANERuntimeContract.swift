import Abysm
import CBasaltANE
import Foundation

/// Runtime Objective-C selector & signature verifier for `AppleNeuralEngine.framework` and
/// `IOSurfaceSharedEvent`, powered by `Abysm` (roadmap 0005 / ADR-0002 drift canary).
///
/// Every private Objective-C selector that `CBasaltANE` dispatches through fast `objc_msgSend` is
/// verified once against the live Objective-C runtime's method type encodings (`RuntimeClass` +
/// `Abysm` signature checking), and every resolution is recorded in `RuntimeAccess.resolutions`.
/// If a future OS build renames a class, changes a selector, or alters an argument/return encoding,
/// `verifyPrivateBridge()` surfaces the exact drifted selector before any unchecked message send runs.
public enum ANERuntimeContract {
    /// One private Objective-C selector contract audited against the live runtime.
    public struct SelectorContract: Sendable, Hashable {
        public let className: String
        public let selector: String
        public let isClassMethod: Bool
        public let required: Bool
    }

    /// Outcome of auditing all private ANE bridge selectors through `Abysm`.
    public struct AuditReport: Sendable, Equatable {
        /// Every required core selector (`_ANEInMemoryModelDescriptor`, `_ANEInMemoryModel`,
        /// `_ANERequest`, `_ANEIOSurfaceObject`) resolved with its exact expected ObjC encoding.
        public let coreBridgeValid: Bool
        /// Optional direct-evaluate fast path (`_ANEClient.doEvaluateDirectWithModel:...`) matched.
        public let directEvaluateValid: Bool
        /// Optional hardware shared-event bridge (`IOSurfaceSharedEvent`, `_ANESharedWaitEvent`,
        /// `_ANESharedSignalEvent`, `_ANESharedEvents`) matched.
        public let sharedEventsValid: Bool
        /// Human-readable descriptions of any drifted or missing selectors.
        public let failures: [String]
    }

    /// Pointer-width ObjC argument/return placeholder for out-parameters (`NSError **` / `IOSurfaceRef`)
    /// so `Abysm` checks exact ObjC runtime encodings (e.g. `^@` or `^{__IOSurface=}`).
    private struct NSErrorOutPointer: ObjCValue, BitwiseCopyable {
        var raw: UInt = 0
        static var objcEncoding: String { "^@" }
    }

    private struct IOSurfacePointer: ObjCValue, BitwiseCopyable {
        var raw: UInt = 0
        static var objcEncoding: String { "^{__IOSurface=}" }
    }

    /// Audits the full private ANE Objective-C surface through `Abysm` once `basalt_ane_probe()`
    /// has loaded `AppleNeuralEngine.framework`.
    public static func audit() -> AuditReport {
        guard basalt_ane_probe() == 0 else {
            let detail = unsafe String(cString: basalt_ane_probe_detail())
            return AuditReport(
                coreBridgeValid: false, directEvaluateValid: false, sharedEventsValid: false,
                failures: ["CBasaltANE probe failed: \(detail)"])
        }
        var coreFailures: [String] = []
        var directFailures: [String] = []
        var eventFailures: [String] = []

        verifyCoreBridge(into: &coreFailures)
        verifyDirectEvaluate(into: &directFailures)
        verifySharedEvents(into: &eventFailures)

        return AuditReport(
            coreBridgeValid: coreFailures.isEmpty,
            directEvaluateValid: directFailures.isEmpty,
            sharedEventsValid: eventFailures.isEmpty,
            failures: coreFailures + directFailures + eventFailures)
    }

    private static func verifyCoreBridge(into failures: inout [String]) {
        check("descriptor", into: &failures) {
            let cls = try RuntimeClass("_ANEInMemoryModelDescriptor")
            _ = try cls.method(
                "modelWithMILText:weights:optionsPlist:", kind: .class,
                as: ((NSData?, NSDictionary?, NSDictionary?) -> NSObject?).self)
        }
        check("inMemoryModel", into: &failures) {
            let cls = try RuntimeClass("_ANEInMemoryModel")
            _ = try cls.method(
                "inMemoryModelWithDescriptor:", kind: .class, as: ((NSObject?) -> NSObject?).self)
            _ = try cls.method("hexStringIdentifier", kind: .instance, as: (() -> String).self)
            _ = try cls.method(
                "compileWithQoS:options:error:", kind: .instance,
                as: ((UInt32, NSDictionary?, NSErrorOutPointer) -> Bool).self)
            _ = try cls.method(
                "loadWithQoS:options:error:", kind: .instance,
                as: ((UInt32, NSDictionary?, NSErrorOutPointer) -> Bool).self)
            _ = try cls.method(
                "unloadWithQoS:error:", kind: .instance,
                as: ((UInt32, NSErrorOutPointer) -> Bool).self)
            _ = try cls.method(
                "evaluateWithQoS:options:request:error:", kind: .instance,
                as: ((UInt32, NSDictionary?, NSObject?, NSErrorOutPointer) -> Bool).self)
        }
        check("request", into: &failures) {
            let cls = try RuntimeClass("_ANERequest")
            _ = try cls.method(
                "requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:",
                kind: .class,
                as: ((NSArray?, NSArray?, NSArray?, NSArray?, NSObject?, NSArray?, NSNumber?) -> NSObject?).self)
        }
        check("surfaceObject", into: &failures) {
            let cls = try RuntimeClass("_ANEIOSurfaceObject")
            _ = try cls.method(
                "objectWithIOSurface:", kind: .class, as: ((IOSurfacePointer) -> NSObject?).self)
        }
    }

    private static func verifyDirectEvaluate(into failures: inout [String]) {
        check("directEvaluate", into: &failures) {
            let modelCls = try RuntimeClass("_ANEInMemoryModel")
            _ = try modelCls.method("sharedConnection", kind: .instance, as: (() -> NSObject?).self)
            _ = try modelCls.method("model", kind: .instance, as: (() -> NSObject?).self)

            let clientCls = try RuntimeClass("_ANEClient")
            _ = try clientCls.method(
                "mapIOSurfacesWithModel:request:cacheInference:error:", kind: .instance,
                as: ((NSObject?, NSObject?, Bool, NSErrorOutPointer) -> Bool).self)
            _ = try clientCls.action(
                "unmapIOSurfacesWithModel:request:", kind: .instance,
                as: ((NSObject?, NSObject?) -> Void).self)
            _ = try clientCls.method(
                "doEvaluateDirectWithModel:options:request:qos:error:", kind: .instance,
                as: ((NSObject?, NSDictionary?, NSObject?, UInt32, NSErrorOutPointer) -> Bool).self)
        }
    }

    private static func verifySharedEvents(into failures: inout [String]) {
        check("sharedEvents", into: &failures) {
            let ioEv = try RuntimeClass("IOSurfaceSharedEvent")
            _ = try ioEv.method("eventPort", kind: .instance, as: (() -> UInt32).self)

            let waitCls = try RuntimeClass("_ANESharedWaitEvent")
            _ = try waitCls.method(
                "waitEventWithValue:sharedEvent:eventType:", kind: .class,
                as: ((UInt, NSObject?, UInt) -> NSObject?).self)

            let sigCls = try RuntimeClass("_ANESharedSignalEvent")
            _ = try sigCls.method(
                "signalEventWithValue:symbolIndex:eventType:sharedEvent:", kind: .class,
                as: ((UInt, UInt32, Int, NSObject?) -> NSObject?).self)

            let pairCls = try RuntimeClass("_ANESharedEvents")
            _ = try pairCls.method(
                "sharedEventsWithSignalEvents:waitEvents:", kind: .class,
                as: ((NSArray?, NSArray?) -> NSObject?).self)
        }
    }

    private static func check(_ label: String, into failures: inout [String], _ body: () throws -> Void) {
        do {
            try body()
        } catch {
            failures.append("\(label): \(error)")
        }
    }
}

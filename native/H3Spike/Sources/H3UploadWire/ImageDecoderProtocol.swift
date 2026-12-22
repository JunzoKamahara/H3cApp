import Darwin
import Foundation

/// The isolated image decoder's XPC interface. The app sends a read-only
/// descriptor of the uploaded original and the write end of a pipe; the
/// service writes the H3R1 header and the pixels to the pipe, closes it and
/// replies with the same request id: status 0 and the kind and size it
/// wrote, an UploadDecodeFailure code (and nothing written), or one of the
/// statuses below. It is given no path, model, project or token.
///
/// `deadline` is when the app stops waiting, on the system-wide
/// monotonic clock (decoderClockNow). A request still running then, or not
/// begun by then, ends the service process: the app tells that a request
/// it gave up on can do nothing more by seeing the process end.
@objc public protocol H3ImageDecoding {
    func decode(_ requestID: String, input: FileHandle, output: FileHandle, declaredType: String?,
                maxPixels: Int, allowWebP: Bool, deadline: UInt64,
                reply: @escaping (_ requestID: String, _ status: Int, _ kind: Int, _ width: Int, _ height: Int,
                                  _ declared: String?, _ actual: String?) -> Void)
}

public enum DecoderStatus {
    public static let decoded = 0
    /// The service is not running in its sandbox: it decodes nothing.
    public static let notSandboxed = 100
    /// The input could not be read, or was larger than an upload may be.
    public static let badInput = 101
    /// The pipe could not be written (the app stopped reading).
    public static let writeFailed = 102
}

/// The largest original the service reads (an upload is at most 32 MiB).
public let decoderMaxInputBytes = 32 << 20
/// The longest a request may take before the service ends itself.
public let decoderMaxSeconds: Double = 60

/// Now on the clock `deadline` is given on: nanoseconds since boot, the
/// same in every process and never set back.
public func decoderClockNow() -> UInt64 { clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) }

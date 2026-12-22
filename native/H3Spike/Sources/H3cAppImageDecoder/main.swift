import Darwin
import Foundation
import H3UploadDecoding
import H3UploadWire

// H3cApp's image decoder (GitHub issue #18, v1.1 rev. 3, 4.2): an XPC
// service in the app bundle, in the App Sandbox with no other rights. It
// reads an uploaded original from the descriptor it is given, decodes it as
// the app's reader would (H3UploadDecoding), and writes the pixels to the
// pipe it is given. A request still running at the app's deadline, or
// reached only after it (the process was held up), ends the process (the
// app sees it end); outside its sandbox it decodes nothing.

signal(SIGPIPE, SIG_IGN)

/// Whether this process runs in an App Sandbox container.
let sandboxed = ProcessInfo.processInfo.environment["APP_SANDBOX_CONTAINER_ID"] != nil

final class ImageDecoderService: NSObject, H3ImageDecoding, NSXPCListenerDelegate {
    func listener(_ listener: NSXPCListener, shouldAcceptNewConnection connection: NSXPCConnection) -> Bool {
        connection.exportedInterface = NSXPCInterface(with: H3ImageDecoding.self)
        connection.exportedObject = self
        connection.resume()
        return true
    }

    func decode(_ requestID: String, input: FileHandle, output: FileHandle, declaredType: String?,
                maxPixels: Int, allowWebP: Bool, deadline: UInt64,
                reply: @escaping (String, Int, Int, Int, Int, String?, String?) -> Void) {
        // At the app's deadline the whole process goes: nothing of a request
        // it gave up on can linger, and the app sees the end.
        let now = decoderClockNow()
        guard deadline > now else { _exit(3) }
        let seconds = min(Double(deadline - now) / 1e9, decoderMaxSeconds)
        let watchdog = DispatchSource.makeTimerSource(queue: .global())
        watchdog.schedule(deadline: .now() + seconds)
        watchdog.setEventHandler { _exit(3) }
        watchdog.resume()
        defer {
            watchdog.cancel()
            if decoderClockNow() >= deadline { _exit(3) }
        }

        let outputFD = output.fileDescriptor
        func finish(_ status: Int, kind: Int = 0, width: Int = 0, height: Int = 0,
                    declared: String? = nil, actual: String? = nil) {
            try? output.close()
            try? input.close()
            reply(requestID, status, kind, width, height, declared, actual)
        }
        guard sandboxed else { return finish(DecoderStatus.notSandboxed) }
        guard let data = readAll(input.fileDescriptor, limit: decoderMaxInputBytes) else {
            return finish(DecoderStatus.badInput)
        }
        let decoded: DecodedPixels
        do {
            decoded = try UploadImageDecoder.decode(data, declaredType: declaredType, maxPixels: maxPixels,
                                                    allowWebP: allowWebP)
        } catch let failure as UploadDecodeFailure {
            switch failure {
            case .typeMismatch(let declared, let actual):
                return finish(failure.code, declared: declared, actual: actual)
            case .tooManyPixels(let width, let height):
                return finish(failure.code, width: width, height: height)
            default:
                return finish(failure.code)
            }
        } catch {
            return finish(UploadDecodeFailure.unreadable.code)
        }
        let header = H3R1.header(kind: decoded.kind, width: decoded.width, height: decoded.height)
        guard writeAll(outputFD, header), writeAll(outputFD, decoded.pixels) else {
            return finish(DecoderStatus.writeFailed)
        }
        finish(DecoderStatus.decoded, kind: Int(decoded.kind.rawValue), width: decoded.width, height: decoded.height)
    }

    /// The descriptor's bytes, or nil past `limit` or on an error.
    private func readAll(_ fd: Int32, limit: Int) -> Data? {
        var data = Data()
        var chunk = [UInt8](repeating: 0, count: 1 << 20)
        while true {
            let n = chunk.withUnsafeMutableBytes { read(fd, $0.baseAddress, $0.count) }
            if n < 0 {
                if errno == EINTR { continue }
                return nil
            }
            if n == 0 { return data }
            guard data.count + n <= limit else { return nil }
            data.append(contentsOf: chunk[0 ..< n])
        }
    }

    private func writeAll(_ fd: Int32, _ data: Data) -> Bool {
        data.withUnsafeBytes { raw in
            var offset = 0
            while offset < raw.count {
                let n = write(fd, raw.baseAddress! + offset, raw.count - offset)
                if n < 0 {
                    if errno == EINTR { continue }
                    return false
                }
                offset += n
            }
            return true
        }
    }
}

let service = ImageDecoderService()
let listener = NSXPCListener.service()
listener.delegate = service
listener.resume()

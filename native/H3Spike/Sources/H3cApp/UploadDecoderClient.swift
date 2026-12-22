import Darwin
import Foundation
import H3UploadWire
import os

// The app's side of the isolated image decoder (GitHub issue #18, v1.1 rev.
// 3, 4.2). The original goes to the service as a read-only descriptor; the
// pixels come back through a pipe, read as they come - the 16-byte H3R1
// header first, checked before anything is allocated, then exactly the
// pixels it names and the end of the pipe - and count only with a reply of
// the same request id saying the same. A request that takes too long (60 s)
// is 503 at once; the service ends itself at that moment, and until the app
// has seen it end no other conversion starts. Nothing here opens the
// original as an image.

/// What the service replied.
struct DecoderReply: Sendable, Equatable {
    let requestID: String
    let status: Int
    let kind: Int
    let width: Int
    let height: Int
    let declared: String?
    let actual: String?
}

/// Whether the service process has been seen to end (its connection
/// interrupted or invalidated - the OS telling the app, not a guess).
final class DecoderEnd: @unchecked Sendable {
    private let condition = NSCondition()
    private var ended = false

    func mark() {
        condition.lock()
        ended = true
        condition.broadcast()
        condition.unlock()
    }

    /// Waits up to `seconds` for the end; whether it came.
    func wait(seconds: Double) -> Bool {
        condition.lock()
        defer { condition.unlock() }
        let deadline = Date().addingTimeInterval(seconds)
        while !ended {
            if !condition.wait(until: deadline) { return ended }
        }
        return true
    }

    var hasEnded: Bool {
        condition.lock()
        defer { condition.unlock() }
        return ended
    }
}

/// One request's reply, taken once: a late or foreign reply is dropped.
private final class ReplyBox: @unchecked Sendable {
    private let condition = NSCondition()
    private var reply: DecoderReply?
    private var transportFailed = false
    private var closed = false
    let requestID: String

    init(requestID: String) { self.requestID = requestID }

    func set(_ value: DecoderReply) {
        condition.lock()
        if !closed, reply == nil, !transportFailed, value.requestID == requestID { reply = value }
        condition.broadcast()
        condition.unlock()
    }

    func failTransport() {
        condition.lock()
        if !closed, reply == nil { transportFailed = true }
        condition.broadcast()
        condition.unlock()
    }

    /// The reply by `deadline`: .some(reply), .none for a transport failure,
    /// or nil when nothing came in time. Closed afterwards either way.
    func wait(until deadline: Date) -> DecoderReply?? {
        condition.lock()
        defer {
            closed = true
            condition.unlock()
        }
        while reply == nil, !transportFailed {
            if !condition.wait(until: deadline) { break }
        }
        if let reply { return .some(reply) }
        return transportFailed ? .some(nil) : nil
    }
}

/// One decode, whatever carries it: the XPC connection in the app, a stand-in
/// in the tests. Starting it hands over the request id, the input and the
/// pipe's write end, and how to reply or fail; `ended` says when the
/// decoder has been seen to stop.
struct DecodeExchange {
    typealias Start = (_ requestID: String, _ input: FileHandle, _ output: FileHandle,
                       _ reply: @escaping @Sendable (DecoderReply) -> Void,
                       _ transportFailed: @escaping @Sendable () -> Void) -> Void

    let timeoutSeconds: Double
    let slot: UploadDecodeSlot
    let ended: DecoderEnd

    func run(imageAt url: URL, declaredType: String?, maxPixels: Int, allowWebP: Bool,
             start: Start) throws -> DecodedPixels {
        let inputFD = open(url.path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC)
        guard inputFD >= 0 else { throw UploadDecoderError.failed("cannot open the original: \(errno)") }
        var info = stat()
        guard fstat(inputFD, &info) == 0, info.st_mode & S_IFMT == S_IFREG, info.st_size <= decoderMaxInputBytes else {
            close(inputFD)
            throw UploadDecoderError.failed("the original is not a regular file of an upload's size")
        }
        var fds: [Int32] = [-1, -1]
        guard pipe(&fds) == 0 else {
            close(inputFD)
            throw UploadDecoderError.failed("no pipe: \(errno)")
        }
        let readFD = fds[0]
        _ = fcntl(readFD, F_SETFD, FD_CLOEXEC)
        _ = fcntl(fds[1], F_SETFD, FD_CLOEXEC)
        defer { close(readFD) }
        let deadline = Date().addingTimeInterval(timeoutSeconds)
        let requestID = UUID().uuidString
        let box = ReplyBox(requestID: requestID)
        do {
            let input = FileHandle(fileDescriptor: inputFD, closeOnDealloc: true)
            let output = FileHandle(fileDescriptor: fds[1], closeOnDealloc: true)
            start(requestID, input, output, { box.set($0) }, { box.failTransport() })
            // The service has its own copies now; the pipe ends when it
            // closes its write end.
            try? input.close()
            try? output.close()
        }

        // The pipe first, before the reply.
        let received: PipeResult
        do {
            received = try readPixels(readFD, maxPixels: maxPixels, deadline: deadline)
        } catch PipeFailure.timedOut {
            throw stopped(box)
        }
        guard let replied = box.wait(until: deadline) else { throw stopped(box) }
        guard let reply = replied else { throw UploadDecoderError.unavailable }

        switch reply.status {
        case DecoderStatus.decoded:
            guard case .pixels(let header, let pixels) = received, Int(header.kind.rawValue) == reply.kind,
                  header.width == reply.width, header.height == reply.height else {
                throw UploadDecoderError.failed("the reply and the pixels disagree")
            }
            return DecodedPixels(kind: header.kind, width: header.width, height: header.height, pixels: pixels)
        default:
            guard case .nothing = received else { throw UploadDecoderError.failed("pixels with a failure") }
            if let failure = UploadDecodeFailure(code: reply.status, declared: reply.declared ?? "",
                                                 actual: reply.actual ?? "", width: reply.width, height: reply.height) {
                throw failure
            }
            throw UploadDecoderError.failed("the decoder said \(reply.status)")
        }
    }

    /// Out of time (503): the decoder ends itself at the same deadline.
    /// Until the app has seen it end, no conversion starts; one that never
    /// is seen to end keeps them all out.
    private func stopped(_ box: ReplyBox) -> UploadDecoderError {
        _ = box.wait(until: Date()) // nothing later counts
        if !ended.hasEnded {
            slot.hold()
            let ended = self.ended, slot = self.slot
            Thread.detachNewThread {
                if !ended.wait(seconds: 15) {
                    APIUploadStore.log.error("image decoder: not seen to stop; conversions wait until it is")
                }
                while !ended.wait(seconds: 3600) {}
                slot.resume()
            }
        }
        return .timedOut
    }

    enum PipeResult {
        case nothing
        case pixels((kind: UploadSourceKind, width: Int, height: Int), Data)
    }

    enum PipeFailure: Error { case timedOut }

    /// The pipe's contents: nothing at all, or a valid header and exactly
    /// the pixels it names, then its end.
    private func readPixels(_ fd: Int32, maxPixels: Int, deadline: Date) throws -> PipeResult {
        var header = Data()
        while header.count < H3R1.headerBytes {
            let chunk = try readSome(fd, max: H3R1.headerBytes - header.count, deadline: deadline)
            if chunk.isEmpty { break }
            header.append(chunk)
        }
        if header.isEmpty { return .nothing }
        guard let parsed = H3R1.parse(header, maxPixels: maxPixels) else {
            throw UploadDecoderError.failed("a header that is not one (\(header.count) bytes)")
        }
        let total = H3R1.pixelBytes(width: parsed.width, height: parsed.height)
        var pixels = Data(count: total)
        var filled = 0
        while filled < total {
            let n = try pixels.withUnsafeMutableBytes { raw in
                try readInto(fd, raw.baseAddress! + filled, total - filled, deadline: deadline)
            }
            if n == 0 { throw UploadDecoderError.failed("the pixels were cut short at \(filled) of \(total) bytes") }
            filled += n
        }
        guard try readSome(fd, max: 1, deadline: deadline).isEmpty else {
            throw UploadDecoderError.failed("more than the pixels")
        }
        return .pixels(parsed, pixels)
    }

    private func readSome(_ fd: Int32, max: Int, deadline: Date) throws -> Data {
        var buffer = [UInt8](repeating: 0, count: max)
        let n = try buffer.withUnsafeMutableBytes { try readInto(fd, $0.baseAddress!, max, deadline: deadline) }
        return Data(buffer[0 ..< n])
    }

    /// One read, waiting no later than `deadline`; 0 at the end of the pipe.
    private func readInto(_ fd: Int32, _ pointer: UnsafeMutableRawPointer, _ count: Int, deadline: Date) throws -> Int {
        while true {
            let left = deadline.timeIntervalSinceNow
            guard left > 0 else { throw PipeFailure.timedOut }
            var poller = pollfd(fd: fd, events: Int16(POLLIN), revents: 0)
            let ready = poll(&poller, 1, Int32(min(left * 1000, 1000)))
            if ready < 0 {
                if errno == EINTR { continue }
                throw UploadDecoderError.failed("poll: \(errno)")
            }
            if ready == 0 { continue }
            let n = read(fd, pointer, count)
            if n < 0 {
                if errno == EINTR || errno == EAGAIN { continue }
                throw UploadDecoderError.failed("read: \(errno)")
            }
            return n
        }
    }
}

/// The decoder service bundled with the app, over XPC.
final class UploadDecoderClient: UploadPixelSource, @unchecked Sendable {
    /// The service's folder name in Contents/XPCServices.
    static let bundleName = "H3cAppImageDecoder.xpc"
    /// Its bundle id: the app's, then ".image-decoder".
    static func serviceName(forApp bundleID: String) -> String { bundleID + ".image-decoder" }

    /// The service in this app's bundle, or nil (swift run, a bare
    /// executable, a bundle without it).
    static let bundled: UploadDecoderClient? = {
        guard let appID = Bundle.main.bundleIdentifier else { return nil }
        let url = Bundle.main.bundleURL.appendingPathComponent("Contents/XPCServices/\(bundleName)")
        guard let service = Bundle(url: url), service.bundleIdentifier == serviceName(forApp: appID),
              let executable = service.executableURL, FileManager.default.isExecutableFile(atPath: executable.path) else {
            return nil
        }
        return UploadDecoderClient(serviceName: serviceName(forApp: appID))
    }()

    let serviceName: String
    var slot = UploadDecodeSlot.shared
    var timeoutSeconds: Double = 60

    init(serviceName: String) { self.serviceName = serviceName }

    func decode(imageAt url: URL, declaredType: String?, maxPixels: Int, allowWebP: Bool) throws -> DecodedPixels {
        let connection = NSXPCConnection(serviceName: serviceName)
        connection.remoteObjectInterface = NSXPCInterface(with: H3ImageDecoding.self)
        let ended = DecoderEnd()
        connection.interruptionHandler = { ended.mark() }
        connection.invalidationHandler = { ended.mark() }
        connection.resume()
        let exchange = DecodeExchange(timeoutSeconds: timeoutSeconds, slot: slot, ended: ended)
        // The service's own end comes at the same moment as the app stops
        // waiting (DecodeExchange's deadline, set a moment earlier).
        let deadline = decoderClockNow() + UInt64(timeoutSeconds * 1e9)
        do {
            let pixels = try exchange.run(imageAt: url, declaredType: declaredType, maxPixels: maxPixels,
                                          allowWebP: allowWebP) { requestID, input, output, reply, failed in
                let proxy = connection.remoteObjectProxyWithErrorHandler { _ in failed() } as? H3ImageDecoding
                guard let proxy else { return failed() }
                proxy.decode(requestID, input: input, output: output, declaredType: declaredType, maxPixels: maxPixels,
                             allowWebP: allowWebP, deadline: deadline) { id, status, kind, w, h, d, a in
                    reply(DecoderReply(requestID: id, status: status, kind: kind, width: w, height: h,
                                       declared: d, actual: a))
                }
            }
            connection.invalidate()
            return pixels
        } catch UploadDecoderError.timedOut {
            // Not seen to end yet: the connection stays until it is, since
            // invalidating it now would hide the end.
            if ended.hasEnded {
                connection.invalidate()
            } else {
                Thread.detachNewThread {
                    while !ended.wait(seconds: 3600) {}
                    connection.invalidate()
                }
            }
            throw UploadDecoderError.timedOut
        } catch {
            connection.invalidate()
            throw error
        }
    }
}

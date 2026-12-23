import CH3
import Foundation

// Text conditioning computed elsewhere (ComfyUI, GitHub issue #19), sent with
// a generation as multipart/form-data: a JSON part "params" and a safetensors
// part "positive_conditioning" (BF16 [rows, 5120], optional U8 tags, fixed
// metadata). The body is read into memory - bounded, and at most
// `maxConcurrent` at once - checked strictly by the engine's own reader
// (h3_text_rows_parse), and dropped: only the checked rows, their tags and
// digest are kept, and no file is written.

/// Checked rows: what the engine reads (h3_params.external_text_*).
struct ExternalTextRows: Sendable, Equatable {
    /// BF16, little-endian, [rows, width].
    let values: Data
    /// U8 [rows]; every tag 1 when the file had none.
    let tags: Data
    let rows: Int
    let sourceProfile: String
    /// SHA-256 (hex) of the normalized rows (h3_text_rows_digest): the same
    /// rows give the same digest however the file was laid out, tags given
    /// or left out.
    let sha256: String

    static let width = Int(H3_EXTERNAL_TEXT_WIDTH)
    static let maxRows = Int(H3_EXTERNAL_TEXT_MAX_ROWS)
    static let formatVersion = H3_EXTERNAL_TEXT_FORMAT_VERSION
    static let targetSpace = H3_EXTERNAL_TEXT_TARGET_SPACE
    static let sourceProfiles = [H3_EXTERNAL_TEXT_SOURCE_QWEN3_VL_32B]
    /// The largest header the reader takes.
    static let maxHeaderBytes = 256 << 10
    /// The largest file: 8 bytes of length, the header, the rows and tags.
    static let maxFileBytes = 8 + maxHeaderBytes + maxRows * width * 2 + maxRows

    /// The rows in a safetensors file held in memory, or why it was refused.
    static func parse(_ data: Data) -> Result<ExternalTextRows, ExternalConditioningError> {
        var parsed = h3_text_rows()
        var message = [CChar](repeating: 0, count: 512)
        let ok = data.withUnsafeBytes { raw in
            h3_text_rows_parse(raw.baseAddress, raw.count, &parsed, &message, message.count)
        }
        guard ok == 1, let values = parsed.values, let tags = parsed.tags else {
            h3_text_rows_free(&parsed)
            return .failure(.invalidConditioning(String(cString: message)))
        }
        defer { h3_text_rows_free(&parsed) }
        let rows = parsed.rows
        let source = withUnsafeBytes(of: parsed.source) { String(cString: $0.bindMemory(to: CChar.self).baseAddress!) }
        let digest = withUnsafeBytes(of: parsed.digest) { String(cString: $0.bindMemory(to: CChar.self).baseAddress!) }
        return .success(ExternalTextRows(values: Data(bytes: values, count: rows * width * 2),
                                         tags: Data(bytes: tags, count: rows),
                                         rows: rows, sourceProfile: source, sha256: digest))
    }

    /// What a record or an answer says of them (never the rows themselves).
    var summary: [String: Any] {
        ["sha256": sha256, "rows": rows, "source_profile": sourceProfile,
         "target_space": Self.targetSpace, "format_version": Self.formatVersion]
    }
}

/// Why a generation with external conditioning was refused before it got to
/// the generation itself.
enum ExternalConditioningError: Error, Equatable {
    case invalidConditioning(String)
    case invalidParams(String)

    var response: HTTPResponse {
        switch self {
        case .invalidConditioning(let reason):
            return .error(400, "positive_conditioning: \(reason)", code: "invalid_conditioning")
        case .invalidParams(let reason):
            return .error(400, "params: \(reason)", code: "invalid_params")
        }
    }
}

/// A generation as received: its settings (a JSON object, as sent; read by
/// the generation itself) and its checked rows.
struct ExternalGenerateSubmission: Sendable {
    let params: Data
    let rows: ExternalTextRows
}

/// The limits of the receiving.
struct ExternalConditioningLimits: Sendable {
    /// The JSON part.
    var maxParamsBytes = 1 << 20
    /// The safetensors part.
    var maxConditioningBytes = ExternalTextRows.maxFileBytes
    /// The whole body: both parts and the framing around them.
    var maxBodyBytes = ExternalTextRows.maxFileBytes + (1 << 20) + (64 << 10)
    /// Bodies received or checked at once (each held in memory).
    var maxConcurrent = 2
    /// How long the body may stall, and take in all.
    var idleTimeoutSeconds = 20
    var bodyTimeoutSeconds = 120
    /// The largest head such a request may have.
    var maxHeadBytes = 16 << 10

    static let paramsTypes: Set<String> = ["application/json"]
    static let conditioningTypes: Set<String> = ["application/octet-stream", "application/x-safetensors"]

    var partSpecs: [MultipartPartSpec] {
        [MultipartPartSpec(name: "params", required: true, maxBytes: maxParamsBytes, contentTypes: Self.paramsTypes),
         MultipartPartSpec(name: "positive_conditioning", required: true, maxBytes: maxConditioningBytes,
                           contentTypes: Self.conditioningTypes)]
    }
}

/// Room for bodies being received: at most `limit` at once, never waited for.
final class ExternalIntakeSlots: @unchecked Sendable {
    private let lock = NSLock()
    private var taken = 0

    func tryAcquire(limit: Int) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        guard taken < limit else { return false }
        taken += 1
        return true
    }

    func release() {
        lock.lock()
        taken -= 1
        lock.unlock()
    }

    var count: Int {
        lock.lock()
        defer { lock.unlock() }
        return taken
    }
}

/// POST /api/generate as multipart/form-data, run on the connection's own
/// thread once the head has passed the server's checks (host, origin,
/// token): the body is read into memory, its two parts found, the params
/// checked to be a JSON object and the conditioning checked by the engine's
/// reader; then - if the token still holds and nothing new is refused now -
/// `submit` takes it and answers. The body is dropped on every way out.
struct ExternalGenerateEndpoint: Sendable {
    var limits = ExternalConditioningLimits()
    let slots: ExternalIntakeSlots
    /// Whether the request's token is (still) the one accepted.
    let isAuthorized: @Sendable (HTTPRequestHead) -> Bool
    /// Why nothing new is taken now (the server stopping, the app getting
    /// ready to update), or nil.
    let refusalReason: @Sendable () -> String?
    /// Takes the checked generation and answers.
    let submit: @Sendable (ExternalGenerateSubmission, HTTPRequestHead) -> HTTPResponse

    var route: HTTPServer.StreamRoute {
        HTTPServer.StreamRoute(method: "POST", path: "/api/generate", maxHeadBytes: limits.maxHeadBytes,
                               accepts: { HTTPServer.isMultipart($0) },
                               handle: { head, body in self.handle(head, body) })
    }

    func handle(_ head: HTTPRequestHead, _ body: HTTPBodyReader) -> HTTPResponse? {
        if let reason = refusalReason() { return .error(503, reason, code: "unavailable") }
        let boundary: String
        do {
            boundary = try MultipartForm.boundary(ofContentType: head.headers["content-type"] ?? "")
        } catch let error as MultipartError {
            return error.response
        } catch {
            return .error(400, "malformed Content-Type")
        }
        guard body.length > 0 else { return MultipartError.malformed("the body is empty").response }
        guard body.length <= limits.maxBodyBytes else {
            return .error(413, "the body may be at most \(limits.maxBodyBytes) bytes", code: "body_too_large")
        }
        guard slots.tryAcquire(limit: limits.maxConcurrent) else {
            return .error(429, "other conditioning is being received; try again shortly", code: "intake_busy")
        }
        defer { slots.release() }

        let submission: ExternalGenerateSubmission
        do {
            body.sendContinueIfNeeded()
            var data = Data()
            data.reserveCapacity(body.length)
            try body.read(idleTimeout: .seconds(limits.idleTimeoutSeconds),
                          totalTimeout: .seconds(limits.bodyTimeoutSeconds)) { data.append($0) }
            switch Self.check(data, boundary: boundary, limits: limits) {
            case .success(let checked): submission = checked
            case .failure(let refusal): return refusal.response
            }
        } catch BodyReadFailure.timeout {
            return .error(408, "the request took too long to arrive", code: "body_timeout")
        } catch {
            return nil // the client is gone
        }

        // A token replaced or a server stopped meanwhile takes nothing.
        guard isAuthorized(head) else { return APIToken.unauthorizedResponse() }
        if let reason = refusalReason() { return .error(503, reason, code: "unavailable") }
        return submit(submission, head)
    }

    /// The body's parts, checked: the params a JSON object, the rows read by
    /// the engine's reader.
    static func check(_ body: Data, boundary: String,
                      limits: ExternalConditioningLimits) -> Result<ExternalGenerateSubmission, HTTPRefusal> {
        let parts: [String: MultipartNamedPart]
        do {
            parts = try MultipartForm.namedParts(in: body, boundary: boundary, specs: limits.partSpecs)
        } catch let error as MultipartError {
            return .failure(HTTPRefusal(error.response))
        } catch let error as MultipartPartError {
            return .failure(HTTPRefusal(error.response))
        } catch {
            return .failure(HTTPRefusal(.error(400, "malformed multipart body", code: "malformed_multipart")))
        }
        guard let params = parts["params"], let conditioning = parts["positive_conditioning"] else {
            return .failure(HTTPRefusal(MultipartPartError.missing("params").response))
        }
        guard let object = try? JSONSerialization.jsonObject(with: params.data), object is [String: Any] else {
            return .failure(HTTPRefusal(ExternalConditioningError.invalidParams("not a JSON object").response))
        }
        switch ExternalTextRows.parse(conditioning.data) {
        case .success(let rows): return .success(ExternalGenerateSubmission(params: params.data, rows: rows))
        case .failure(let error): return .failure(HTTPRefusal(error.response))
        }
    }
}

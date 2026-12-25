import CH3
import H3Engine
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
    /// The "latent" part (P2-4): the latents to regenerate from, checked.
    var latents: H3Latents? = nil
}

/// The limits of the receiving.
struct ExternalConditioningLimits: Sendable {
    /// The JSON part.
    var maxParamsBytes = 1 << 20
    /// The safetensors part.
    var maxConditioningBytes = ExternalTextRows.maxFileBytes
    /// The optional latents to regenerate from (P2-4).
    var maxLatentBytes = LatentDecodeLimits.largestLatentFile
    /// The whole body: the parts and the framing around them.
    var maxBodyBytes = ExternalTextRows.maxFileBytes + LatentDecodeLimits.largestLatentFile + (1 << 20) + (64 << 10)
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
                           contentTypes: Self.conditioningTypes),
         MultipartPartSpec(name: "latent", required: false, maxBytes: maxLatentBytes,
                           contentTypes: LatentDecodeLimits.latentTypes)]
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
        MultipartIntake(maxBodyBytes: limits.maxBodyBytes, maxConcurrent: limits.maxConcurrent,
                        idleTimeoutSeconds: limits.idleTimeoutSeconds, bodyTimeoutSeconds: limits.bodyTimeoutSeconds,
                        slots: slots, isAuthorized: isAuthorized, refusalReason: refusalReason)
            .receive(head, body) { data, boundary in
                switch Self.check(data, boundary: boundary, limits: limits) {
                case .success(let checked): return .success { submit(checked, head) }
                case .failure(let refusal): return .failure(refusal)
                }
            }
    }

    /// The body's parts, checked: the params a JSON object, the rows read by
    /// the engine's reader.
    static func check(_ body: Data, boundary: String,
                      limits: ExternalConditioningLimits) -> Result<ExternalGenerateSubmission, HTTPRefusal> {
        let parts: [String: MultipartNamedPart]
        switch MultipartIntake.parts(body, boundary: boundary, specs: limits.partSpecs) {
        case .success(let found): parts = found
        case .failure(let refusal): return .failure(refusal)
        }
        guard let params = parts["params"], let conditioning = parts["positive_conditioning"] else {
            return .failure(HTTPRefusal(MultipartPartError.missing("params").response))
        }
        guard let object = try? JSONSerialization.jsonObject(with: params.data), object is [String: Any] else {
            return .failure(HTTPRefusal(ExternalConditioningError.invalidParams("not a JSON object").response))
        }
        let rows: ExternalTextRows
        switch ExternalTextRows.parse(conditioning.data) {
        case .success(let parsed): rows = parsed
        case .failure(let error): return .failure(HTTPRefusal(error.response))
        }
        var latents: H3Latents?
        if let latent = parts["latent"] {
            switch H3Latents.parse(latent.data) {
            case .success(let parsed): latents = parsed
            case .failure(let error):
                return .failure(HTTPRefusal(.error(400, "latent: \(error.message)", code: "invalid_latents")))
            }
        }
        return .success(ExternalGenerateSubmission(params: params.data, rows: rows, latents: latents))
    }
}

/// A multipart body received on the connection's own thread (POST
/// /api/generate with conditioning, POST /api/decode): bounded, at most
/// `maxConcurrent` at once, read into memory and never written to disk,
/// checked while its slot is held, then - if the token still holds and
/// nothing new is refused now - answered. The body is dropped on every way
/// out.
struct MultipartIntake: Sendable {
    var maxBodyBytes: Int
    var maxConcurrent: Int
    var idleTimeoutSeconds: Int
    var bodyTimeoutSeconds: Int
    let slots: ExternalIntakeSlots
    let isAuthorized: @Sendable (HTTPRequestHead) -> Bool
    let refusalReason: @Sendable () -> String?

    /// `check` reads the body (and its boundary) and gives what answers it
    /// once the token has been checked again, or a refusal.
    func receive(_ head: HTTPRequestHead, _ body: HTTPBodyReader,
                 check: (Data, String) -> Result<() -> HTTPResponse, HTTPRefusal>) -> HTTPResponse? {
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
        guard body.length <= maxBodyBytes else {
            return .error(413, "the body may be at most \(maxBodyBytes) bytes", code: "body_too_large")
        }
        guard slots.tryAcquire(limit: maxConcurrent) else {
            return .error(429, "other conditioning or latents are being received; try again shortly", code: "intake_busy")
        }
        defer { slots.release() }

        let answer: () -> HTTPResponse
        do {
            body.sendContinueIfNeeded()
            var data = Data()
            data.reserveCapacity(body.length)
            try body.read(idleTimeout: .seconds(idleTimeoutSeconds),
                          totalTimeout: .seconds(bodyTimeoutSeconds)) { data.append($0) }
            switch check(data, boundary) {
            case .success(let checked): answer = checked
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
        return answer()
    }

    /// The named parts of a body, as `specs` allow them.
    static func parts(_ body: Data, boundary: String,
                      specs: [MultipartPartSpec]) -> Result<[String: MultipartNamedPart], HTTPRefusal> {
        do {
            return .success(try MultipartForm.namedParts(in: body, boundary: boundary, specs: specs))
        } catch let error as MultipartError {
            return .failure(HTTPRefusal(error.response))
        } catch let error as MultipartPartError {
            return .failure(HTTPRefusal(error.response))
        } catch {
            return .failure(HTTPRefusal(.error(400, "malformed multipart body", code: "malformed_multipart")))
        }
    }
}

// Final latents (GitHub issue #19 Phase 2): POST /api/decode takes a
// generation's latents - as POST /api/generate with "output": "latent"
// gives them, or as ComfyUI's MiniMax H3 latents are without their batch
// dimension - and decodes them with the active model's VAEs. Received the
// same way: in memory, bounded, checked by the engine's reader
// (h3_av_latents_parse), never written to disk.

/// A decode as received: its params (a JSON object, as sent) and its
/// checked latents.
struct LatentDecodeSubmission: Sendable {
    let params: Data
    let latents: H3Latents
}

/// The limits of receiving latents.
struct LatentDecodeLimits: Sendable {
    var maxParamsBytes = 64 << 10
    /// The largest latents: 362 frames at the 768x1344 canvas.
    var maxLatentBytes = LatentDecodeLimits.largestLatentFile
    var maxBodyBytes = LatentDecodeLimits.largestLatentFile + (64 << 10) + (64 << 10)
    var maxConcurrent = 2
    var idleTimeoutSeconds = 20
    var bodyTimeoutSeconds = 120
    var maxHeadBytes = 16 << 10

    static let latentTypes: Set<String> = ["application/octet-stream", "application/x-safetensors"]

    /// 8 bytes of length, the largest header, then the video and audio
    /// latents of the longest generation at the largest size.
    static let largestLatentFile = Int(h3_av_latents_max_file_size())

    var partSpecs: [MultipartPartSpec] {
        [MultipartPartSpec(name: "params", required: false, maxBytes: maxParamsBytes,
                           contentTypes: ExternalConditioningLimits.paramsTypes),
         MultipartPartSpec(name: "latent", required: true, maxBytes: maxLatentBytes, contentTypes: Self.latentTypes)]
    }
}

/// POST /api/decode (multipart/form-data: "params", optional, and
/// "latent"), received as ExternalGenerateEndpoint receives conditioning.
struct LatentDecodeEndpoint: Sendable {
    var limits = LatentDecodeLimits()
    let slots: ExternalIntakeSlots
    let isAuthorized: @Sendable (HTTPRequestHead) -> Bool
    let refusalReason: @Sendable () -> String?
    let submit: @Sendable (LatentDecodeSubmission, HTTPRequestHead) -> HTTPResponse

    var route: HTTPServer.StreamRoute {
        HTTPServer.StreamRoute(method: "POST", path: "/api/decode", maxHeadBytes: limits.maxHeadBytes,
                               accepts: { HTTPServer.isMultipart($0) },
                               handle: { head, body in self.handle(head, body) })
    }

    func handle(_ head: HTTPRequestHead, _ body: HTTPBodyReader) -> HTTPResponse? {
        MultipartIntake(maxBodyBytes: limits.maxBodyBytes, maxConcurrent: limits.maxConcurrent,
                        idleTimeoutSeconds: limits.idleTimeoutSeconds, bodyTimeoutSeconds: limits.bodyTimeoutSeconds,
                        slots: slots, isAuthorized: isAuthorized, refusalReason: refusalReason)
            .receive(head, body) { data, boundary in
                switch Self.check(data, boundary: boundary, limits: limits) {
                case .success(let checked): return .success { submit(checked, head) }
                case .failure(let refusal): return .failure(refusal)
                }
            }
    }

    /// The parts, checked: the params (if any) a JSON object, the latents
    /// read by the engine's reader.
    static func check(_ body: Data, boundary: String,
                      limits: LatentDecodeLimits) -> Result<LatentDecodeSubmission, HTTPRefusal> {
        let parts: [String: MultipartNamedPart]
        switch MultipartIntake.parts(body, boundary: boundary, specs: limits.partSpecs) {
        case .success(let found): parts = found
        case .failure(let refusal): return .failure(refusal)
        }
        guard let latent = parts["latent"] else {
            return .failure(HTTPRefusal(MultipartPartError.missing("latent").response))
        }
        let params = parts["params"]?.data ?? Data("{}".utf8)
        guard let object = try? JSONSerialization.jsonObject(with: params), object is [String: Any] else {
            return .failure(HTTPRefusal(.error(400, "params: not a JSON object", code: "invalid_params")))
        }
        switch H3Latents.parse(latent.data) {
        case .success(let latents): return .success(LatentDecodeSubmission(params: params, latents: latents))
        case .failure(let error):
            return .failure(HTTPRefusal(.error(400, "latent: \(error.message)", code: "invalid_latents")))
        }
    }
}

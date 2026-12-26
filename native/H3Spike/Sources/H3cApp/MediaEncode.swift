import CryptoKit
import Foundation
import H3Engine

// Latents from pictures and sound (GitHub issue #19 P2-5): POST
// /api/encode/video encodes a video (with its sound) or an image (a still,
// with silence) - sent as a file ("media"), or as frames ComfyUI already
// holds ("frames") - with the active model's VAEs, the way ComfyUI's
// MiniMax H3 VAEs encode, into the latents file POST /api/generate's
// "latent" part and POST /api/decode take. As a job; its result is that
// file, kept in memory like an "output": "latent" job's. Nothing is
// written to the project; a media file is held in a temporary file only
// while it is read.

extension APIJob {
    static let encodeVideoKind = "encode_video"
}

/// What a job says of what it encoded (never the pictures).
struct MediaSourceRecord: Codable, Equatable, Sendable {
    /// "video", "image" or "frames".
    var kind: String
    /// SHA-256 (hex) of the part as received.
    var sha256: String
    var bytes: Int
    /// Where the frames start in a video, in seconds.
    var start: Double?
    /// A video's or image's own size; frames' size.
    var sourceWidth: Int
    var sourceHeight: Int
    /// Frames sent with sound ("frames" with an "audio" tensor, or a video).
    var hasSound: Bool?

    var json: [String: Any] {
        var item: [String: Any] = ["kind": kind, "sha256": sha256, "bytes": bytes,
                                   "source_width": sourceWidth, "source_height": sourceHeight]
        if let start { item["start"] = start }
        if let hasSound { item["sound"] = hasSound }
        return item
    }
}

/// Frames as ComfyUI holds them, from the "frames" part: a safetensors file
/// with "frames" U8 [F, H, W, 3] and optionally "audio" F32 [2, L] at
/// 32 kHz (its metadata "sample_rate" "32000").
struct EncodeFrames: Sendable {
    /// The part's bytes; rgb and pcm are slices of them (no copy).
    var rgb: Data
    var pcm: Data?
    var samples: Int
    var frames: Int
    var width: Int
    var height: Int

    static let maxHeaderBytes = 64 << 10
    /// 16 seconds of sound at most.
    static let maxSamples = 32_000 * 16

    /// The largest part: 362 frames at the 768*1344 canvas, 16 s of sound
    /// and the header.
    static let largestPart = 362 * SizeProfile.releasedMaxPixels * 3 + 2 * maxSamples * 4 + 8 + maxHeaderBytes

    static func parse(_ data: Data) -> Result<EncodeFrames, MediaReason> {
        let bytes = [UInt8](data.prefix(8))
        guard bytes.count == 8 else { return .failure("not a safetensors file (too short)") }
        let length = bytes.enumerated().reduce(UInt64(0)) { $0 | UInt64($1.element) << (8 * UInt64($1.offset)) }
        guard length >= 2, length <= UInt64(maxHeaderBytes), UInt64(data.count) >= 8 + length else {
            return .failure("the safetensors header length is out of range")
        }
        let start = data.startIndex
        let headerData = data[(start + 8) ..< (start + 8 + Int(length))]
        guard let header = (try? JSONSerialization.jsonObject(with: headerData)) as? [String: Any] else {
            return .failure("the safetensors header is not a JSON object")
        }
        for key in header.keys.sorted() where !["frames", "audio", "__metadata__"].contains(key) {
            return .failure("unexpected tensor \"\(key)\" (only \"frames\" and \"audio\")")
        }
        var metadata: [String: String] = [:]
        if let value = header["__metadata__"] {
            guard let object = value as? [String: Any] else { return .failure("__metadata__ must be an object of strings") }
            for (key, item) in object {
                guard let text = item as? String else { return .failure("__metadata__ must be an object of strings") }
                metadata[key] = text
            }
            for key in metadata.keys.sorted() where !["sample_rate", "fps"].contains(key) {
                return .failure("unexpected metadata \"\(key)\" (only \"sample_rate\" and \"fps\")")
            }
            if let fps = metadata["fps"], fps != "24" {
                return .failure("fps \(fps): frames are taken at 24 fps (send \"24\" or leave it out)")
            }
        }
        struct Tensor { let dtype: String; let shape: [Int]; let begin: Int; let end: Int }
        func tensor(_ name: String) -> Result<Tensor?, MediaReason> {
            guard let value = header[name] else { return .success(nil) }
            guard let object = value as? [String: Any], let dtype = object["dtype"] as? String,
                  let shape = object["shape"] as? [Any], let offsets = object["data_offsets"] as? [Any], offsets.count == 2
            else { return .failure("\"\(name)\" needs dtype, shape and data_offsets") }
            func whole(_ item: Any) -> Int? {
                guard let number = item as? NSNumber, CFGetTypeID(number) != CFBooleanGetTypeID(),
                      number.doubleValue.rounded() == number.doubleValue, number.doubleValue >= 0,
                      number.doubleValue < 1e13 else { return nil }
                return number.intValue
            }
            let dims = shape.compactMap(whole), range = offsets.compactMap(whole)
            guard dims.count == shape.count, range.count == 2, range[0] <= range[1] else {
                return .failure("\"\(name)\": shape and data_offsets must be whole numbers")
            }
            return .success(Tensor(dtype: dtype, shape: dims, begin: range[0], end: range[1]))
        }
        let framesTensor: Tensor
        switch tensor("frames") {
        case .success(let found?): framesTensor = found
        case .success(nil): return .failure("no \"frames\" tensor")
        case .failure(let reason): return .failure(reason)
        }
        let audioTensor: Tensor?
        switch tensor("audio") {
        case .success(let found): audioTensor = found
        case .failure(let reason): return .failure(reason)
        }
        guard framesTensor.dtype == "U8", framesTensor.shape.count == 4, framesTensor.shape[3] == 3 else {
            return .failure("\"frames\" must be U8 [frames, height, width, 3]")
        }
        let (count, height, width) = (framesTensor.shape[0], framesTensor.shape[1], framesTensor.shape[2])
        guard (22 ... 362).contains(count), (count - 5) % 17 == 0 else {
            return .failure("\(count) frames: latents need 17k + 5 frames, from 22 to 362")
        }
        guard width >= 256, height >= 256, width <= 1344, height <= 1344, width % 32 == 0, height % 32 == 0,
              width * height <= SizeProfile.releasedMaxPixels else {
            return .failure("\(width)x\(height): width and height must be multiples of 32 from 256 to 1344, within the released 768*1344 pixels")
        }
        guard framesTensor.end - framesTensor.begin == count * height * width * 3 else {
            return .failure("\"frames\": data_offsets do not cover its shape")
        }
        var samples = 0
        if let audio = audioTensor {
            guard audio.dtype == "F32", audio.shape.count == 2, audio.shape[0] == 2,
                  (1 ... maxSamples).contains(audio.shape[1]) else {
                return .failure("\"audio\" must be F32 [2, samples] (stereo, channel-major), at most \(maxSamples) samples")
            }
            guard metadata["sample_rate"] == "32000" else {
                return .failure("\"audio\" needs the metadata \"sample_rate\": \"32000\" (resample it to 32 kHz first)")
            }
            guard audio.end - audio.begin == 2 * audio.shape[1] * 4 else {
                return .failure("\"audio\": data_offsets do not cover its shape")
            }
            samples = audio.shape[1]
        }
        // The tensors cover the data exactly, one after the other.
        let ranges = ([framesTensor] + (audioTensor.map { [$0] } ?? [])).sorted { $0.begin < $1.begin }
        var at = 0
        for range in ranges {
            guard range.begin == at else { return .failure("the tensors' data_offsets leave gaps or overlap") }
            at = range.end
        }
        let base = start + 8 + Int(length)
        guard data.endIndex - base == at else { return .failure("the data is not exactly the tensors' size") }
        let rgb = data[(base + framesTensor.begin) ..< (base + framesTensor.end)]
        var pcm: Data?
        if let audio = audioTensor {
            let slice = data[(base + audio.begin) ..< (base + audio.end)]
            let finite = slice.withUnsafeBytes { raw -> Bool in
                for index in 0 ..< raw.count / 4 {
                    let bits = raw.loadUnaligned(fromByteOffset: index * 4, as: UInt32.self).littleEndian
                    if bits & 0x7f80_0000 == 0x7f80_0000 { return false }
                }
                return true
            }
            guard finite else { return .failure("\"audio\" has values that are not finite") }
            pcm = slice
        }
        return .success(EncodeFrames(rgb: rgb, pcm: pcm, samples: samples, frames: count, width: width, height: height))
    }
}

/// Why the media or frames were refused.
struct MediaReason: Error, Equatable, ExpressibleByStringInterpolation {
    let text: String
    init(stringLiteral value: String) { text = value }
    init(stringInterpolation: DefaultStringInterpolation) { text = String(stringInterpolation: stringInterpolation) }
}

/// A media file as received: what it was sniffed to be.
struct EncodeMedia: Sendable {
    var data: Data
    var isImage: Bool
    /// The file extension the temporary copy gets, for AVFoundation/ImageIO.
    var fileExtension: String

    static let maxBytes = 512 << 20
    static let types: Set<String> = ["application/octet-stream", "video/mp4", "video/quicktime", "image/png", "image/jpeg"]

    /// PNG, JPEG, or an MP4/QuickTime file, from its first bytes; the
    /// declared type must not say otherwise.
    static func sniff(_ data: Data, declared: String) -> Result<EncodeMedia, MediaReason> {
        let head = [UInt8](data.prefix(12))
        var found: (isImage: Bool, ext: String, type: String)?
        if head.starts(with: [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]) {
            found = (true, "png", "image/png")
        } else if head.starts(with: [0xff, 0xd8, 0xff]) {
            found = (true, "jpg", "image/jpeg")
        } else if head.count >= 8, let box = String(bytes: head[4 ..< 8], encoding: .ascii),
                  ["ftyp", "moov", "mdat", "wide", "free", "skip"].contains(box) {
            let brand = head.count >= 12 ? String(bytes: head[8 ..< 12], encoding: .ascii) ?? "" : ""
            found = brand == "qt  " ? (false, "mov", "video/quicktime") : (false, "mp4", "video/mp4")
        }
        guard let found else {
            return .failure("\"media\" is not a PNG, JPEG, MP4 or QuickTime file")
        }
        let declaredVideo = declared.hasPrefix("video/"), declaredImage = declared.hasPrefix("image/")
        if (declaredVideo && found.isImage) || (declaredImage && (!found.isImage || declared != found.type)) {
            return .failure("\"media\" was sent as \(declared) but is \(found.type)")
        }
        return .success(EncodeMedia(data: data, isImage: found.isImage, fileExtension: found.ext))
    }
}

/// POST /api/encode/video as received: its params (a JSON object, as
/// sent), and the media or the frames, with the digest of the part.
struct MediaEncodeSubmission: Sendable {
    enum Source: Sendable {
        case media(EncodeMedia)
        case frames(EncodeFrames)
    }
    let params: Data
    let source: Source
    let sha256: String
    let bytes: Int
}

/// The limits of receiving pictures to encode.
struct MediaEncodeLimits: Sendable {
    var maxParamsBytes = 64 << 10
    var maxMediaBytes = EncodeMedia.maxBytes
    var maxFramesBytes = EncodeFrames.largestPart
    var maxBodyBytes = EncodeFrames.largestPart + (64 << 10) + (64 << 10)
    /// One at a time, and only while no other body is being received: the
    /// largest is over a gigabyte in memory.
    var maxConcurrent = 1
    var idleTimeoutSeconds = 30
    var bodyTimeoutSeconds = 900
    var maxHeadBytes = 16 << 10

    var partSpecs: [MultipartPartSpec] {
        [MultipartPartSpec(name: "params", required: false, maxBytes: maxParamsBytes,
                           contentTypes: ExternalConditioningLimits.paramsTypes),
         MultipartPartSpec(name: "media", required: false, maxBytes: maxMediaBytes, contentTypes: EncodeMedia.types),
         MultipartPartSpec(name: "frames", required: false, maxBytes: maxFramesBytes,
                           contentTypes: LatentDecodeLimits.latentTypes)]
    }
}

/// POST /api/encode/video (multipart/form-data: "params", optional, and
/// one of "media" or "frames"), received as POST /api/decode is.
struct MediaEncodeEndpoint: Sendable {
    var limits = MediaEncodeLimits()
    let slots: ExternalIntakeSlots
    let isAuthorized: @Sendable (HTTPRequestHead) -> Bool
    let refusalReason: @Sendable () -> String?
    let submit: @Sendable (MediaEncodeSubmission, HTTPRequestHead) -> HTTPResponse

    var route: HTTPServer.StreamRoute {
        HTTPServer.StreamRoute(method: "POST", path: "/api/encode/video", maxHeadBytes: limits.maxHeadBytes,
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

    static func check(_ body: Data, boundary: String,
                      limits: MediaEncodeLimits) -> Result<MediaEncodeSubmission, HTTPRefusal> {
        let parts: [String: MultipartNamedPart]
        switch MultipartIntake.parts(body, boundary: boundary, specs: limits.partSpecs) {
        case .success(let found): parts = found
        case .failure(let refusal): return .failure(refusal)
        }
        let params = parts["params"]?.data ?? Data("{}".utf8)
        guard let object = try? JSONSerialization.jsonObject(with: params), object is [String: Any] else {
            return .failure(HTTPRefusal(.error(400, "params: not a JSON object", code: "invalid_params")))
        }
        switch (parts["media"], parts["frames"]) {
        case (nil, nil):
            return .failure(HTTPRefusal(.error(400, "send a \"media\" part (a video or an image) or a \"frames\" part "
                                               + "(safetensors)", code: "missing_part")))
        case (.some, .some):
            return .failure(HTTPRefusal(.error(400, "send either \"media\" or \"frames\", not both", code: "invalid_params")))
        case (let media?, nil):
            switch EncodeMedia.sniff(media.data, declared: media.contentType) {
            case .success(let found):
                return .success(MediaEncodeSubmission(params: params, source: .media(found),
                                                      sha256: Self.digest(media.data), bytes: media.data.count))
            case .failure(let reason):
                return .failure(HTTPRefusal(.error(415, reason.text, code: "unsupported_media")))
            }
        case (nil, let frames?):
            switch EncodeFrames.parse(frames.data) {
            case .success(let found):
                return .success(MediaEncodeSubmission(params: params, source: .frames(found),
                                                      sha256: Self.digest(frames.data), bytes: frames.data.count))
            case .failure(let reason):
                return .failure(HTTPRefusal(.error(400, "frames: \(reason.text)", code: "invalid_frames")))
            }
        }
    }

    static func digest(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }
}

/// The params of POST /api/encode/video.
struct MediaEncodeSpec: Equatable {
    static let keys: Set<String> = ["client_request_id", "size_profile", "seconds", "start"]
    var sizeProfile: SizeProfile?
    var seconds: Int?
    var start: Double?

    static func parse(_ json: [String: Any], frames: Bool) -> Result<MediaEncodeSpec, HTTPRefusal> {
        func refuse(_ message: String, _ code: String = "invalid_params") -> Result<MediaEncodeSpec, HTTPRefusal> {
            .failure(HTTPRefusal(.error(400, "params: \(message)", code: code)))
        }
        for key in json.keys.sorted() where !keys.contains(key) {
            return refuse("\"\(key)\" is not taken by POST /api/encode/video (\(keys.sorted().joined(separator: ", ")))",
                          "unknown_param")
        }
        if let value = json["client_request_id"] {
            guard let id = value as? String, !id.isEmpty, id.count <= 128 else {
                return refuse("\"client_request_id\" must be a string of 1 to 128 characters")
            }
        }
        if frames {
            for key in ["size_profile", "seconds", "start"] where json[key] != nil {
                return refuse("with \"frames\" the size and length are the frames' own; send no \"\(key)\"",
                              "unsupported_param")
            }
            return .success(MediaEncodeSpec())
        }
        var spec = MediaEncodeSpec()
        if let value = json["size_profile"] {
            guard let raw = value as? String, let profile = SizeProfile(rawValue: raw), !profile.upscaled else {
                return refuse("\"size_profile\" must be one of: " + SizeProfile.presetNames.joined(separator: ", ")
                              + " or custom-WxH (no -x2: latents are at the encoded size)")
            }
            spec.sizeProfile = profile
        }
        if let value = json["seconds"] {
            guard let number = value as? NSNumber, CFGetTypeID(number) != CFBooleanGetTypeID(),
                  number.doubleValue.rounded() == number.doubleValue, secondsRange.contains(number.intValue) else {
                return refuse("\"seconds\" must be an integer from \(secondsRange.lowerBound) to \(secondsRange.upperBound)")
            }
            spec.seconds = number.intValue
        }
        if let value = json["start"] {
            guard let number = value as? NSNumber, CFGetTypeID(number) != CFBooleanGetTypeID(),
                  number.doubleValue.isFinite, number.doubleValue >= 0, number.doubleValue <= 86_400 else {
                return refuse("\"start\" must be a number of seconds, 0 or more")
            }
            spec.start = number.doubleValue
        }
        return .success(spec)
    }

    /// The size for a picture of width x height when none was asked for:
    /// the medium preset of its shape.
    static func defaultProfile(width: Int, height: Int) -> SizeProfile {
        if Double(width) > Double(height) * 1.15 { return .preset(.landscape, .medium) }
        if Double(height) > Double(width) * 1.15 { return .preset(.portrait, .medium) }
        return .preset(.square, .medium)
    }

    /// The most frames (17k + 5, 22 to 362) within `available`, or nil.
    static func framesWithin(_ available: Int) -> Int? {
        let most = min(available, 362)
        guard most >= 22 else { return nil }
        return (most - 5) / 17 * 17 + 5
    }

    /// The request as a job's duplicate check sees it.
    static func requestHash(kind: String, sha256: String, width: Int, height: Int, frames: Int, start: Double) -> String {
        let fields = ["h3-encode-video", "v1", "kind=\(kind)", "sha256=\(sha256)", "width=\(width)",
                      "height=\(height)", "frames=\(frames)", "start=\(start)"]
        var data = Data()
        for field in fields {
            let bytes = Data(field.utf8)
            var length = UInt64(bytes.count).littleEndian
            withUnsafeBytes(of: &length) { data.append(contentsOf: $0) }
            data.append(bytes)
        }
        return SHA256.hash(data: data).prefix(16).map { String(format: "%02x", $0) }.joined()
    }
}

extension GenerationViewModel {
    /// A checked POST /api/encode/video, on the main actor: the params read,
    /// the media looked at, the size and length worked out, the client's ID
    /// matched, the app's state checked, the job recorded - and only once
    /// that is written, the encoding started.
    func submitMediaEncode(_ submission: MediaEncodeSubmission) -> HTTPResponse {
        guard let json = (try? JSONSerialization.jsonObject(with: submission.params)) as? [String: Any] else {
            return .error(400, "params: not a JSON object", code: "invalid_params")
        }
        let isFrames: Bool
        if case .frames = submission.source { isFrames = true } else { isFrames = false }
        let spec: MediaEncodeSpec
        switch MediaEncodeSpec.parse(json, frames: isFrames) {
        case .success(let parsed): spec = parsed
        case .failure(let refusal): return refusal.response
        }
        let clientID = json["client_request_id"] as? String
        if let refusal = encodeStateRefusal() { return refusal }
        guard let engine else { return .error(503, "the model is not ready yet", code: "engine_not_ready") }

        // What to encode, where it is, its size and its length.
        let source: H3Engine.EncodeSource
        let record: MediaSourceRecord
        var temporary: URL?
        let width: Int, height: Int, frames: Int
        switch submission.source {
        case .frames(let given):
            source = .frames(rgb: given.rgb, pcm: given.pcm, samples: given.samples)
            (width, height, frames) = (given.width, given.height, given.frames)
            record = MediaSourceRecord(kind: "frames", sha256: submission.sha256, bytes: submission.bytes, start: nil,
                                       sourceWidth: given.width, sourceHeight: given.height, hasSound: given.pcm != nil)
        case .media(let media):
            if media.isImage, spec.start != nil {
                return .error(400, "params: \"start\" is for a video; an image is a still", code: "unsupported_param")
            }
            let url = URL(fileURLWithPath: NSTemporaryDirectory())
                .appendingPathComponent("H3cApp_encode_\(UUID().uuidString).\(media.fileExtension)")
            do {
                try media.data.write(to: url, options: .atomic)
            } catch {
                return .error(500, "the media could not be held for reading: \(error.localizedDescription)",
                              code: "media_not_prepared")
            }
            func refuse(_ response: HTTPResponse) -> HTTPResponse {
                try? FileManager.default.removeItem(at: url)
                return response
            }
            let info: H3MediaInfo
            switch H3MediaInfo.probe(path: url.path) {
            case .success(let found): info = found
            case .failure:
                // The engine's reason names the temporary file; say what it is instead.
                return refuse(.error(415, "media: H3cApp cannot read this \(media.isImage ? "image" : "video")",
                                     code: "unsupported_media"))
            }
            if !media.isImage, info.videoFrames == 0 {
                return refuse(.error(415, "media: no video track could be read", code: "unsupported_media"))
            }
            let profile = spec.sizeProfile ?? MediaEncodeSpec.defaultProfile(width: info.width, height: info.height)
            let maxPixels = SizeProfile.customLimit(physicalMemory: ProcessInfo.processInfo.physicalMemory,
                                                    tensorOps: supportsInt8Cache, computeMode: defaultComputeMode)
            guard profile.isWithinCustomLimit(maxPixels: maxPixels) else {
                return refuse(.error(400, "params: \"size_profile\" is larger than this Mac allows (\(maxPixels) pixels)",
                                     code: "too_large"))
            }
            let canvas = profile.dimensions
            (width, height) = (Int(canvas.width), Int(canvas.height))
            let start = spec.start ?? 0
            if media.isImage {
                frames = Int(h3AlignedFrameCount(seconds: Double(spec.seconds ?? 5)))
            } else {
                let available = info.videoFrames - Int((start * 24).rounded(.up))
                if let seconds = spec.seconds {
                    frames = Int(h3AlignedFrameCount(seconds: Double(seconds)))
                    guard frames <= available else {
                        return refuse(.error(400, "media: \(seconds) s (\(frames) frames at 24 fps) from \(start) s is longer "
                                             + "than the video (\(max(0, available)) frames from there)", code: "media_too_short"))
                    }
                } else {
                    guard let most = MediaEncodeSpec.framesWithin(available) else {
                        return refuse(.error(400, "media: the video has \(max(0, available)) frames at 24 fps from \(start) s; "
                                             + "latents need at least 22", code: "media_too_short"))
                    }
                    frames = most
                }
            }
            temporary = url
            source = .media(path: url.path, isImage: media.isImage, start: start)
            record = MediaSourceRecord(kind: media.isImage ? "image" : "video", sha256: submission.sha256,
                                       bytes: submission.bytes, start: media.isImage ? nil : start,
                                       sourceWidth: info.width, sourceHeight: info.height, hasSound: nil)
        }
        func refuse(_ response: HTTPResponse) -> HTTPResponse {
            if let temporary { try? FileManager.default.removeItem(at: temporary) }
            return response
        }
        let hash = MediaEncodeSpec.requestHash(kind: record.kind, sha256: submission.sha256, width: width, height: height,
                                               frames: frames, start: record.start ?? 0)
        if let clientID, let earlier = apiJobs.job(clientRequestID: clientID) {
            guard earlier.requestHash == hash else {
                return refuse(.error(409, "client_request_id \(clientID) was already used for a different request (job \(earlier.id))",
                                     code: "client_request_id_conflict"))
            }
            var body = earlier.json()
            body["ok"] = true
            body["duplicate"] = true
            return refuse(.json(200, body))
        }
        var job = APIJob(id: UUID().uuidString, clientRequestID: clientID, requestHash: hash, kind: APIJob.encodeVideoKind,
                         projectPath: nil, state: "running", message: nil, createdAt: Date(), startedAt: Date(),
                         finishedAt: nil, outputs: [], cancelRequested: false, knownFiles: [])
        job.encodedFrom = record
        guard apiJobs.addSaved(job) else {
            return refuse(.error(500, "the job could not be recorded (api-jobs.json); nothing was started", code: "job_not_recorded"))
        }
        encodeVideoJobID = job.id
        encodeVideoProgress = nil
        let id = job.id
        Task { await runMediaEncode(id, source: source, width: width, height: height, frames: frames,
                                    engine: engine, temporary: temporary) }
        var reply = job.json()
        reply["ok"] = true
        reply["frames"] = frames
        reply["width"] = width
        reply["height"] = height
        return .json(202, reply)
    }

    var encodeVideoCapabilities: [String: Any] {
        let limits = MediaEncodeLimits()
        return [
            "available": modelFamily == .h3,
            "endpoint": "POST /api/encode/video",
            "content_type": "multipart/form-data",
            "requires_content_length": true,
            "parts": [
                "params": ["required": false, "content_types": ExternalConditioningLimits.paramsTypes.sorted(),
                           "max_bytes": limits.maxParamsBytes,
                           "is": "a JSON object: {\"client_request_id\"?, \"size_profile\"?, \"seconds\"?, \"start\"?}"]
                    as [String: Any],
                "media": ["required": "this or frames", "content_types": EncodeMedia.types.sorted(),
                          "max_bytes": limits.maxMediaBytes,
                          "is": "a video (MP4, QuickTime) or an image (PNG, JPEG), recognized by its first bytes"] as [String: Any],
                "frames": ["required": "this or media", "content_types": LatentDecodeLimits.latentTypes.sorted(),
                           "max_bytes": limits.maxFramesBytes,
                           "is": "safetensors: \"frames\" U8 [F, H, W, 3] (F = 17k + 5 from 22 to 362, H and W multiples "
                               + "of 32 from 256 to 1344 within 768*1344 pixels, taken at 24 fps) and optionally \"audio\" "
                               + "F32 [2, samples] (stereo, channel-major) with the metadata \"sample_rate\": \"32000\""]
                    as [String: Any],
            ],
            "params": [
                "size_profile": ["default": "the medium preset of the picture's shape", "no": "-x2 sizes",
                                 "for": "media"] as [String: Any],
                "seconds": ["min": secondsRange.lowerBound, "max": secondsRange.upperBound,
                            "default": "a video: as much as it has from start (up to 362 frames); an image: 5",
                            "frames": "as POST /api/generate's", "for": "media"] as [String: Any],
                "start": ["default": 0, "unit": "seconds", "for": "a video"] as [String: Any],
            ],
            "max_body_bytes": limits.maxBodyBytes,
            "max_concurrent": limits.maxConcurrent,
            "encodes": [
                "video": "17-frame clips, each from a fresh causal history, the last filled up with copies of its final "
                    + "frame (as ComfyUI's MiniMax H3 VAE encodes): 17k + 5 frames give 5k + 2 steps",
                "pictures": "scaled to fill the size and centred (the overflow cropped), at 24 fps",
                "image": "a still: the same picture for every frame, with silence",
                "sound": "the video's own under its frames (stereo, 32 kHz, as one stretch); silence where there is "
                    + "none - encoded as silence, never all-zero latents (which decode to a hum)",
            ] as [String: Any],
            "format": latentFormatCapabilities,
            "gives": "the latents (the format above) as the job's result; nothing is written to the project",
            "result": ["job": "GET /api/jobs/{job_id}", "states": ["running", "completed", "failed", "cancelled"],
                       "file": "GET /api/jobs/{job_id}/result (the latents; held in memory with \"output\": "
                           + "\"latent\" jobs' newest \(LatentFileStore.maxCount))",
                       "progress": "progress.fraction while running",
                       "cancel": "POST /api/cancel {\"job_id\"}"] as [String: Any],
            "records": ["stores_media": false, "keeps": ["source.kind", "source.sha256", "latents.sha256"]] as [String: Any],
        ]
    }

    /// Why nothing can be encoded now, or nil: what stops a decode.
    func encodeStateRefusal() -> HTTPResponse? {
        guard let refusal = decodeStateRefusal() else { return nil }
        guard let body = (try? JSONSerialization.jsonObject(with: refusal.body)) as? [String: Any],
              let message = body["error"] as? String else { return refusal }
        // decodeStateRefusal names POST /api/decode; say it for encoding.
        return .error(refusal.status, message.replacingOccurrences(of: "POST /api/decode", with: "POST /api/encode/video")
                                             .replacingOccurrences(of: "decode the latents", with: "encode the pictures")
                                             .replacingOccurrences(of: "to decode with", with: "to encode with"),
                      code: body["code"] as? String ?? "unavailable")
    }

    private func runMediaEncode(_ id: String, source: H3Engine.EncodeSource, width: Int, height: Int, frames: Int,
                                engine: H3Engine, temporary: URL?) async {
        let cancel = MediaEncodeCancel()
        cancelMediaEncode = { cancel.set() }
        var failure: Error?
        var latents: H3Latents?
        do {
            latents = try await engine.encodeLatents(source, width: width, height: height, frames: frames,
                                                     isCancelled: { cancel.isSet }) { done, total in
                Task { @MainActor [weak self] in
                    guard let self, self.encodeVideoJobID == id else { return }
                    self.encodeVideoProgress = (done, total)
                }
            }
        } catch {
            failure = error
        }
        if let temporary { try? FileManager.default.removeItem(at: temporary) }
        var file: Data?
        if let latents, failure == nil {
            switch latents.safetensors() {
            case .success(let data): file = data
            case .failure(let error): failure = H3EngineError.generationFailed(error.message)
            }
        }
        let cancelled = cancel.isSet || apiJobs.job(id)?.cancelRequested == true
        if let file, !cancelled { latentFiles.add(file, job: id) }
        apiJobs.update(id) { job in
            job.finishedAt = Date()
            if cancelled {
                job.state = "cancelled"
            } else if let latents, file != nil {
                job.state = "completed"
                job.latents = LatentsRecord(latents)
            } else {
                job.state = "failed"
                job.message = failure.map { Self.userFacingMessage(for: $0) } ?? "the latents could not be made"
            }
        }
        if encodeVideoJobID == id {
            encodeVideoJobID = nil
            encodeVideoProgress = nil
            cancelMediaEncode = nil
        }
    }
}

/// Set once by POST /api/cancel; read by the engine between steps.
final class MediaEncodeCancel: @unchecked Sendable {
    private let lock = NSLock()
    private var value = false
    func set() { lock.lock(); value = true; lock.unlock() }
    var isSet: Bool { lock.lock(); defer { lock.unlock() }; return value }
}

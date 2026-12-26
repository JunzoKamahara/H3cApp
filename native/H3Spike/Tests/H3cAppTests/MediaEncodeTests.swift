import Foundation
import XCTest
import H3Engine
@testable import H3cApp

/// POST /api/encode/video (GitHub issue #19, P2-5): the "frames" part's
/// reader, what a "media" part is recognized as, the params, the body, what
/// is refused before a job exists, the job's record and the capabilities.
@MainActor
final class MediaEncodeTests: XCTestCase {
    private let boundary = "h3-encode-test"

    /// A "frames" safetensors file: U8 [frames, height, width, 3] and,
    /// optionally, F32 [2, samples].
    static func framesFile(frames: Int = 22, width: Int = 256, height: Int = 256, samples: Int? = nil,
                           metadata: [String: String]? = nil, extra: [String: Any] = [:]) -> Data {
        let rgbBytes = frames * width * height * 3
        var header: [String: Any] = ["frames": ["dtype": "U8", "shape": [frames, height, width, 3],
                                                "data_offsets": [0, rgbBytes]]]
        var data = Data(count: rgbBytes)
        if let samples {
            header["audio"] = ["dtype": "F32", "shape": [2, samples], "data_offsets": [rgbBytes, rgbBytes + 8 * samples]]
            var values = [Float](repeating: 0.25, count: 2 * samples)
            data.append(Data(bytes: &values, count: values.count * 4))
        }
        if let meta = metadata ?? (samples != nil ? ["sample_rate": "32000"] : nil) {
            header["__metadata__"] = meta
        }
        for (key, value) in extra { header[key] = value }
        var json = try! JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])
        while json.count % 8 != 0 { json.append(0x20) }
        var length = UInt64(json.count).littleEndian
        var file = Data(bytes: &length, count: 8)
        file.append(json)
        file.append(data)
        return file
    }

    private func parse(_ data: Data) -> String? {
        if case .failure(let reason) = EncodeFrames.parse(data) { return reason.text }
        return nil
    }

    private func code(_ response: HTTPResponse) -> String? {
        ((try? JSONSerialization.jsonObject(with: response.body)) as? [String: Any])?["code"] as? String
    }

    private func body(_ parts: [(name: String, type: String, data: Data)]) -> Data {
        var body = Data()
        for (index, part) in parts.enumerated() {
            let head = (index == 0 ? "" : "\r\n") + "--\(boundary)\r\nContent-Disposition: form-data; name=\"\(part.name)\"\r\n"
                + "Content-Type: \(part.type)\r\n\r\n"
            body.append(Data(head.utf8))
            body.append(part.data)
        }
        body.append(Data("\r\n--\(boundary)--\r\n".utf8))
        return body
    }

    private func check(_ parts: [(name: String, type: String, data: Data)]) -> Result<MediaEncodeSubmission, HTTPRefusal> {
        MediaEncodeEndpoint.check(body(parts), boundary: boundary, limits: MediaEncodeLimits())
    }

    private static let png = Data([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0, 0, 0, 13])
    private static let jpeg = Data([0xff, 0xd8, 0xff, 0xe0, 0, 16, 0x4a, 0x46, 0x49, 0x46, 0, 1])
    private static let mp4 = Data([0, 0, 0, 0x20]) + Data("ftypisom".utf8) + Data(count: 8)
    private static let mov = Data([0, 0, 0, 0x14]) + Data("ftypqt  ".utf8) + Data(count: 8)

    func testTheFramesPartsReader() throws {
        let plain = try EncodeFrames.parse(Self.framesFile()).get()
        XCTAssertEqual([plain.frames, plain.width, plain.height, plain.samples], [22, 256, 256, 0])
        XCTAssertNil(plain.pcm)
        XCTAssertEqual(plain.rgb.count, 22 * 256 * 256 * 3)
        let sound = try EncodeFrames.parse(Self.framesFile(frames: 39, width: 448, height: 256, samples: 52_000)).get()
        XCTAssertEqual([sound.frames, sound.width, sound.height, sound.samples], [39, 448, 256, 52_000])
        XCTAssertEqual(sound.pcm?.count, 2 * 52_000 * 4)
        XCTAssertEqual(sound.pcm?.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 4, as: Float.self) }, 0.25)

        XCTAssertNotNil(parse(Self.framesFile(frames: 23)), "17k + 5 frames only")
        XCTAssertNotNil(parse(Self.framesFile(frames: 379)), "362 frames at most")
        XCTAssertNotNil(parse(Self.framesFile(width: 250)), "multiples of 32")
        XCTAssertNotNil(parse(Self.framesFile(width: 224)), "256 at least")
        XCTAssertNotNil(parse(Self.framesFile(samples: 100, metadata: [:])), "sound needs its sample rate")
        XCTAssertNotNil(parse(Self.framesFile(samples: 100, metadata: ["sample_rate": "48000"])))
        XCTAssertNotNil(parse(Self.framesFile(metadata: ["fps": "30"])), "24 fps only")
        XCTAssertNil(parse(Self.framesFile(metadata: ["fps": "24"])))
        XCTAssertNotNil(parse(Self.framesFile(metadata: ["note": "x"])), "unknown metadata")
        XCTAssertNotNil(parse(Self.framesFile(extra: ["mask": ["dtype": "U8", "shape": [1], "data_offsets": [0, 1]]])))
        XCTAssertNotNil(parse(Self.framesFile().dropLast()), "data shorter than the tensors")
        XCTAssertNotNil(parse(Self.framesFile() + Data([0])), "data longer than the tensors")
        XCTAssertNotNil(parse(Data("short".utf8)))
        // Not finite sound.
        var bad = Self.framesFile(samples: 4)
        bad.replaceSubrange((bad.count - 4) ..< bad.count, with: Data([0, 0, 0xc0, 0x7f]))
        XCTAssertNotNil(parse(bad))
    }

    func testMediaIsRecognizedByItsFirstBytes() throws {
        XCTAssertEqual(try EncodeMedia.sniff(Self.png, declared: "image/png").get().fileExtension, "png")
        XCTAssertEqual(try EncodeMedia.sniff(Self.jpeg, declared: "application/octet-stream").get().isImage, true)
        let video = try EncodeMedia.sniff(Self.mp4, declared: "video/mp4").get()
        XCTAssertEqual([video.isImage ? "image" : "video", video.fileExtension], ["video", "mp4"])
        XCTAssertEqual(try EncodeMedia.sniff(Self.mov, declared: "video/quicktime").get().fileExtension, "mov")
        for (data, declared) in [(Self.png, "video/mp4"), (Self.mp4, "image/png"), (Self.png, "image/jpeg"),
                                 (Data("GIF89a......".utf8), "application/octet-stream")] {
            guard case .failure = EncodeMedia.sniff(data, declared: declared) else {
                return XCTFail("\(declared) should be refused")
            }
        }
    }

    func testTheParams() throws {
        func spec(_ json: [String: Any], frames: Bool = false) -> Result<MediaEncodeSpec, HTTPRefusal> {
            MediaEncodeSpec.parse(json, frames: frames)
        }
        func code(_ json: [String: Any], frames: Bool = false) -> String? {
            guard case .failure(let refusal) = spec(json, frames: frames) else { return nil }
            return self.code(refusal.response)
        }
        let given = try spec(["size_profile": "portrait-medium", "seconds": 3, "start": 1.5]).get()
        XCTAssertEqual(given.sizeProfile, .preset(.portrait, .medium))
        XCTAssertEqual(given.seconds, 3)
        XCTAssertEqual(given.start, 1.5)
        XCTAssertEqual(try spec([:]).get(), MediaEncodeSpec())
        XCTAssertEqual(code(["size_profile": "landscape-medium-x2"]), "invalid_params")
        guard case .failure(let x2) = spec(["size_profile": "landscape-medium-x2"]) else { return XCTFail("-x2") }
        let named = String(decoding: x2.response.body, as: UTF8.self)
        XCTAssertTrue(named.contains("landscape-medium, ") && !named.contains("landscapeNative"), named)
        XCTAssertEqual(code(["seconds": 0]), "invalid_params")
        XCTAssertEqual(code(["seconds": 2.5]), "invalid_params")
        XCTAssertEqual(code(["start": -1]), "invalid_params")
        XCTAssertEqual(code(["start": true]), "invalid_params")
        XCTAssertEqual(code(["steps": 8]), "unknown_param")
        XCTAssertEqual(code(["client_request_id": ""]), "invalid_params")
        XCTAssertNil(code(["client_request_id": "a"], frames: true))
        for key in ["size_profile", "seconds", "start"] {
            XCTAssertEqual(code([key: key == "size_profile" ? "square-medium" as Any : 1 as Any], frames: true),
                           "unsupported_param", key)
        }

        XCTAssertEqual(MediaEncodeSpec.defaultProfile(width: 1920, height: 1080), .preset(.landscape, .medium))
        XCTAssertEqual(MediaEncodeSpec.defaultProfile(width: 1080, height: 1920), .preset(.portrait, .medium))
        XCTAssertEqual(MediaEncodeSpec.defaultProfile(width: 1000, height: 1100), .preset(.square, .medium))
        XCTAssertEqual(MediaEncodeSpec.framesWithin(21), nil)
        XCTAssertEqual(MediaEncodeSpec.framesWithin(22), 22)
        XCTAssertEqual(MediaEncodeSpec.framesWithin(56), 56)
        XCTAssertEqual(MediaEncodeSpec.framesWithin(72), 56)
        XCTAssertEqual(MediaEncodeSpec.framesWithin(5000), 362)
        let hash = MediaEncodeSpec.requestHash(kind: "video", sha256: "a", width: 672, height: 384, frames: 56, start: 0)
        XCTAssertEqual(hash, MediaEncodeSpec.requestHash(kind: "video", sha256: "a", width: 672, height: 384, frames: 56, start: 0))
        XCTAssertNotEqual(hash, MediaEncodeSpec.requestHash(kind: "video", sha256: "a", width: 672, height: 384, frames: 56, start: 1))
        XCTAssertNotEqual(hash, MediaEncodeSpec.requestHash(kind: "video", sha256: "b", width: 672, height: 384, frames: 56, start: 0))
    }

    func testTheBody() throws {
        let frames = try check([("frames", "application/x-safetensors", Self.framesFile())]).get()
        guard case .frames(let found) = frames.source else { return XCTFail("frames expected") }
        XCTAssertEqual(found.frames, 22)
        XCTAssertEqual(frames.sha256, MediaEncodeEndpoint.digest(Self.framesFile()))
        let media = try check([("params", "application/json", Data(#"{"seconds":2}"#.utf8)),
                               ("media", "image/png", Self.png)]).get()
        guard case .media(let image) = media.source else { return XCTFail("media expected") }
        XCTAssertTrue(image.isImage)
        XCTAssertEqual(media.bytes, Self.png.count)

        func refused(_ parts: [(name: String, type: String, data: Data)]) -> (Int, String?) {
            guard case .failure(let refusal) = check(parts) else { return (0, nil) }
            return (refusal.response.status, code(refusal.response))
        }
        XCTAssertEqual(refused([("params", "application/json", Data("{}".utf8))]).1, "missing_part")
        XCTAssertEqual(refused([("media", "image/png", Self.png), ("frames", "application/x-safetensors", Self.framesFile())]).1,
                       "invalid_params")
        XCTAssertEqual(refused([("media", "application/octet-stream", Data("GIF89a......".utf8))]).0, 415)
        XCTAssertEqual(refused([("frames", "application/x-safetensors", Self.framesFile(frames: 23))]).1, "invalid_frames")
        XCTAssertEqual(refused([("params", "application/json", Data("[]".utf8)), ("media", "image/png", Self.png)]).1,
                       "invalid_params")
        XCTAssertEqual(refused([("media", "text/plain", Self.png)]).0, 415)
    }

    /// Refused before a job exists: params, then the app's state.
    func testWhatIsRefusedBeforeAJob() throws {
        let model = GenerationViewModel()
        let jobs = model.apiJobs.jobs.count
        func submit(_ params: [String: Any], _ part: (name: String, type: String, data: Data)) throws -> HTTPResponse {
            model.submitMediaEncode(try check([("params", "application/json",
                                                try JSONSerialization.data(withJSONObject: params)), part]).get())
        }
        let frames = ("frames", "application/x-safetensors", Self.framesFile())
        XCTAssertEqual(code(try submit(["seconds": 2], frames)), "unsupported_param")
        XCTAssertEqual(code(try submit(["steps": 2], ("media", "image/png", Self.png))), "unknown_param")
        XCTAssertEqual(code(try submit([:], frames)), "engine_not_ready")
        XCTAssertEqual(code(try submit(["start": 1], ("media", "image/png", Self.png))), "engine_not_ready")
        XCTAssertEqual(model.apiJobs.jobs.count, jobs)
        XCTAssertNil(model.encodeVideoJobID)
    }

    func testTheJobsRecordSaysWhatWasEncoded() throws {
        var job = APIJob(id: "j", clientRequestID: nil, requestHash: "h", kind: APIJob.encodeVideoKind, projectPath: nil,
                         state: "completed", message: nil, createdAt: Date(), startedAt: nil, finishedAt: nil, outputs: [],
                         cancelRequested: false, knownFiles: [])
        job.encodedFrom = MediaSourceRecord(kind: "video", sha256: "abc", bytes: 10, start: 1.5, sourceWidth: 1920,
                                            sourceHeight: 1080, hasSound: nil)
        let source = try XCTUnwrap(job.json()["source"] as? [String: Any])
        XCTAssertEqual(source["kind"] as? String, "video")
        XCTAssertEqual(source["start"] as? Double, 1.5)
        XCTAssertEqual(source["source_width"] as? Int, 1920)
        let encoder = JSONEncoder()
        let decoder = JSONDecoder()
        XCTAssertEqual(try decoder.decode(APIJob.self, from: encoder.encode(job)).encodedFrom, job.encodedFrom)
        // Records from before P2-5 have no "encodedFrom".
        var old = job
        old.encodedFrom = nil
        let data = try encoder.encode(old)
        XCTAssertNil(try decoder.decode(APIJob.self, from: data).encodedFrom)
        XCTAssertNil(old.json()["source"])
    }

    func testCapabilities() throws {
        let model = GenerationViewModel()
        let body = try XCTUnwrap(JSONSerialization.jsonObject(with: model.capabilitiesResponse().body) as? [String: Any])
        XCTAssertTrue((body["endpoints"] as? [String])?.contains("POST /api/encode/video") == true)
        let caps = try XCTUnwrap(body["encode_video"] as? [String: Any])
        XCTAssertEqual(caps["endpoint"] as? String, "POST /api/encode/video")
        let parts = try XCTUnwrap(caps["parts"] as? [String: [String: Any]])
        XCTAssertEqual(parts["frames"]?["max_bytes"] as? Int, EncodeFrames.largestPart)
        XCTAssertEqual(parts["media"]?["max_bytes"] as? Int, EncodeMedia.maxBytes)
        XCTAssertEqual(caps["max_concurrent"] as? Int, 1)
        XCTAssertNotNil(caps["format"] as? [String: Any])
    }
}

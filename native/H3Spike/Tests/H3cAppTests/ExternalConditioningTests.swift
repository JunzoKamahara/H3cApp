import Foundation
import XCTest
@testable import H3cApp

/// POST /api/generate as multipart/form-data with text conditioning made
/// elsewhere (GitHub issue #19, C2): the route picked by the media type, the
/// two named parts, the rows checked by the engine's reader, and the body
/// dropped on every way out.
final class ExternalConditioningTests: XCTestCase {
    private let boundary = "h3c-cond-boundary"

    // MARK: Fixtures

    /// A safetensors file of `rows` rows (BF16 values from `value`), with or
    /// without tags, its header keys in the order given.
    static func safetensors(rows: Int = 3, tags: Bool = true, tagValue: UInt8 = 1,
                            metadata: [String: String]? = nil, tagsFirst: Bool = false,
                            value: (Int) -> UInt16 = { UInt16(0x3F80 + ($0 % 64)) }) -> Data {
        let width = 5120
        let embeddingBytes = rows * width * 2
        let meta = metadata ?? ["format_version": "1", "target_space": "minimax-h3-text-5120-pre-refiner",
                                "source_profile": "qwen3-vl-32b-l50-pre-final-norm", "modality": "text"]
        let metaJSON = meta.keys.sorted().map { "\"\($0)\":\"\(meta[$0]!)\"" }.joined(separator: ",")
        var entries: [String] = []
        let embeddingStart = tags && tagsFirst ? rows : 0
        let embedding = "\"embedding\":{\"dtype\":\"BF16\",\"shape\":[\(rows),\(width)],\"data_offsets\":[\(embeddingStart),\(embeddingStart + embeddingBytes)]}"
        let tagStart = tagsFirst ? 0 : embeddingBytes
        let tagEntry = "\"tags\":{\"dtype\":\"U8\",\"shape\":[\(rows)],\"data_offsets\":[\(tagStart),\(tagStart + rows)]}"
        if tags && tagsFirst { entries.append(tagEntry) }
        entries.append(embedding)
        if tags && !tagsFirst { entries.append(tagEntry) }
        entries.append("\"__metadata__\":{\(metaJSON)}")
        let header = Data(("{" + entries.joined(separator: ",") + "}").utf8)
        var file = Data()
        var length = UInt64(header.count).littleEndian
        withUnsafeBytes(of: &length) { file.append(contentsOf: $0) }
        file.append(header)
        var values = Data(count: embeddingBytes)
        values.withUnsafeMutableBytes { raw in
            let words = raw.bindMemory(to: UInt16.self)
            for index in 0 ..< rows * width { words[index] = value(index).littleEndian }
        }
        let tagBytes = Data(repeating: tagValue, count: rows)
        if tags && tagsFirst { file.append(tagBytes) }
        file.append(values)
        if tags && !tagsFirst { file.append(tagBytes) }
        return file
    }

    private struct Part {
        var name: String
        var type: String?
        var data: Data
        var extraHeaders: [String] = []
    }

    private func body(_ parts: [Part], boundary: String? = nil, preamble: String = "", ending: String = "--\r\n") -> Data {
        let boundary = boundary ?? self.boundary
        var body = Data(preamble.utf8)
        for (index, part) in parts.enumerated() {
            var head = (index == 0 ? "" : "\r\n") + "--\(boundary)\r\nContent-Disposition: form-data; name=\"\(part.name)\""
            if part.name == "positive_conditioning" { head += "; filename=\"cond.safetensors\"" }
            head += "\r\n"
            if let type = part.type { head += "Content-Type: \(type)\r\n" }
            for line in part.extraHeaders { head += line + "\r\n" }
            head += "\r\n"
            body.append(Data(head.utf8))
            body.append(part.data)
        }
        body.append(Data("\r\n--\(boundary)\(ending)".utf8))
        return body
    }

    private func params(_ json: String = #"{"seed":7}"#) -> Part {
        Part(name: "params", type: "application/json", data: Data(json.utf8))
    }

    private func conditioning(_ file: Data = ExternalConditioningTests.safetensors(),
                              type: String? = "application/octet-stream") -> Part {
        Part(name: "positive_conditioning", type: type, data: file)
    }

    private func check(_ body: Data, boundary: String? = nil,
                       limits: ExternalConditioningLimits = ExternalConditioningLimits()) -> Result<ExternalGenerateSubmission, HTTPRefusal> {
        ExternalGenerateEndpoint.check(body, boundary: boundary ?? self.boundary, limits: limits)
    }

    /// "status code" of the refusal, or "taken".
    private func refusal(_ body: Data, limits: ExternalConditioningLimits = ExternalConditioningLimits()) -> String {
        switch check(body, limits: limits) {
        case .success: return "taken"
        case .failure(let refusal):
            let json = (try? JSONSerialization.jsonObject(with: refusal.response.body)) as? [String: Any]
            return "\(refusal.response.status) \(json?["code"] as? String ?? "-")"
        }
    }

    // MARK: The rows

    func testTheRowsAreReadAndKeyedByTheirContent() throws {
        let withTags = try ExternalTextRows.parse(Self.safetensors()).get()
        XCTAssertEqual(withTags.rows, 3)
        XCTAssertEqual(withTags.values.count, 3 * 5120 * 2)
        XCTAssertEqual(withTags.tags, Data([1, 1, 1]))
        XCTAssertEqual(withTags.sourceProfile, "qwen3-vl-32b-l50-pre-final-norm")
        XCTAssertEqual(withTags.sha256.count, 64)

        // Tags left out (every tag 1) and another layout: the same rows.
        XCTAssertEqual(try ExternalTextRows.parse(Self.safetensors(tags: false)).get(), withTags)
        XCTAssertEqual(try ExternalTextRows.parse(Self.safetensors(tagsFirst: true)).get(), withTags)

        // One value changed, or another row count: another key.
        let changed = try ExternalTextRows.parse(Self.safetensors(value: { $0 == 9 ? 0x4000 : UInt16(0x3F80 + ($0 % 64)) })).get()
        XCTAssertNotEqual(changed.sha256, withTags.sha256)
        XCTAssertNotEqual(try ExternalTextRows.parse(Self.safetensors(rows: 4)).get().sha256, withTags.sha256)
    }

    func testTheEngineReaderRefusesWhatItDoesNotTake() {
        func reason(_ data: Data) -> String? {
            if case .failure(.invalidConditioning(let reason)) = ExternalTextRows.parse(data) { return reason }
            return nil
        }
        XCTAssertNotNil(reason(Data("not safetensors".utf8)))
        XCTAssertNotNil(reason(Self.safetensors(tagValue: 0)))
        XCTAssertNotNil(reason(Self.safetensors(metadata: ["format_version": "1", "target_space": "other",
                                                         "source_profile": "qwen3-vl-32b-l50-pre-final-norm",
                                                         "modality": "text"])))
        XCTAssertNotNil(reason(Self.safetensors(value: { $0 == 0 ? 0x7FC0 : 0x3F80 }))) // NaN
        XCTAssertNotNil(reason(Self.safetensors().dropLast()))
    }

    /// Rows dumped from the built-in 32B in the C1 check, when they are on
    /// this Mac: the app keys them as the engine's CLI did.
    func testTheAppAndTheEngineAgreeOnTheDigest() throws {
        let url = URL(fileURLWithPath: NSHomeDirectory())
            .appendingPathComponent("H3cApp-models/issue19-run/out/rowsA.safetensors")
        guard let data = try? Data(contentsOf: url) else { throw XCTSkip("the C1 rows are not on this Mac") }
        let rows = try ExternalTextRows.parse(data).get()
        XCTAssertEqual(rows.rows, 35)
        XCTAssertEqual(rows.sha256, "27c9523d60be46f8838b854ac51d2662db85a5859bd6cfc8af2e36bcd83f302b")
    }

    // MARK: The parts

    func testThePartsAreFoundInEitherOrderAndWithAnyBoundary() throws {
        let file = Self.safetensors()
        let first = try check(body([params(), conditioning(file)])).get()
        let second = try check(body([conditioning(file), params()])).get()
        XCTAssertEqual(first.rows, second.rows)
        XCTAssertEqual(first.params, Data(#"{"seed":7}"#.utf8))
        let other = "----WebKitFormBoundary7MA4YWxkTrZu0gW"
        XCTAssertEqual(try check(body([params(), conditioning(file)], boundary: other), boundary: other).get().rows,
                       first.rows)
        // No CRLF after the closing boundary, and the other accepted type.
        XCTAssertEqual(try check(body([params(), conditioning(file, type: "application/x-safetensors")], ending: "--")).get().rows,
                       first.rows)
    }

    /// Bytes inside the file that look like the start of a boundary are the
    /// file's own.
    func testBoundaryLikeBytesInsideAPartAreContent() throws {
        var part = params()
        part.data = Data("{\"note\":\"x".utf8) + Data("\r\n--\(boundary)x".utf8) + Data("\"}".utf8)
        // The framing holds; the part is then refused as JSON.
        XCTAssertEqual(refusal(body([part, conditioning()])), "400 invalid_params")
    }

    func testPartsThatAreNotTheTwoNamedOnesAreRefused() {
        let file = Self.safetensors()
        XCTAssertEqual(refusal(body([params()])), "400 missing_part")
        XCTAssertEqual(refusal(body([conditioning(file)])), "400 missing_part")
        XCTAssertEqual(refusal(body([params(), conditioning(file), params()])), "400 duplicate_part")
        XCTAssertEqual(refusal(body([params(), conditioning(file),
                                     Part(name: "negative_conditioning", type: "application/octet-stream", data: file)])), "400 unknown_part")
        XCTAssertEqual(refusal(body([params(), Part(name: "positive_conditioning", type: "application/octet-stream", data: Data())])), "400 empty_part")
        XCTAssertEqual(refusal(body([Part(name: "params", type: "text/plain", data: Data("{}".utf8)), conditioning(file)])), "415 unsupported_part_type")
        XCTAssertEqual(refusal(body([params(), conditioning(file, type: nil)])), "415 unsupported_part_type")
        var small = ExternalConditioningLimits()
        small.maxConditioningBytes = 1000
        XCTAssertEqual(refusal(body([params(), conditioning(file)]), limits: small), "413 part_too_large")
        small = ExternalConditioningLimits()
        small.maxParamsBytes = 4
        XCTAssertEqual(refusal(body([params(), conditioning(file)]), limits: small), "413 part_too_large")
    }

    func testFramingThatIsNotPlainIsRefused() {
        let file = Self.safetensors()
        XCTAssertEqual(refusal(body([params(), conditioning(file)], preamble: "hello\r\n")), "400 malformed_multipart")
        XCTAssertEqual(refusal(body([params(), conditioning(file)], ending: "--\r\nmore")), "400 malformed_multipart")
        XCTAssertEqual(refusal(body([params(), conditioning(file)], ending: "")), "400 malformed_multipart")
        var encoded = conditioning(file)
        encoded.extraHeaders = ["Content-Transfer-Encoding: base64"]
        XCTAssertEqual(refusal(body([params(), encoded])), "400 malformed_multipart")
        XCTAssertEqual(refusal(body([params(), conditioning(file)]).dropLast(30)), "400 malformed_multipart")
    }

    func testTheParamsMustBeAJSONObject() {
        XCTAssertEqual(refusal(body([params("[1,2]"), conditioning()])), "400 invalid_params")
        XCTAssertEqual(refusal(body([params("{\"seed\":"), conditioning()])), "400 invalid_params")
        XCTAssertEqual(refusal(body([params(), conditioning(Self.safetensors(tagValue: 2))])), "400 invalid_conditioning")
    }

    // MARK: Over HTTP

    private var server: HTTPServer!
    private var slots: ExternalIntakeSlots!
    private let submitted = SubmissionLog()
    private var port: UInt16 { server.boundPort }
    private let auth = "Authorization: Bearer good\r\n"

    private func start(limits: ExternalConditioningLimits = ExternalConditioningLimits()) throws {
        slots = ExternalIntakeSlots()
        let log = submitted
        let endpoint = ExternalGenerateEndpoint(limits: limits, slots: slots,
                                                isAuthorized: { $0.headers["authorization"] == "Bearer good" },
                                                refusalReason: { nil },
                                                submit: { submission, _ in
                                                    log.add(submission)
                                                    return .json(202, submission.rows.summary)
                                                })
        server = HTTPServer(port: 0, gate: { head in
            head.headers["authorization"] == "Bearer good" ? nil : .error(401, "missing or wrong API token")
        }, streamRoutes: [endpoint.route]) { request in
            .json(200, ["path": request.path, "length": request.body.count,
                        "type": request.headers["content-type"] ?? ""])
        }
        try server.start()
    }

    override func tearDown() {
        server?.stop()
    }

    private func request(_ body: Data, host: String? = nil, authorized: Bool = true,
                         type: String? = nil) -> Data {
        var head = "POST /api/generate HTTP/1.1\r\nHost: \(host ?? "127.0.0.1:\(port)")\r\n"
        if authorized { head += auth }
        head += "Content-Type: \(type ?? "multipart/form-data; boundary=\(boundary)")\r\nContent-Length: \(body.count)\r\n\r\n"
        return Data(head.utf8)
    }

    private func exchange(_ data: Data) throws -> RawResponse {
        let client = try RawHTTPClient(port: port)
        client.send(data)
        return RawResponse(client.readToEnd())
    }

    func testAGenerationWithConditioningReachesSubmitChecked() throws {
        try start()
        let payload = body([params(), conditioning()])
        let response = try exchange(request(payload) + payload)
        XCTAssertEqual(response.status, 202)
        XCTAssertEqual(response.json["rows"] as? Int, 3)
        XCTAssertEqual(submitted.count, 1)
        XCTAssertEqual(slots.count, 0)

        // The media type is matched without regard to case.
        let upper = try exchange(request(payload, type: "Multipart/Form-Data; boundary=\(boundary)") + payload)
        XCTAssertEqual(upper.status, 202)
    }

    func testJSONGenerationsStayOnTheOrdinaryRoute() throws {
        try start()
        let json = Data(#"{"prompt":"a fox"}"#.utf8)
        let response = try exchange(request(json, type: "application/json") + json)
        XCTAssertEqual(response.status, 200)
        XCTAssertEqual(response.json["length"] as? Int, json.count)
        XCTAssertEqual(submitted.count, 0)
        // A large body that is not multipart is still held to 1 MiB.
        XCTAssertEqual(try exchange(Data("POST /api/generate HTTP/1.1\r\nHost: 127.0.0.1\r\n\(auth)Content-Type: application/json\r\nContent-Length: \(2 << 20)\r\n\r\n".utf8)).status,
                       413)
    }

    func testRefusalsComeBeforeTheBody() throws {
        try start()
        let started = Date()
        XCTAssertEqual(try exchange(request(Data(count: 900_000), authorized: false)).status, 401)
        // Multipart generations take the stricter Host rule of uploads.
        XCTAssertEqual(try exchange(request(Data(count: 900_000), host: "127.0.0.1")).status, 403)
        XCTAssertEqual(try exchange(request(Data(count: 900_000), host: "evil.example:\(port)")).status, 403)
        // Too large for any conditioning, by its Content-Length alone.
        let tooLarge = try exchange(request(Data(count: ExternalConditioningLimits().maxBodyBytes + 1)))
        XCTAssertEqual(tooLarge.status, 413)
        XCTAssertEqual(tooLarge.json["code"] as? String, "body_too_large")
        XCTAssertLessThan(Date().timeIntervalSince(started), 5)
        XCTAssertEqual(submitted.count, 0)
    }

    func testABodyCutShortOrStalledTakesNothingAndGivesBackItsSlot() throws {
        var limits = ExternalConditioningLimits()
        limits.idleTimeoutSeconds = 1
        try start(limits: limits)
        let payload = body([params(), conditioning()])

        let stalled = try RawHTTPClient(port: port)
        stalled.send(request(payload) + payload.prefix(payload.count / 2))
        let response = RawResponse(stalled.readToEnd())
        XCTAssertEqual(response.status, 408)

        let cut = try RawHTTPClient(port: port)
        cut.send(request(payload) + payload.prefix(payload.count / 2))
        cut.finishSending()
        XCTAssertEqual(cut.readToEnd(), Data())
        let deadline = Date().addingTimeInterval(5)
        while slots.count > 0, Date() < deadline { usleep(20_000) }
        XCTAssertEqual(slots.count, 0)
        XCTAssertEqual(submitted.count, 0)

        // A refused body gives its slot back too.
        let refused = body([params("[]"), conditioning()])
        XCTAssertEqual(try exchange(request(refused) + refused).status, 400)
        XCTAssertEqual(slots.count, 0)
    }

    func testBodiesBeyondTheConcurrentLimitGet429() throws {
        var limits = ExternalConditioningLimits()
        limits.maxConcurrent = 1
        try start(limits: limits)
        let payload = body([params(), conditioning()])
        let first = try RawHTTPClient(port: port)
        first.send(request(payload) + payload.prefix(10))
        let deadline = Date().addingTimeInterval(5)
        while slots.count == 0, Date() < deadline { usleep(20_000) }
        let second = try exchange(request(payload) + payload)
        XCTAssertEqual(second.status, 429)
        XCTAssertEqual(second.json["code"] as? String, "intake_busy")
        first.send(payload.dropFirst(10))
        XCTAssertEqual(RawResponse(first.readToEnd()).status, 202)
        XCTAssertEqual(try exchange(request(payload) + payload).status, 202)
    }

    /// The largest conditioning allowed (2,048 rows) gets through whole, and
    /// so does one of 160 rows (1.6 MB: past the 1 MiB of a JSON request).
    func testTheLargestConditioningIsTaken() throws {
        try start()
        let medium = body([params(), conditioning(Self.safetensors(rows: 160))])
        XCTAssertGreaterThan(medium.count, 1 << 20)
        let taken = try exchange(request(medium) + medium)
        XCTAssertEqual(taken.status, 202)
        XCTAssertEqual(taken.json["rows"] as? Int, 160)
        let payload = body([params(), conditioning(Self.safetensors(rows: 2048))])
        XCTAssertLessThanOrEqual(payload.count, ExternalConditioningLimits().maxBodyBytes)
        let response = try exchange(request(payload) + payload)
        XCTAssertEqual(response.status, 202)
        XCTAssertEqual(response.json["rows"] as? Int, 2048)
        let tooMany = body([params(), conditioning(Self.safetensors(rows: 2049))])
        let refused = try exchange(request(tooMany) + tooMany)
        XCTAssertEqual(refused.status, 400)
        XCTAssertEqual(refused.json["code"] as? String, "invalid_conditioning")
    }
}

final class SubmissionLog: @unchecked Sendable {
    private let lock = NSLock()
    private var items: [ExternalGenerateSubmission] = []
    func add(_ item: ExternalGenerateSubmission) { lock.lock(); items.append(item); lock.unlock() }
    var count: Int { lock.lock(); defer { lock.unlock() }; return items.count }
}

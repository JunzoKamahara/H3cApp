import Foundation
import XCTest
import H3Engine
@testable import H3cApp

/// POST /api/encode/text (GitHub issue #19, Phase 1b) without a model: what
/// the body may hold, the duplicate check, the result as a client gets it,
/// the files kept in memory, and what capabilities say. The encoding itself
/// is checked in the app (docs/plans/ISSUE19_EXTERNAL_CONDITIONING.ja.md).
/// Nothing here writes the app's own job record.
@MainActor
final class TextEncodeAPITests: XCTestCase {
    private func code(_ json: [String: Any]) -> String? {
        guard case .failure(let refusal) = TextEncodeSpec.parse(json) else { return nil }
        return ((try? JSONSerialization.jsonObject(with: refusal.response.body)) as? [String: Any])?["code"] as? String
    }

    private func body(_ response: HTTPResponse) throws -> [String: Any] {
        try XCTUnwrap(JSONSerialization.jsonObject(with: response.body) as? [String: Any])
    }

    func testTheBodyTakesAPromptAndNothingOfTheVideo() throws {
        XCTAssertEqual(try TextEncodeSpec.parse(["prompt": "  a cat\n"]).get().prompt, "a cat")
        XCTAssertEqual(try TextEncodeSpec.parse(["prompt": "a", "text_encoder": "standard", "client_request_id": "c"]).get().prompt, "a")
        XCTAssertEqual(code([:]), "invalid_params")
        XCTAssertEqual(code(["prompt": "  "]), "invalid_params")
        XCTAssertEqual(code(["prompt": 3]), "invalid_params")
        XCTAssertEqual(code(["prompt": "a", "text_encoder": "qwen3vl-4b"]), "unsupported_param")
        XCTAssertEqual(code(["prompt": "a", "text_encoder": true]), "unsupported_param")
        XCTAssertEqual(code(["prompt": "a", "client_request_id": ""]), "invalid_params")
        XCTAssertEqual(code(["prompt": "a", "client_request_id": String(repeating: "x", count: 129)]), "invalid_params")
        for key in ["seconds", "seed", "size_profile", "reference_paths", "negative_prompt", "loras"] {
            XCTAssertEqual(code(["prompt": "a", key: 1]), "unknown_param", key)
        }
    }

    func testTheDuplicateCheckSeesThePromptAsEncoded() throws {
        let a = try TextEncodeSpec.parse(["prompt": "a cat", "client_request_id": "1"]).get()
        let b = try TextEncodeSpec.parse(["prompt": " a cat \n", "text_encoder": "standard"]).get()
        let c = try TextEncodeSpec.parse(["prompt": "a dog"]).get()
        XCTAssertEqual(a.requestHash, b.requestHash)
        XCTAssertNotEqual(a.requestHash, c.requestHash)
        XCTAssertEqual(a.requestHash.count, 32)
    }

    func testWithoutAModelNothingStarts() async throws {
        let model = GenerationViewModel()
        let jobs = model.apiJobs.jobs.count
        let request = HTTPRequest(method: "POST", path: "/api/encode/text", query: [:], headers: [:],
                                  body: Data(#"{"prompt":"a cat"}"#.utf8))
        let response = await model.handleAPIRequest(request)
        XCTAssertEqual(response.status, 503)
        XCTAssertEqual(try body(response)["code"] as? String, "engine_not_ready")
        let refused = await model.handleAPIRequest(HTTPRequest(method: "POST", path: "/api/encode/text", query: [:],
                                                               headers: [:], body: Data(#"{"prompt":"a","seconds":3}"#.utf8)))
        XCTAssertEqual(refused.status, 400)
        let notJSON = await model.handleAPIRequest(HTTPRequest(method: "POST", path: "/api/encode/text", query: [:],
                                                               headers: [:], body: Data("a cat".utf8)))
        XCTAssertEqual(notJSON.status, 400)
        XCTAssertEqual(try body(notJSON)["code"] as? String, "invalid_body")
        XCTAssertEqual(model.apiJobs.jobs.count, jobs)
        XCTAssertNil(model.textEncodeJobID)
    }

    func testTheResultIsTheFileWhileItIsHeld() throws {
        let model = GenerationViewModel()
        let file = ExternalConditioningTests.safetensors()
        let rows = try ExternalTextRows.parse(file).get()
        let encoded = H3EncodedText(rows: rows.rows, sourceProfile: rows.sourceProfile, sha256: rows.sha256, safetensors: file)
        var job = APIJob(id: "t1", clientRequestID: nil, requestHash: "h", kind: APIJob.textEncodeKind, projectPath: nil,
                         state: "running", message: nil, createdAt: Date(), startedAt: Date(), finishedAt: nil,
                         outputs: [], cancelRequested: false, knownFiles: [])
        XCTAssertEqual(model.encodedTextResponse(job).status, 409)
        job.state = "completed"
        job.encodedText = ExternalConditioningRecord(encoded)
        // Completed, but not held (H3cApp quit since, or pushed out).
        let gone = model.encodedTextResponse(job)
        XCTAssertEqual(gone.status, 410)
        XCTAssertEqual(try body(gone)["code"] as? String, "result_gone")
        model.encodedTexts.add(file, job: "t1")
        let answer = model.encodedTextResponse(job)
        XCTAssertEqual(answer.status, 200)
        XCTAssertEqual(answer.body, file)
        XCTAssertEqual(answer.headers["Content-Type"], "application/x-safetensors")
        XCTAssertEqual(answer.headers["X-H3cApp-Rows"], String(rows.rows))
        XCTAssertEqual(answer.headers["X-H3cApp-SHA256"], rows.sha256)
        XCTAssertTrue(answer.headers["Content-Disposition"]?.contains(".safetensors") == true)
        // POST /api/generate takes the file back as it is.
        XCTAssertEqual(try ExternalTextRows.parse(answer.body).get().sha256, rows.sha256)
        // What the job shows: the rows' record, never the prompt.
        let shown = job.json()
        let conditioning = try XCTUnwrap(shown["conditioning"] as? [String: Any])
        XCTAssertEqual(conditioning["sha256"] as? String, rows.sha256)
        XCTAssertEqual(conditioning["rows"] as? Int, rows.rows)
        XCTAssertEqual(conditioning["source_profile"] as? String, "qwen3-vl-32b-l50-pre-final-norm")
        XCTAssertNil(shown["prompt"])
    }

    func testTheStoreKeepsTheNewest() {
        var store = EncodedTextStore()
        for index in 0 ..< EncodedTextStore.maxCount + 2 { store.add(Data([UInt8(index)]), job: "j\(index)") }
        XCTAssertEqual(store.files.count, EncodedTextStore.maxCount)
        XCTAssertNil(store.file("j0"))
        XCTAssertNil(store.file("j1"))
        XCTAssertEqual(store.file("j\(EncodedTextStore.maxCount + 1)"), Data([UInt8(EncodedTextStore.maxCount + 1)]))
        // By size too: three files of 40 MB do not fit in 96 MB.
        var big = EncodedTextStore()
        for index in 0 ..< 3 { big.add(Data(count: 40 << 20), job: "b\(index)") }
        XCTAssertNil(big.file("b0"))
        XCTAssertNotNil(big.file("b1"))
        XCTAssertNotNil(big.file("b2"))
    }

    func testOldJobRecordsStillRead() throws {
        let folder = try UploadTestSupport.temporaryDirectory("text-encode-jobs")
        defer { try? FileManager.default.removeItem(at: folder) }
        let url = folder.appendingPathComponent("api-jobs.json")
        // A record written before encodedText existed.
        let old = #"[{"cancelRequested":false,"createdAt":"2026-12-24T00:00:00Z","id":"o1","kind":"video","#
            + #""knownFiles":[],"outputs":[],"requestHash":"h","state":"completed"}]"#
        try Data(old.utf8).write(to: url)
        let store = APIJobStore(fileURL: url)
        XCTAssertEqual(store.job("o1")?.state, "completed")
        XCTAssertNil(store.job("o1")?.encodedText)
        // A text job written and read back keeps its record.
        let file = ExternalConditioningTests.safetensors()
        let rows = try ExternalTextRows.parse(file).get()
        let job = APIJob(id: "t2", clientRequestID: "c", requestHash: "h2", kind: APIJob.textEncodeKind, projectPath: nil,
                         state: "completed", message: nil, createdAt: Date(), startedAt: Date(), finishedAt: Date(),
                         outputs: [], cancelRequested: false, knownFiles: [],
                         encodedText: ExternalConditioningRecord(H3EncodedText(rows: rows.rows, sourceProfile: rows.sourceProfile,
                                                                               sha256: rows.sha256, safetensors: file)))
        XCTAssertTrue(store.addSaved(job))
        XCTAssertEqual(APIJobStore(fileURL: url).job("t2")?.encodedText?.sha256, rows.sha256)
    }

    func testCapabilitiesDescribeIt() throws {
        let model = GenerationViewModel()
        let caps = try body(model.capabilitiesResponse())
        XCTAssertTrue((caps["endpoints"] as? [String])?.contains("POST /api/encode/text") == true)
        let encode = try XCTUnwrap(caps["text_encode"] as? [String: Any])
        XCTAssertEqual(encode["available"] as? Bool, model.modelFamily == .h3 && model.modelHasOwnTextEncoder)
        XCTAssertEqual(encode["max_rows"] as? Int, 2048)
        XCTAssertEqual(encode["pictures"] as? Bool, false)
        let gives = try XCTUnwrap(encode["gives"] as? [String: Any])
        let metadata = try XCTUnwrap(gives["metadata"] as? [String: String])
        // What it gives is what external_conditioning takes.
        let takes = try XCTUnwrap((caps["external_conditioning"] as? [String: Any])?["format"] as? [String: Any])
        let taken = try XCTUnwrap(takes["metadata"] as? [String: [String]])
        for (key, value) in metadata { XCTAssertTrue(taken[key]?.contains(value) == true, key) }
        let bodyKeys = try XCTUnwrap(encode["body"] as? [String: Any]).keys
        XCTAssertEqual(Set(bodyKeys), TextEncodeSpec.keys)
        let records = try XCTUnwrap(encode["records"] as? [String: Any])
        XCTAssertEqual(records["stores_prompt"] as? Bool, false)
    }
}

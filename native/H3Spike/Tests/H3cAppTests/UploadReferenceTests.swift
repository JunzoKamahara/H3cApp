import XCTest
import H3Engine
@testable import H3cApp

/// "upload:<upload_id>" in a request (GitHub issue #18): which fields take
/// one, how a request is rewritten with the paths the uploads stand for, and
/// what the API answers for uploads that are gone, misnamed or in a field
/// that takes no image. Nothing is generated.
final class UploadReferenceTests: XCTestCase {
    private let a = UUID(uuidString: "11111111-2222-3333-4444-555555555555")!
    private let b = UUID(uuidString: "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee")!
    private var refA: String { "upload:" + a.uuidString.lowercased() }
    private var refB: String { "upload:" + b.uuidString.lowercased() }

    func testOnlyUploadRefsAreUploads() throws {
        XCTAssertNil(try UploadReferences.id("/Users/me/picture.png"))
        XCTAssertNil(try UploadReferences.id("picture.png"))
        XCTAssertEqual(try UploadReferences.id(refA), a)
        XCTAssertEqual(try UploadReferences.id("upload:" + a.uuidString), a, "upper case is the same upload")
        for bad in ["upload:", "upload:abc", "upload:" + a.uuidString.lowercased() + "x",
                    "upload:{" + a.uuidString + "}", "upload: " + a.uuidString.lowercased(),
                    "upload:" + a.uuidString.lowercased().replacingOccurrences(of: "-", with: "")] {
            XCTAssertThrowsError(try UploadReferences.id(bad), bad) {
                XCTAssertEqual(($0 as? UploadReferences.Problem)?.code, "malformed_upload_ref", bad)
            }
        }
    }

    func testAnImageRequestNamesUploadsInItsReferences() throws {
        let json: [String: Any] = ["kind": "image", "prompt": refB, "references": [refA, "/tmp/other.png", refA, refB]]
        XCTAssertEqual(try UploadReferences.ids(in: json, kind: "image"), [a, b])
        let rewritten = try UploadReferences.rewrite(json, kind: "image", paths: [a: "/p/a.png", b: "/p/b.png"])
        XCTAssertEqual(rewritten["references"] as? [String], ["/p/a.png", "/tmp/other.png", "/p/a.png", "/p/b.png"],
                       "order and repeats stay")
        XCTAssertEqual(rewritten["prompt"] as? String, refB, "a prompt is never a path")
        XCTAssertEqual(rewritten["kind"] as? String, "image")
        // A video's fields mean nothing in an image request.
        XCTAssertEqual(try UploadReferences.ids(in: ["kind": "image", "first_frame_path": refA], kind: "image"), [])
    }

    func testAVideoRequestNamesUploadsInItsImageFields() throws {
        let json: [String: Any] = [
            "first_frame_path": refA,
            "last_frame_path": "/tmp/last.png",
            "reference_paths": [["path": refB, "weight": 0.5], refA, 7],
            "clips": [["first_frame_path": refB, "reference_paths": [refA], "prompt": refA], "not a clip"],
            "references": [refB],
        ]
        XCTAssertEqual(try UploadReferences.ids(in: json, kind: "video"), [a, b])
        let rewritten = try UploadReferences.rewrite(json, kind: "video", paths: [a: "/p/a.png", b: "/p/b.png"])
        XCTAssertEqual(rewritten["first_frame_path"] as? String, "/p/a.png")
        XCTAssertEqual(rewritten["last_frame_path"] as? String, "/tmp/last.png")
        let references = try XCTUnwrap(rewritten["reference_paths"] as? [Any])
        let object = try XCTUnwrap(references[0] as? [String: Any])
        XCTAssertEqual(object["path"] as? String, "/p/b.png")
        XCTAssertEqual(object["weight"] as? Double, 0.5, "the object keeps its other keys")
        XCTAssertEqual(references[1] as? String, "/p/a.png")
        XCTAssertEqual(references[2] as? Int, 7, "what is not a path is left to the request's own checks")
        let clips = try XCTUnwrap(rewritten["clips"] as? [Any])
        let clip = try XCTUnwrap(clips[0] as? [String: Any])
        XCTAssertEqual(clip["first_frame_path"] as? String, "/p/b.png")
        XCTAssertEqual(clip["reference_paths"] as? [String], ["/p/a.png"])
        XCTAssertEqual(clip["prompt"] as? String, refA)
        XCTAssertEqual(clips[1] as? String, "not a clip")
        XCTAssertEqual(rewritten["references"] as? [String], [refB], "an image request's field is not a video's")
    }

    func testAnUploadIsNeverASound() {
        for json: [String: Any] in [["forced_audio_path": refA], ["clips": [["audio_path": refA]]]] {
            XCTAssertThrowsError(try UploadReferences.ids(in: json, kind: "video")) {
                XCTAssertEqual(($0 as? UploadReferences.Problem)?.code, "upload_not_allowed")
            }
        }
        // Paths there are left alone.
        XCTAssertEqual(try UploadReferences.ids(in: ["forced_audio_path": "/tmp/a.wav"], kind: "video"), [])
    }

    func testAMisnamedUploadIsRefusedWhereverItIs() {
        XCTAssertThrowsError(try UploadReferences.ids(in: ["clips": [["last_frame_path": "upload:nope"]]], kind: "video")) {
            XCTAssertEqual(($0 as? UploadReferences.Problem)?.code, "malformed_upload_ref")
            XCTAssertEqual(($0 as? UploadReferences.Problem)?.response.status, 400)
        }
    }
}

/// What the API answers for uploads, with a store of the tests' own.
@MainActor
final class UploadAPITests: XCTestCase {
    private var folder: URL!
    private var model: GenerationViewModel!

    override func setUp() async throws {
        folder = try UploadTestSupport.temporaryDirectory("h3-upload-api")
        model = GenerationViewModel()
        model.uploadStore = APIUploadStore(directory: folder.appendingPathComponent("APIUploads"))
    }

    override func tearDown() async throws {
        model = nil
        try? FileManager.default.removeItem(at: folder)
    }

    private func post(_ path: String, _ json: [String: Any]) -> HTTPRequest {
        HTTPRequest(method: "POST", path: path, query: [:], headers: ["content-type": "application/json"],
                    body: try! JSONSerialization.data(withJSONObject: json))
    }

    private func object(_ response: HTTPResponse) -> [String: Any] {
        ((try? JSONSerialization.jsonObject(with: response.body)) as? [String: Any]) ?? [:]
    }

    func testAGenerationNamingAnUploadThatIsGoneIsRefused() async {
        let ref = "upload:" + UUID().uuidString.lowercased()
        let response = await model.handleGenerateWithUploads(post("/api/generate", ["prompt": "a cat", "first_frame_path": ref]))
        XCTAssertEqual(response.status, 404)
        XCTAssertEqual(object(response)["code"] as? String, "upload_not_found")
        XCTAssertFalse(model.isGenerating)
    }

    func testAGenerationNamingAnUploadWronglyIsRefused() async throws {
        var response = await model.handleGenerateWithUploads(post("/api/generate", ["prompt": "a cat", "first_frame_path": "upload:12"]))
        XCTAssertEqual(response.status, 400)
        XCTAssertEqual(object(response)["code"] as? String, "malformed_upload_ref")

        response = await model.handleGenerateWithUploads(
            post("/api/generate", ["prompt": "a cat", "forced_audio_path": "upload:" + UUID().uuidString.lowercased()]))
        XCTAssertEqual(response.status, 400)
        XCTAssertEqual(object(response)["code"] as? String, "upload_not_allowed")

        // The uploads folder is reached only through "upload:".
        let record = try UploadTestSupport.storeUpload(UploadTestSupport.png(), in: model.uploadStore)
        let path = model.uploadStore.path(of: record)
        response = await model.handleGenerateWithUploads(post("/api/generate", ["prompt": "a cat", "first_frame_path": path]))
        XCTAssertEqual(response.status, 400)
        XCTAssertEqual(object(response)["code"] as? String, "upload_path_not_allowed")
        response = await model.handleGenerateWithUploads(
            post("/api/generate", ["kind": "image", "prompt": "a cat", "references": [path]]))
        XCTAssertEqual(object(response)["code"] as? String, "upload_path_not_allowed")
        XCTAssertFalse(model.isGenerating)
    }

    func testValidateAnswersAnUploadThatIsGoneWithValidFalse() async {
        let ref = "upload:" + UUID().uuidString.lowercased()
        let response = await model.handleValidateOrDraftWithUploads(
            post("/api/validate", ["prompt": "a cat", "first_frame_path": ref]), draft: false)
        XCTAssertEqual(response.status, 200)
        let answer = object(response)
        XCTAssertEqual(answer["valid"] as? Bool, false)
        XCTAssertEqual(answer["status"] as? Int, 404)
        XCTAssertEqual(answer["code"] as? String, "upload_not_found")
        XCTAssertNotNil(answer["form_revision"])
        // A draft says so as it is.
        let draft = await model.handleValidateOrDraftWithUploads(
            post("/api/draft", ["prompt": "a cat", "first_frame_path": ref]), draft: true)
        XCTAssertEqual(draft.status, 404)
    }

    func testValidateNamesTheUploadAsItWasSent() async throws {
        let record = try UploadTestSupport.storeUpload(UploadTestSupport.png(), in: model.uploadStore)
        let before = model.formRevision
        let response = await model.handleValidateOrDraftWithUploads(
            post("/api/validate", ["prompt": "a cat", "first_frame_path": record.ref]), draft: false)
        XCTAssertEqual(response.status, 200)
        let text = try XCTUnwrap(String(data: response.body, encoding: .utf8))
        XCTAssertFalse(text.contains("APIUploads"), "the caches folder is never shown")
        let normalized = try XCTUnwrap(object(response)["normalized"] as? [String: Any])
        XCTAssertEqual(normalized["firstFrame"] as? String, record.ref, "the form, as a draft names it")
        XCTAssertEqual(model.formRevision, before, "validate changes nothing")
        // Nothing is held once it has answered: the upload can be deleted.
        XCTAssertEqual(model.handleUploadDelete(HTTPRequest(method: "DELETE", path: "/api/uploads/\(record.id.uuidString.lowercased())",
                                                            query: [:], headers: [:], body: Data())).status, 204)
    }

    func testDeletingAnUpload() throws {
        func delete(_ rest: String) -> HTTPResponse {
            model.handleUploadDelete(HTTPRequest(method: "DELETE", path: "/api/uploads/" + rest, query: [:], headers: [:], body: Data()))
        }
        let record = try UploadTestSupport.storeUpload(UploadTestSupport.png(), in: model.uploadStore)
        let id = record.id.uuidString.lowercased()
        // In use by a job: kept.
        let lease = try model.uploadStore.acquire([record.id])
        var response = delete(id)
        XCTAssertEqual(response.status, 409)
        XCTAssertEqual(object(response)["code"] as? String, "upload_in_use")
        model.uploadStore.release(lease)
        response = delete(id)
        XCTAssertEqual(response.status, 204)
        XCTAssertTrue(response.body.isEmpty)
        XCTAssertNil(model.uploadStore.record(record.id))
        XCTAssertFalse(FileManager.default.fileExists(atPath: model.uploadStore.path(of: record)))
        response = delete(id)
        XCTAssertEqual(response.status, 404)
        XCTAssertEqual(object(response)["code"] as? String, "upload_not_found")
        for bad in ["nope", id + "/x", "upload:" + id, ""] {
            response = delete(bad)
            XCTAssertEqual(response.status, 400, bad)
            XCTAssertEqual(object(response)["code"] as? String, "malformed_upload_id", bad)
        }
    }

    func testStatusNamesAFormUploadAsAnUpload() throws {
        let record = try UploadTestSupport.storeUpload(UploadTestSupport.png(), in: model.uploadStore)
        let path = model.uploadStore.path(of: record)
        let answer = HTTPResponse.json(200, ["first_frame_path": path, "other": "/tmp/upload-x.png", "list": [path]])
        let replaced = object(model.replacingUploadPaths(in: answer))
        XCTAssertEqual(replaced["first_frame_path"] as? String, record.ref)
        XCTAssertEqual(replaced["other"] as? String, "/tmp/upload-x.png")
        XCTAssertEqual(replaced["list"] as? [String], [record.ref])
        // Answers without one are passed on as they are.
        let plain = HTTPResponse.json(200, ["prompt": "a cat"])
        XCTAssertEqual(model.replacingUploadPaths(in: plain).body, plain.body)
    }

    /// A draft without a project leaves the upload's image in the form. Once
    /// the upload is deleted (or has expired) the form still names it as an
    /// upload: answers show upload:<id>, never the caches folder, and
    /// generating from the form gets 404 upload_not_found (docs/API.md).
    func testAFormUploadThatIsGoneIsStillNamedAsAnUpload() throws {
        let record = try UploadTestSupport.storeUpload(UploadTestSupport.png(), in: model.uploadStore)
        let path = model.uploadStore.path(of: record)
        model.creationMethod = .image
        model.imageInputMode = .firstLastFrame
        model.firstFramePath = path
        XCTAssertEqual(model.handleUploadDelete(HTTPRequest(method: "DELETE", path: "/api/uploads/\(record.id.uuidString.lowercased())",
                                                            query: [:], headers: [:], body: Data())).status, 204)
        let replaced = object(model.replacingUploadPaths(in: .json(200, ["first_frame_path": path])))
        XCTAssertEqual(replaced["first_frame_path"] as? String, record.ref)
        let response = model.handleGenerateWithJob(post("/api/generate", ["from_form": true]))
        XCTAssertEqual(response.status, 404)
        XCTAssertEqual(object(response)["code"] as? String, "upload_not_found")
        XCTAssertFalse(model.isGenerating)
    }

    /// A generation started from the window with an upload in the form (a
    /// draft made without a project) holds it while it runs, as an API job
    /// does; one that is gone leaves the others held. The hold ends once
    /// the generation has stopped and no next one began at once.
    func testAGenerationFromTheWindowHoldsTheFormUploads() async throws {
        func delete(_ record: APIUploadRecord) -> Int {
            model.handleUploadDelete(HTTPRequest(method: "DELETE", path: "/api/uploads/\(record.id.uuidString.lowercased())",
                                                 query: [:], headers: [:], body: Data())).status
        }
        let first = try UploadTestSupport.storeUpload(UploadTestSupport.png(), in: model.uploadStore)
        let second = try UploadTestSupport.storeUpload(UploadTestSupport.png(), in: model.uploadStore)
        let gone = try UploadTestSupport.storeUpload(UploadTestSupport.png(), in: model.uploadStore)
        let unused = try UploadTestSupport.storeUpload(UploadTestSupport.png(), in: model.uploadStore)
        model.generationKind = .video
        model.creationMethod = .image
        model.imageInputMode = .firstLastFrame
        model.firstFramePath = model.uploadStore.path(of: first)
        model.lastFramePath = model.uploadStore.path(of: second)
        model.referenceImages = [H3ReferenceInput(path: model.uploadStore.path(of: gone))]
        // What the form keeps from another mode or the image side: not read.
        model.imageEditReferences = [model.uploadStore.path(of: unused)]
        XCTAssertEqual(delete(gone), 204)
        model.holdFormUploadsWhileGenerating(true)
        XCTAssertEqual(model.generationUploadLeases.count, 2)
        XCTAssertEqual(delete(first), 409)
        XCTAssertEqual(delete(second), 409)
        XCTAssertEqual(delete(unused), 204)
        // Stopped and begun again at once (a batch's next video): still held.
        model.holdFormUploadsWhileGenerating(false)
        model.holdFormUploadsWhileGenerating(true)
        XCTAssertEqual(model.generationUploadLeases.count, 2)
        // Stopped: released once nothing began again.
        model.holdFormUploadsWhileGenerating(false)
        for _ in 0..<20 where !model.generationUploadLeases.isEmpty { await Task.yield() }
        XCTAssertTrue(model.generationUploadLeases.isEmpty)
        XCTAssertEqual(delete(first), 204)
        XCTAssertEqual(delete(second), 204)
        // A form without uploads holds nothing.
        model.firstFramePath = folder.appendingPathComponent("elsewhere.png").path
        model.lastFramePath = nil
        model.referenceImages = []
        model.imageEditReferences = []
        model.holdFormUploadsWhileGenerating(true)
        XCTAssertTrue(model.generationUploadLeases.isEmpty)
        model.holdFormUploadsWhileGenerating(false)
    }

    /// The inputs a generation reads, by kind and 作り方: the form keeps the
    /// others for when the user switches back, and nothing reads them.
    func testOnlyTheInputsInUseAreActive() {
        model.firstFramePath = "/f.png"
        model.lastFramePath = "/l.png"
        model.referenceImages = [H3ReferenceInput(path: "/r.png")]
        model.imageEditReferences = ["/e.png"]
        model.creationMethod = .text
        XCTAssertEqual(model.activeFormInputPaths(kind: .video), [])
        model.creationMethod = .image
        model.imageInputMode = .firstLastFrame
        XCTAssertEqual(model.activeFormInputPaths(kind: .video), ["/f.png", "/l.png"])
        model.imageInputMode = .referenceImage
        XCTAssertEqual(model.activeFormInputPaths(kind: .video), ["/r.png"])
        XCTAssertEqual(model.activeFormInputPaths(kind: .image), ["/e.png"])
        XCTAssertEqual(Set(model.formInputPaths), ["/f.png", "/l.png", "/r.png", "/e.png"])
    }

    /// A draft without a project put an upload in the first frame; the user
    /// then switched to Text in the window and the upload went. Generating
    /// from the form reads no image, so it is not refused for it.
    func testAnUploadLeftInAnotherModeDoesNotBlockGeneratingFromTheForm() throws {
        let record = try UploadTestSupport.storeUpload(UploadTestSupport.png(), in: model.uploadStore)
        model.creationMethod = .image
        model.imageInputMode = .firstLastFrame
        model.firstFramePath = model.uploadStore.path(of: record)
        try model.uploadStore.delete(record.id)
        XCTAssertEqual(object(model.handleGenerateWithJob(post("/api/generate", ["from_form": true])))["code"] as? String,
                       "upload_not_found")
        model.creationMethod = .text
        let response = model.handleGenerateWithJob(post("/api/generate", ["from_form": true]))
        XCTAssertNotEqual(response.status, 404)
        XCTAssertNotEqual(object(response)["code"] as? String, "upload_not_found")
        XCTAssertFalse(model.isGenerating)
    }

    /// The same through isGenerating itself, as every generation sets it
    /// (here an image edit's wait for its pictures to be copied).
    func testIsGeneratingHoldsTheFormUploads() async throws {
        let record = try UploadTestSupport.storeUpload(UploadTestSupport.png(), in: model.uploadStore)
        let delete = HTTPRequest(method: "DELETE", path: "/api/uploads/\(record.id.uuidString.lowercased())",
                                 query: [:], headers: [:], body: Data())
        model.generationKind = .image
        model.imageEditReferences = [model.uploadStore.path(of: record)]
        model.imageReferenceCopyBegan()
        XCTAssertTrue(model.isGenerating)
        XCTAssertEqual(model.handleUploadDelete(delete).status, 409)
        XCTAssertFalse(model.imageReferenceCopyEnded())
        for _ in 0..<20 where !model.generationUploadLeases.isEmpty { await Task.yield() }
        XCTAssertEqual(model.handleUploadDelete(delete).status, 204)
    }

    func testCapabilitiesTellClientsHowToUpload() throws {
        let response = model.capabilitiesResponse()
        let capabilities = object(response)
        let endpoints = try XCTUnwrap(capabilities["endpoints"] as? [String])
        XCTAssertTrue(endpoints.contains("POST /api/uploads"))
        XCTAssertTrue(endpoints.contains("DELETE /api/uploads/{upload_id}"))
        let uploads = try XCTUnwrap(capabilities["uploads"] as? [String: Any])
        // Nothing new is taken until the isolated decoder is in (v1.1 C3).
        XCTAssertEqual(uploads["enabled"] as? Bool, UploadFeature.unavailableReason == nil)
        XCTAssertEqual(uploads["field"] as? String, "file")
        XCTAssertEqual(uploads["ref_prefix"] as? String, "upload:")
        XCTAssertEqual(uploads["allowed_content_types"] as? [String], ["image/png", "image/jpeg", "image/webp"])
        XCTAssertEqual(uploads["max_bytes"] as? Int, 32 << 20)
        XCTAssertEqual(uploads["max_pixels"] as? Int, 33_554_432)
        XCTAssertEqual(uploads["ttl_seconds"] as? Int, 86_400)
        XCTAssertEqual(uploads["requires_content_length"] as? Bool, true)
        XCTAssertEqual(uploads["max_stored_bytes"] as? Int, 167_772_160)
        XCTAssertEqual(uploads["stored_content_type"] as? String, "image/png")
        XCTAssertEqual(uploads["max_concurrent_decodes"] as? Int, 1)
        XCTAssertEqual(uploads["normalization_profile"] as? String, "png-rgba8-v1")
    }

    func testEveryEndpointRefusesAPathIntoTheUploadsFolders() async throws {
        let store = model.uploadStore
        let record = try UploadTestSupport.storeUpload(UploadTestSupport.png(), in: store)
        let path = store.path(of: record)
        let firmlinked = "/System/Volumes/Data" + (realpath(path, nil).map { defer { free($0) }; return String(cString: $0) } ?? path)
        let staging = store.directory.appendingPathComponent(".staging/whatever/image").path
        let cases: [(String, [String: Any])] = [
            ("/api/project/import-image", ["path": path]),
            ("/api/project/import-image", ["paths": ["/tmp/a.png", firmlinked]]),
            ("/api/project/import-video", ["path": staging]),
            ("/api/project/show-image", ["path": path]),
            ("/api/project/join", ["paths": [path]]),
            ("/api/upscale-file", ["path": firmlinked, "output": "/tmp/out.mp4"]),
            ("/api/models/import", ["files": [path]]),
            ("/api/models/import", ["folder": store.directory.path]),
            ("/api/project/open", ["path": store.directory.path]),
            ("/api/generate", ["prompt": "a cat", "first_frame_path": firmlinked]),
            ("/api/generate", ["prompt": "a cat", "clips": [["reference_paths": [["path": path]]]]]),
            ("/api/draft", ["prompt": "a cat", "reference_paths": [staging]]),
        ]
        for (endpoint, body) in cases {
            let response = await model.handleAPIRequest(post(endpoint, body))
            XCTAssertEqual(response.status, 400, endpoint)
            XCTAssertEqual(object(response)["code"] as? String, "upload_path_not_allowed", endpoint)
        }
        let query = HTTPRequest(method: "GET", path: "/api/preview", query: ["path": path], headers: [:], body: Data())
        let response = await model.handleAPIRequest(query)
        XCTAssertEqual(object(response)["code"] as? String, "upload_path_not_allowed")
        XCTAssertFalse(model.isGenerating)
        XCTAssertNotNil(store.record(record.id)) // still there, unread
    }

    func testAFailureInTheUploadsFolderNamesNoPath() throws {
        let store = model.uploadStore
        _ = store.count
        let reservation = try store.reserve(bodyBytes: 100)
        defer { store.finish(reservation) }
        let staging = store.directory.appendingPathComponent(".staging")
        XCTAssertEqual(chmod(staging.path, 0o500), 0)
        defer { chmod(staging.path, 0o700) }
        do {
            _ = try store.makeStaging(for: reservation)
            XCTFail("the staging folder was made")
        } catch let error as UploadStoreError {
            let response = error.response
            let text = String(decoding: response.body, as: UTF8.self)
            XCTAssertEqual(response.status, 500)
            XCTAssertEqual(object(response)["code"] as? String, "upload_storage_failed")
            XCTAssertFalse(text.contains(folder.path))
            XCTAssertFalse(text.contains(reservation.id.uuidString))
            XCTAssertFalse(text.contains("/"))
        }
    }
}

import Foundation
import XCTest
@testable import H3cApp

/// GET /api/jobs/{id}/result (GitHub issue #19): a job's result file for a
/// client on another machine, streamed from the file, never read whole.
final class JobResultTests: XCTestCase {
    private func job(_ state: String, outputs: [APIJob.Output]) -> APIJob {
        APIJob(id: "j1", clientRequestID: nil, requestHash: "h", kind: "video", projectPath: nil, state: state,
               message: nil, createdAt: Date(), startedAt: nil, finishedAt: nil, outputs: outputs,
               cancelRequested: false, knownFiles: [])
    }

    private func code(_ response: HTTPResponse) -> String? {
        (try? JSONSerialization.jsonObject(with: response.body) as? [String: Any])?["code"] as? String
    }

    func testWhatIsAnswered() throws {
        let folder = try UploadTestSupport.temporaryDirectory("job-result")
        defer { try? FileManager.default.removeItem(at: folder) }
        let video = folder.appendingPathComponent("20261223-190231_seed1919.mp4")
        let bytes = Data((0 ..< 3_000_000).map { UInt8($0 % 251) })
        try bytes.write(to: video)

        XCTAssertEqual(GenerationViewModel.resultResponse(for: nil, id: "x").status, 404)
        let running = GenerationViewModel.resultResponse(for: job("running", outputs: []), id: "j1")
        XCTAssertEqual(running.status, 409)
        XCTAssertEqual(code(running), "job_not_completed")
        XCTAssertEqual(code(GenerationViewModel.resultResponse(for: job("completed", outputs: []), id: "j1")), "no_result")

        let done = job("completed", outputs: [.init(file: video.lastPathComponent, path: video.path, joinedClips: false)])
        let ok = GenerationViewModel.resultResponse(for: done, id: "j1")
        XCTAssertEqual(ok.status, 200)
        XCTAssertEqual(ok.headers["Content-Type"], "video/mp4")
        XCTAssertEqual(ok.headers["Content-Disposition"], "attachment; filename=\"20261223-190231_seed1919.mp4\"")
        XCTAssertEqual(ok.file?.length, bytes.count)
        XCTAssertTrue(ok.body.isEmpty)

        // The file is held open: what is sent is what was there when answered.
        XCTAssertEqual(Data(try sent(ok)), bytes)

        try FileManager.default.removeItem(at: video)
        let gone = GenerationViewModel.resultResponse(for: done, id: "j1")
        XCTAssertEqual(gone.status, 410)
        XCTAssertEqual(code(gone), "result_gone")
        // A folder is not a file to send.
        let folderJob = job("completed", outputs: [.init(file: "x", path: folder.path, joinedClips: false)])
        XCTAssertEqual(GenerationViewModel.resultResponse(for: folderJob, id: "j1").status, 410)
    }

    /// The bytes HTTPServer.write puts on a socket for `response`.
    private func sent(_ response: HTTPResponse) throws -> Data {
        var pair: [Int32] = [0, 0]
        XCTAssertEqual(socketpair(AF_UNIX, SOCK_STREAM, 0, &pair), 0)
        let writer = Thread { HTTPServer.write(response, to: pair[0]); close(pair[0]) }
        writer.start()
        var all = Data()
        var chunk = [UInt8](repeating: 0, count: 1 << 16)
        while true {
            let n = read(pair[1], &chunk, chunk.count)
            if n <= 0 { break }
            all.append(contentsOf: chunk[0 ..< n])
        }
        close(pair[1])
        let head = try XCTUnwrap(all.range(of: Data("\r\n\r\n".utf8)))
        let text = String(decoding: all[..<head.lowerBound], as: UTF8.self)
        XCTAssertTrue(text.contains("Content-Length: \(response.file?.length ?? -1)"), text)
        return all[head.upperBound...]
    }

    @MainActor func testCapabilitiesNameIt() throws {
        let body = try XCTUnwrap(JSONSerialization.jsonObject(with: GenerationViewModel().capabilitiesResponse().body) as? [String: Any])
        XCTAssertTrue((body["endpoints"] as? [String] ?? []).contains("GET /api/jobs/{id}/result"))
        let result = (body["external_conditioning"] as? [String: Any])?["result"] as? [String: Any]
        XCTAssertEqual(result?["file"] as? String, "GET /api/jobs/{job_id}/result (the MP4 itself, for a client on another machine)")
    }
}

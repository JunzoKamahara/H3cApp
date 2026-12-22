import Darwin
import Foundation
import XCTest
@testable import H3cApp

/// No request names a file in the uploads folders by path, however it is
/// spelled (GitHub issue #18, v1.1 4.4, P01-P02): the current store, its
/// staging folder and the first design's folder, by real path and identity.
final class ProtectedPathsTests: XCTestCase {
    private var root: URL!
    private var store: URL!
    private var legacy: URL!
    private var outside: URL!
    private var kept: URL!
    private var staged: URL!
    private var old: URL!

    private var folders: [ProtectedFolder] { [ProtectedFolder(path: store.path), ProtectedFolder(path: legacy.path)] }
    private func verdict(_ path: String) -> ProtectedPathSnapshot.Verdict {
        ProtectedPathSnapshot(folders).verdict(for: path)
    }

    override func setUpWithError() throws {
        // The real path: /var is a link to /private/var.
        let base = try UploadTestSupport.temporaryDirectory("protected-paths")
        root = URL(fileURLWithPath: realpathString(base.path))
        let caches = root.appendingPathComponent("Caches/dev.example.h3c", isDirectory: true)
        store = caches.appendingPathComponent("APIUploads-v2", isDirectory: true)
        legacy = caches.appendingPathComponent("APIUploads", isDirectory: true)
        outside = root.appendingPathComponent("Pictures", isDirectory: true)
        let fm = FileManager.default
        try fm.createDirectory(at: store.appendingPathComponent(".staging/r1"), withIntermediateDirectories: true)
        try fm.createDirectory(at: legacy, withIntermediateDirectories: true)
        try fm.createDirectory(at: outside, withIntermediateDirectories: true)
        kept = store.appendingPathComponent("upload-0b7e2a54-0000-4000-8000-000000000001.png")
        staged = store.appendingPathComponent(".staging/r1/image")
        old = legacy.appendingPathComponent("upload-0b7e2a54-0000-4000-8000-000000000002.jpg")
        for url in [kept!, staged!, old!, outside.appendingPathComponent("ok.png")] {
            try Data("x".utf8).write(to: url)
        }
    }

    override func tearDownWithError() throws {
        chmod(root.appendingPathComponent("locked").path, 0o700)
        try? FileManager.default.removeItem(at: root)
    }

    private func realpathString(_ path: String) -> String {
        guard let resolved = realpath(path, nil) else { return path }
        defer { free(resolved) }
        return String(cString: resolved)
    }

    func testTheFoldersAndWhatIsInThemAreProtected() {
        XCTAssertEqual(verdict(kept.path), .protected)
        XCTAssertEqual(verdict(store.path), .protected)
        XCTAssertEqual(verdict(store.path + "/"), .protected)
        XCTAssertEqual(verdict(staged.path), .protected)
        XCTAssertEqual(verdict(store.appendingPathComponent(".staging").path), .protected)
        XCTAssertEqual(verdict(old.path), .protected)
        XCTAssertEqual(verdict(legacy.path), .protected)
        // Not there yet: a staging file named before it is written.
        XCTAssertEqual(verdict(store.appendingPathComponent(".staging/r2/image").path), .protected)
        XCTAssertEqual(verdict(legacy.appendingPathComponent("later/x.png").path), .protected)
    }

    func testOtherPathsAndTextAreAllowed() {
        XCTAssertEqual(verdict(outside.appendingPathComponent("ok.png").path), .allowed)
        XCTAssertEqual(verdict(outside.appendingPathComponent("missing.png").path), .allowed)
        XCTAssertEqual(verdict(store.deletingLastPathComponent().path), .allowed) // the folder above
        XCTAssertEqual(verdict(root.appendingPathComponent("Caches/dev.example.h3c/APIUploads-v3/x").path), .allowed)
        XCTAssertEqual(verdict("a cat / a dog"), .allowed)
        XCTAssertEqual(verdict("/imagine a cat"), .allowed)
        XCTAssertEqual(verdict("plain words"), .allowed)
        XCTAssertEqual(verdict("/" + String(repeating: "long ", count: 80)), .allowed) // names nothing
    }

    func testFirmlinksAndLetterCaseDoNotGetAround() throws {
        let data = "/System/Volumes/Data" + kept.path
        try XCTSkipUnless(FileManager.default.fileExists(atPath: data), "no Data volume firmlink here")
        XCTAssertEqual(verdict(data), .protected)
        XCTAssertEqual(verdict("/System/Volumes/Data" + staged.path), .protected)
        XCTAssertEqual(verdict(kept.path.uppercased()), .protected)
        XCTAssertEqual(verdict(store.path.replacingOccurrences(of: "APIUploads-v2", with: "apiuploads-V2") + "/x.png"),
                       .protected)
    }

    func testLinksDoNotGetAround() throws {
        let fm = FileManager.default
        let fileLink = outside.appendingPathComponent("link.png")
        try fm.createSymbolicLink(atPath: fileLink.path, withDestinationPath: kept.path)
        XCTAssertEqual(verdict(fileLink.path), .protected)
        let folderLink = outside.appendingPathComponent("folder")
        try fm.createSymbolicLink(atPath: folderLink.path, withDestinationPath: store.path)
        XCTAssertEqual(verdict(folderLink.path + "/" + kept.lastPathComponent), .protected)
        XCTAssertEqual(verdict(folderLink.path + "/.staging/r9/image"), .protected)
        let relativeLink = outside.appendingPathComponent("up")
        try fm.createSymbolicLink(atPath: relativeLink.path, withDestinationPath: "../Caches/dev.example.h3c/APIUploads")
        XCTAssertEqual(verdict(relativeLink.path + "/" + old.lastPathComponent), .protected)
        // A hard link shares the file itself.
        let hard = outside.appendingPathComponent("hard.png")
        XCTAssertEqual(link(kept.path, hard.path), 0)
        XCTAssertEqual(verdict(hard.path), .protected)
        let hardStaged = outside.appendingPathComponent("hard-staged")
        XCTAssertEqual(link(staged.path, hardStaged.path), 0)
        XCTAssertEqual(verdict(hardStaged.path), .protected)
    }

    func testOtherSpellingsDoNotGetAround() {
        XCTAssertEqual(verdict(outside.path + "/../Caches/dev.example.h3c/APIUploads-v2/" + kept.lastPathComponent), .protected)
        XCTAssertEqual(verdict(outside.path + "/missing/../../Caches/dev.example.h3c/APIUploads-v2/x"), .protected)
        XCTAssertEqual(verdict(store.path + "//./" + kept.lastPathComponent), .protected)
        XCTAssertEqual(verdict("file://" + kept.path), .protected)
        XCTAssertEqual(verdict(URL(fileURLWithPath: staged.path).absoluteString), .protected)
        XCTAssertEqual(verdict(store.path + "\0/whatever"), .protected) // what C would open
        // Relative to the folder the app runs in.
        let cwd = FileManager.default.currentDirectoryPath
        let ups = cwd.split(separator: "/").map { _ in ".." }.joined(separator: "/")
        XCTAssertEqual(verdict(ups + kept.path), .protected)
    }

    func testWhatCannotBeCheckedIsRefused() throws {
        let locked = root.appendingPathComponent("locked", isDirectory: true)
        try FileManager.default.createDirectory(at: locked, withIntermediateDirectories: true)
        try Data("x".utf8).write(to: locked.appendingPathComponent("inside.png"))
        XCTAssertEqual(chmod(locked.path, 0), 0)
        XCTAssertEqual(verdict(locked.appendingPathComponent("inside.png").path), .uncheckable)
        let loop = outside.appendingPathComponent("loop")
        try FileManager.default.createSymbolicLink(atPath: loop.path, withDestinationPath: loop.path)
        XCTAssertEqual(verdict(loop.path + "/x"), .uncheckable)
    }

    func testARequestIsScannedThroughout() {
        func request(_ body: Any, query: [String: String] = [:]) -> HTTPRequest {
            HTTPRequest(method: "POST", path: "/api/anything", query: query, headers: [:],
                        body: try! JSONSerialization.data(withJSONObject: body))
        }
        func code(_ response: HTTPResponse?) -> String? {
            response.flatMap { (try? JSONSerialization.jsonObject(with: $0.body)) as? [String: Any] }?["code"] as? String
        }
        XCTAssertNil(ProtectedPaths.refusal(for: request(["prompt": "a cat", "path": outside.path + "/ok.png"]), protecting: folders))
        let nested = ProtectedPaths.refusal(for: request(["a": [["path": "/System/Volumes/Data" + kept.path]]]), protecting: folders)
        XCTAssertEqual(nested?.status, 400)
        XCTAssertEqual(code(nested), "upload_path_not_allowed")
        XCTAssertTrue(String(decoding: nested?.body ?? Data(), as: UTF8.self).contains("a[0].path"))
        XCTAssertEqual(code(ProtectedPaths.refusal(for: request(["paths": ["/tmp", staged.path]]), protecting: folders)),
                       "upload_path_not_allowed")
        XCTAssertEqual(code(ProtectedPaths.refusal(for: request([:], query: ["path": old.path]), protecting: folders)),
                       "upload_path_not_allowed")
        // No paths, no listing of the folders.
        XCTAssertNil(ProtectedPaths.refusal(for: request(["prompt": "plain"]), protecting: [ProtectedFolder(path: "/nonexistent")]))
    }
}

import Foundation
import XCTest
@testable import H3cApp

/// The uploads kept for a day: room held while one is received, the total
/// and the disk, expiry that waits for whatever reads an upload, deletion,
/// and what survives a restart.
final class APIUploadStoreTests: XCTestCase {
    private var folder: URL!
    private var clock = TestClock()

    final class TestClock: @unchecked Sendable {
        var now = Date(timeIntervalSince1970: 1_800_000_000)
    }

    override func setUpWithError() throws {
        folder = try UploadTestSupport.temporaryDirectory("upload-store")
        clock = TestClock()
    }

    override func tearDown() {
        try? FileManager.default.removeItem(at: folder)
    }

    private func makeStore(_ limits: APIUploadLimits = APIUploadLimits(), free: Int64 = 1 << 40) -> APIUploadStore {
        let clock = self.clock
        return APIUploadStore(directory: folder.appendingPathComponent("uploads"), limits: limits,
                              now: { clock.now }, freeSpace: { _ in free })
    }

    func testRoomIsHeldAndReturned() throws {
        var limits = APIUploadLimits()
        limits.maxConcurrent = 2
        limits.quotaBytes = 1000
        let store = makeStore(limits)
        let a = try store.reserve(bodyBytes: 600)
        XCTAssertThrowsError(try store.reserve(bodyBytes: 600)) { XCTAssertEqual($0 as? UploadStoreError, .quota) }
        let b = try store.reserve(bodyBytes: 300)
        XCTAssertThrowsError(try store.reserve(bodyBytes: 10)) { XCTAssertEqual($0 as? UploadStoreError, .busy) }
        store.finish(a)
        store.finish(a) // again: nothing more
        XCTAssertEqual(store.receivingCount, 1)
        store.finish(b)
        XCTAssertEqual(store.receivingCount, 0)
        XCTAssertThrowsError(try makeStore(free: 100 << 20).reserve(bodyBytes: 1000)) {
            XCTAssertEqual($0 as? UploadStoreError, .diskFull)
        }
    }

    /// A published upload counts at its own size, and the total is checked
    /// against what is kept plus what is being received.
    func testPublishedUploadsCountTowardsTheTotal() throws {
        var limits = APIUploadLimits()
        let png = UploadTestSupport.png()
        limits.quotaBytes = png.count * 2 + 250
        let store = makeStore(limits)
        _ = try UploadTestSupport.storeUpload(png, in: store)
        _ = try UploadTestSupport.storeUpload(png, in: store)
        XCTAssertEqual(store.count, 2)
        XCTAssertNoThrow(store.finish(try store.reserve(bodyBytes: 250)))
        XCTAssertThrowsError(try store.reserve(bodyBytes: 251)) { XCTAssertEqual($0 as? UploadStoreError, .quota) }
    }

    func testAnUploadExpiresUnlessSomethingReadsIt() throws {
        let store = makeStore()
        let png = UploadTestSupport.png()
        let kept = try UploadTestSupport.storeUpload(png, in: store)
        let held = try UploadTestSupport.storeUpload(png, in: store)
        XCTAssertEqual(held.expiresAt.timeIntervalSince(held.createdAt), 86_400)
        XCTAssertNotEqual(kept.id, held.id)
        let lease = try store.acquire([held.id, held.id])
        XCTAssertEqual(lease.paths, [held.id: store.path(of: held)])
        clock.now += 86_400
        store.sweep()
        XCTAssertNil(store.record(kept.id))
        XCTAssertFalse(FileManager.default.fileExists(atPath: store.path(of: kept)))
        // Held: still there for the one reading it, but nothing new may use it...
        XCTAssertTrue(FileManager.default.fileExists(atPath: store.path(of: held)))
        XCTAssertThrowsError(try store.acquire([held.id])) { XCTAssertEqual($0 as? UploadStoreError, .notFound(held.id)) }
        // ...except a job taking over from the request that holds it.
        let job = try store.acquire([held.id], allowExpired: true)
        store.release(lease)
        XCTAssertTrue(FileManager.default.fileExists(atPath: store.path(of: held)))
        store.release(job)
        store.release(job)
        XCTAssertFalse(FileManager.default.fileExists(atPath: store.path(of: held)))
        XCTAssertEqual(store.count, 0)
    }

    func testDeletingWaitsForWhatReadsIt() throws {
        let store = makeStore()
        let record = try UploadTestSupport.storeUpload(UploadTestSupport.png(), in: store)
        let lease = try store.acquire([record.id])
        XCTAssertThrowsError(try store.delete(record.id)) { XCTAssertEqual($0 as? UploadStoreError, .inUse(record.id)) }
        store.release(lease)
        XCTAssertNoThrow(try store.delete(record.id))
        XCTAssertThrowsError(try store.delete(record.id)) { XCTAssertEqual($0 as? UploadStoreError, .notFound(record.id)) }
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: store.directory.path).filter { !$0.hasPrefix(".") }, [])
        // All or nothing: one unknown upload holds none.
        let other = try UploadTestSupport.storeUpload(UploadTestSupport.png(), in: store)
        XCTAssertThrowsError(try store.acquire([other.id, UUID()]))
        XCTAssertNoThrow(try store.delete(other.id))
    }

    /// An image gone from the caches folder is not an upload any more.
    func testAnUploadWhoseFileWentIsGone() throws {
        let store = makeStore()
        let record = try UploadTestSupport.storeUpload(UploadTestSupport.png(), in: store)
        try FileManager.default.removeItem(atPath: store.path(of: record))
        XCTAssertNil(store.record(record.id))
        XCTAssertThrowsError(try store.acquire([record.id]))
        XCTAssertEqual(store.count, 0)
    }

    func testARestartKeepsWholeUploadsOnly() throws {
        let png = UploadTestSupport.png()
        let first = makeStore()
        let kept = try UploadTestSupport.storeUpload(png, in: first)
        let expiring = try UploadTestSupport.storeUpload(png, in: first)
        let uploads = first.directory
        // Half-received leftovers and an image whose record never came.
        let orphan = uploads.appendingPathComponent("upload-\(UUID().uuidString.lowercased()).png")
        try png.write(to: orphan)
        try FileManager.default.createDirectory(at: uploads.appendingPathComponent(".staging/x"), withIntermediateDirectories: true)
        let foreign = uploads.appendingPathComponent("notes.txt")
        try Data("mine".utf8).write(to: foreign)
        // The other's record says it ends sooner.
        let recordURL = uploads.appendingPathComponent("upload-\(expiring.id.uuidString.lowercased()).json")
        var object = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: recordURL)) as? [String: Any])
        object["expiresAt"] = ISO8601DateFormatter().string(from: clock.now.addingTimeInterval(10))
        try FileManager.default.removeItem(at: recordURL)
        try JSONSerialization.data(withJSONObject: object).write(to: recordURL)
        clock.now += 60

        let second = makeStore()
        XCTAssertEqual(second.record(kept.id), kept)
        XCTAssertNil(second.record(expiring.id))
        XCTAssertEqual(second.count, 1)
        XCTAssertFalse(FileManager.default.fileExists(atPath: orphan.path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: second.path(of: expiring)))
        XCTAssertTrue(FileManager.default.fileExists(atPath: foreign.path))
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: uploads.appendingPathComponent(".staging").path), [])
        var info = stat()
        XCTAssertEqual(lstat(uploads.path, &info), 0)
        XCTAssertEqual(info.st_mode & 0o777, 0o700)
        XCTAssertEqual(lstat(second.path(of: kept), &info), 0)
        XCTAssertEqual(info.st_mode & 0o077, 0)
    }

    func testPathsAreToldApart() throws {
        let store = makeStore()
        let record = try UploadTestSupport.storeUpload(UploadTestSupport.png(), in: store)
        let path = store.path(of: record)
        XCTAssertEqual(store.id(forPath: path), record.id)
        XCTAssertEqual(store.ids(forPaths: ["/tmp/a.png", path, path]), [record.id])
        XCTAssertEqual(store.pathVerdict(path), .protected)
        XCTAssertEqual(store.pathVerdict(store.directory.path + "/../uploads/x.png"), .protected)
        XCTAssertEqual(store.pathVerdict(folder.appendingPathComponent("elsewhere.png").path), .allowed)
        XCTAssertEqual(record.ref, "upload:" + record.id.uuidString.lowercased())
        XCTAssertTrue(record.fileName.hasPrefix("upload-"))
    }
}

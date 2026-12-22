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
        limits.maxStoredBytes = 500
        let store = makeStore(limits)
        // Each holds the largest image as kept, whatever its body.
        let a = try store.reserve(bodyBytes: 600)
        XCTAssertEqual(a.limit, 500)
        let b = try store.reserve(bodyBytes: 10) // 1000 of 1000
        XCTAssertThrowsError(try store.reserve(bodyBytes: 10)) { XCTAssertEqual($0 as? UploadStoreError, .busy) }
        store.finish(a)
        store.finish(a) // again: nothing more
        XCTAssertEqual(store.receivingCount, 1)
        store.finish(b)
        XCTAssertEqual(store.receivingCount, 0)

        limits.maxConcurrent = 3
        let three = makeStore(limits)
        let c = try three.reserve(bodyBytes: 10)
        let d = try three.reserve(bodyBytes: 10)
        XCTAssertThrowsError(try three.reserve(bodyBytes: 10)) { XCTAssertEqual($0 as? UploadStoreError, .quota) }
        three.finish(c)
        three.finish(d)
    }

    /// The defaults v1.1 rev. 3 gives: 160 MiB held for each image as kept,
    /// 1 GiB in all, 32 MiB as sent.
    func testTheLimitsAreThoseOfTheDesign() {
        let limits = APIUploadLimits()
        XCTAssertEqual(limits.maxStoredBytes, 167_772_160)
        XCTAssertEqual(limits.quotaBytes, 1 << 30)
        XCTAssertEqual(limits.maxBytes, 32 << 20)
        XCTAssertEqual(limits.maxConcurrent, 2)
    }

    /// The disk: the image as sent beside the body, then beside the image as
    /// kept, for this upload and the others being received, and the margin.
    func testTheDiskIsCheckedForWhatAnUploadMayWrite() throws {
        let limits = APIUploadLimits()
        let need = Int64(1000) + Int64(limits.maxStoredBytes) + limits.diskMarginBytes
        XCTAssertNoThrow(try makeStore(free: need).reserve(bodyBytes: 1000))
        XCTAssertThrowsError(try makeStore(free: need - 1).reserve(bodyBytes: 1000)) {
            XCTAssertEqual($0 as? UploadStoreError, .diskFull)
        }
        let big = Int64(limits.maxBodyBytes)
        let bigNeed = Int64(limits.maxBytes) + Int64(limits.maxStoredBytes) + limits.diskMarginBytes
        XCTAssertNoThrow(try makeStore(free: bigNeed).reserve(bodyBytes: Int(big)))
        // A second at once needs room for both.
        let store = makeStore(free: bigNeed * 2 - limits.diskMarginBytes - 1)
        let first = try store.reserve(bodyBytes: Int(big))
        XCTAssertThrowsError(try store.reserve(bodyBytes: Int(big))) { XCTAssertEqual($0 as? UploadStoreError, .diskFull) }
        store.finish(first)
    }

    /// M06: what is held while an image is received gives way to its real
    /// size once it is kept; with exactly the room held left a new upload
    /// is taken, with a byte less it is 507.
    func testPublishedUploadsCountTowardsTheTotal() throws {
        let png = UploadTestSupport.png()
        let kept = try UploadTestSupport.normalizedSize(png)
        var limits = APIUploadLimits()
        limits.maxStoredBytes = kept + 100
        limits.quotaBytes = kept + limits.maxStoredBytes
        let store = makeStore(limits)
        let record = try UploadTestSupport.storeUpload(png, in: store)
        XCTAssertEqual(record.stored.bytes, kept)
        XCTAssertEqual(record.source.bytes, png.count)
        XCTAssertEqual(store.count, 1)
        // Kept: its real size. Room for exactly one more held.
        let next = try store.reserve(bodyBytes: 10)
        XCTAssertThrowsError(try store.reserve(bodyBytes: 10)) { XCTAssertEqual($0 as? UploadStoreError, .quota) }
        store.finish(next)
        limits.quotaBytes -= 1
        let short = APIUploadStore(directory: folder.appendingPathComponent("short"), limits: limits,
                                   freeSpace: { _ in 1 << 40 })
        let shortRecord = try UploadTestSupport.storeUpload(png, in: short)
        XCTAssertThrowsError(try short.reserve(bodyBytes: 10)) { XCTAssertEqual($0 as? UploadStoreError, .quota) }
        // Deleting gives back its real size.
        try short.delete(shortRecord.id)
        XCTAssertNoThrow(short.finish(try short.reserve(bodyBytes: 10)))
    }

    /// S03: an image whose PNG would be over what is held is not kept -
    /// exactly the limit is, a byte less is 413 - and nothing is left.
    func testWhatIsKeptMustFitWhatWasHeld() throws {
        let png = UploadTestSupport.png()
        let kept = try UploadTestSupport.normalizedSize(png)
        var limits = APIUploadLimits()
        limits.maxStoredBytes = kept
        XCTAssertEqual(try UploadTestSupport.storeUpload(png, in: makeStore(limits)).stored.bytes, kept)
        limits.maxStoredBytes = kept - 1
        let store = APIUploadStore(directory: folder.appendingPathComponent("tight"), limits: limits,
                                   freeSpace: { _ in 1 << 40 })
        XCTAssertThrowsError(try UploadTestSupport.storeUpload(png, in: store)) {
            XCTAssertEqual($0 as? UploadNormalizeError, .tooLarge)
            XCTAssertEqual(($0 as? UploadNormalizeError)?.response.status, 413)
        }
        XCTAssertEqual(store.count, 0)
        XCTAssertEqual(store.receivingCount, 0)
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: store.directory.appendingPathComponent(".staging").path), [])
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
        object["expires_at"] = ISO8601DateFormatter().string(from: clock.now.addingTimeInterval(10))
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
        // Gone, the image's name still says which upload it was.
        try store.delete(record.id)
        XCTAssertEqual(store.id(forPath: path), record.id)
        // Only the image's own name in the folder itself.
        let id = record.id.uuidString
        for other in ["upload-\(id).png", "upload-\(id.lowercased()).jpg", "upload-\(id.lowercased()).json",
                      "upload-\(id.lowercased()).png.png", "x-upload-\(id.lowercased()).png"] {
            XCTAssertNil(store.id(forPath: store.directory.appendingPathComponent(other).path), other)
        }
        XCTAssertNil(store.id(forPath: store.directory.appendingPathComponent(".staging/" + record.fileName).path))
        XCTAssertNil(store.id(forPath: folder.appendingPathComponent(record.fileName).path))
    }

    /// M03: after a restart only records of schema 2, of the current
    /// profile and of a PNG kept whole are uploads again; an image is never
    /// opened to decide.
    func testARestartTakesBackNormalizedRecordsOnly() throws {
        let png = UploadTestSupport.png()
        let first = makeStore()
        let kept = try UploadTestSupport.storeUpload(png, in: first)
        let unnormalized = try UploadTestSupport.storeUpload(UploadTestSupport.jpeg(), in: first)
        XCTAssertEqual(unnormalized.normalizationProfile, APIUploadRecord.profile)
        XCTAssertEqual(unnormalized.source.mime, "image/jpeg")
        XCTAssertEqual(unnormalized.stored.mime, "image/png")
        let oldProfile = try UploadTestSupport.storeUpload(png, in: first)
        let schemaOne = try UploadTestSupport.storeUpload(png, in: first)
        let uploads = first.directory
        func rewrite(_ record: APIUploadRecord, _ change: (inout [String: Any]) -> Void) throws {
            let url = uploads.appendingPathComponent("upload-\(record.id.uuidString.lowercased()).json")
            var object = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any])
            change(&object)
            try FileManager.default.removeItem(at: url)
            try JSONSerialization.data(withJSONObject: object).write(to: url)
        }
        try rewrite(oldProfile) { $0["normalization_profile"] = "srgb8-v1" }
        // A record that says its image was kept as it was sent.
        try rewrite(unnormalized) { object in
            var stored = object["stored"] as! [String: Any]
            stored["mime"] = "image/jpeg"
            object["stored"] = stored
            object["normalization_profile"] = "unnormalized"
        }
        try rewrite(schemaOne) { object in
            // The first design's form: no schema, no stored facts.
            object = ["id": object["id"]!, "contentType": "image/png", "fileExtension": "png", "width": 48,
                      "height": 32, "bytes": png.count, "sha256": "00", "createdAt": object["created_at"]!,
                      "expiresAt": object["expires_at"]!]
        }
        let second = makeStore()
        XCTAssertEqual(second.record(kept.id), kept)
        for gone in [unnormalized, oldProfile, schemaOne] {
            XCTAssertNil(second.record(gone.id))
            XCTAssertFalse(FileManager.default.fileExists(atPath: second.path(of: gone)))
        }
        XCTAssertEqual(second.count, 1)
        let json = kept.json(now: clock.now)
        XCTAssertEqual(json["sha256"] as? String, UploadTestSupport.sha256(png))
        XCTAssertNil(json["schema_version"])
    }
}

import Darwin
import Foundation
import os

// Images a client sent with POST /api/uploads (GitHub issue #18): kept for
// a day in the app's caches folder, under a name the app makes, and used by
// generation requests as "upload:<id>". Used from the API's connection
// threads (receiving) and from the main actor (resolving, deleting), so
// every change goes through one lock; nothing waits for I/O of any length
// while holding it (a publish renames two small files).

/// The limits of uploads, as GET /api/capabilities reports them.
struct APIUploadLimits: Sendable {
    /// The image itself, as sent.
    var maxBytes = 32 << 20
    /// The image as kept (the normalized PNG): what an upload being received
    /// holds of the total until its real size is known.
    var maxStoredBytes = 160 << 20
    /// The whole request body: the image and the multipart framing around it.
    var maxBodyBytes = (32 << 20) + (64 << 10)
    /// Width x height, after the orientation.
    var maxPixels = 32 << 20
    /// Uploads received or checked at once.
    var maxConcurrent = 2
    /// All kept uploads together, and those being received.
    var quotaBytes = 1 << 30
    /// How long an upload is kept from when it was stored; using it does
    /// not extend it.
    var ttlSeconds: TimeInterval = 86_400
    /// How long the body may stall, and take in all.
    var idleTimeoutSeconds = 20
    var bodyTimeoutSeconds = 120
    /// The largest head an upload request may have.
    var maxHeadBytes = 16 << 10
    /// Room left on the disk beyond what an upload needs.
    var diskMarginBytes: Int64 = 256 << 20
    /// Still WebP (lossy, lossless, with alpha): built in.
    var allowsWebP = true
    /// Conversions at once, how long one waits for its turn (then 429) and
    /// how long the decoder may take (then 503).
    var maxConcurrentDecodes = 1
    var decodeWaitSeconds: Double = 30
    var decodeTimeoutSeconds: Double = 60

    /// Whether WebP is taken now: built in, and not turned off on this Mac
    /// (UploadFeature.webPDisabledKey), read for each request.
    var takesWebP: Bool { allowsWebP && !UserDefaults.standard.bool(forKey: UploadFeature.webPDisabledKey) }

    var allowedContentTypes: [String] { ["image/png", "image/jpeg"] + (takesWebP ? ["image/webp"] : []) }
}

/// A file's type, size and SHA-256 (lowercase hex).
struct FileFacts: Codable, Equatable, Sendable {
    let mime: String
    let bytes: Int
    let sha256: String
}

/// One kept upload, as its record in the folder says (schema 2).
struct APIUploadRecord: Codable, Equatable, Sendable {
    /// The record's form; another is not taken back after a restart.
    static let schemaVersion = 2
    /// How images are normalized now (v1.1 rev. 3): colour, orientation,
    /// alpha and 8-bit quantization as the app's own reader does them, kept
    /// as an RGBA8 PNG. Kept images of another profile are not taken back.
    static let profile = "png-rgba8-v1"

    let schemaVersion: Int
    let id: UUID
    /// The image as the client sent it (what the answer's content_type,
    /// bytes and sha256 describe).
    let source: FileFacts
    /// The image as kept: what is counted, checked and read.
    let stored: FileFacts
    let normalizationProfile: String
    /// After the orientation.
    let width: Int
    let height: Int
    let createdAt: Date
    let expiresAt: Date

    enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version", id, source, stored
        case normalizationProfile = "normalization_profile", width, height
        case createdAt = "created_at", expiresAt = "expires_at"
    }

    var ref: String { UploadReferences.prefix + id.uuidString.lowercased() }
    /// Made from the id alone - every kept image is a PNG - never from what
    /// was sent.
    var fileName: String { "upload-\(id.uuidString.lowercased()).png" }

    /// The answer to the upload (and what is said of it elsewhere): the
    /// image as sent as before, and the image as kept.
    func json(now: Date) -> [String: Any] {
        let format = ISO8601DateFormatter()
        return ["upload_id": id.uuidString.lowercased(), "ref": ref, "content_type": source.mime,
                "width": width, "height": height, "bytes": source.bytes, "sha256": source.sha256,
                "stored_content_type": stored.mime, "stored_bytes": stored.bytes, "stored_sha256": stored.sha256,
                "normalization_profile": normalizationProfile,
                "expires_at": format.string(from: expiresAt),
                "expires_in": max(0, Int(expiresAt.timeIntervalSince(now).rounded(.down)))]
    }
}

/// Room held for one upload while it is received and checked.
struct UploadReservation: Hashable, Sendable {
    let id: UUID
    /// The body's length.
    let bodyBytes: Int
    /// What the image as kept may add to the kept uploads (160 MiB): the
    /// real size takes its place once it is published.
    let limit: Int
    /// The disk it may need at once: the image as sent beside the body,
    /// then beside the image as kept.
    let diskBytes: Int64
}

/// Uploads kept from being deleted or expiring while something reads them
/// (a copy into a project, a job). Released once.
struct UploadLease: Hashable, Sendable {
    let id: UUID
    /// Where each held upload's image is.
    let paths: [UUID: String]
}

enum UploadStoreError: Error, Equatable {
    /// As many uploads are being received as are taken at once (429).
    case busy
    /// The kept uploads would go over their total (507).
    case quota
    /// Not enough free disk (507).
    case diskFull
    /// Unknown, expired, deleted or gone from the disk (404).
    case notFound(UUID)
    /// Being read by a copy or a job (409).
    case inUse(UUID)
    /// Reading or writing the folder failed (500). What failed goes to the
    /// log, never into the answer (it may name the folder).
    case io(String)

    var response: HTTPResponse {
        switch self {
        case .busy:
            return .error(429, "as many uploads are being received as are taken at once; try again shortly", code: "upload_busy")
        case .quota:
            return .error(507, "the kept uploads are at their limit (GET /api/capabilities, uploads.quota_bytes); delete ones no longer needed",
                          code: "upload_quota")
        case .diskFull:
            return .error(507, "there is not enough free disk space for the upload", code: "disk_full")
        case .notFound(let id):
            return .error(404, "upload \(id.uuidString.lowercased()) is unknown, expired or deleted; upload the image again",
                          code: "upload_not_found")
        case .inUse(let id):
            return .error(409, "upload \(id.uuidString.lowercased()) is in use by a job; delete it once the job has finished",
                          code: "upload_in_use")
        case .io(let detail):
            APIUploadStore.log.error("uploads folder: \(detail, privacy: .public)")
            return .error(500, "the uploads folder could not be used", code: "upload_storage_failed")
        }
    }
}

final class APIUploadStore: @unchecked Sendable {
    /// The app's store, in its caches folder.
    static let shared = APIUploadStore(directory: defaultDirectory)

    static let log = Logger(subsystem: Bundle.main.bundleIdentifier ?? "H3cApp", category: "uploads")

    /// ~/Library/Caches/<bundle id>/APIUploads-v2 - per bundle id, so a test
    /// copy of the app never tidies the installed one's. Only normalized
    /// images are kept there (v1.1); the first design's APIUploads beside
    /// it was never released and is never read (legacyDirectoryName).
    static var defaultDirectory: URL {
        let caches = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first
            ?? URL(fileURLWithPath: NSHomeDirectory() + "/Library/Caches")
        return caches.appendingPathComponent(Bundle.main.bundleIdentifier ?? "H3cApp", isDirectory: true)
            .appendingPathComponent("APIUploads-v2", isDirectory: true)
    }

    /// The first design's folder (originals, unchecked by today's rules):
    /// not read, not tidied, only kept out of requests.
    static let legacyDirectoryName = "APIUploads"

    let directory: URL
    let limits: APIUploadLimits
    private let now: @Sendable () -> Date
    private let freeSpace: @Sendable (URL) -> Int64?
    private let lock = NSLock()
    private var prepared = false
    private var records: [UUID: APIUploadRecord] = [:]
    /// Reservations being received, with whether each has been published
    /// (its bytes are then counted in `records`).
    private var pending: [UUID: (reservation: UploadReservation, published: Bool)] = [:]
    private var leases: [UUID: [UUID]] = [:]
    private var useCounts: [UUID: Int] = [:]

    private var stagingDirectory: URL { directory.appendingPathComponent(".staging", isDirectory: true) }

    /// The folders no request may name by path: this store (its staging
    /// folder inside it) and the first design's folder beside it.
    var protectedFolders: [ProtectedFolder] {
        [ProtectedFolder(path: directory.path),
         ProtectedFolder(path: directory.deletingLastPathComponent()
            .appendingPathComponent(Self.legacyDirectoryName, isDirectory: true).path)]
    }

    init(directory: URL, limits: APIUploadLimits = APIUploadLimits(),
         now: @escaping @Sendable () -> Date = { Date() },
         freeSpace: @escaping @Sendable (URL) -> Int64? = APIUploadStore.volumeFreeSpace) {
        self.directory = directory.standardizedFileURL
        self.limits = limits
        self.now = now
        self.freeSpace = freeSpace
    }

    // MARK: Receiving

    /// Holds room for an upload of `bodyBytes`: one of the uploads taken at
    /// once, the largest image as kept (160 MiB) of the total - kept +
    /// held + 160 MiB <= 1 GiB - and disk for the files it may have at once.
    /// Nothing is held when it throws.
    func reserve(bodyBytes: Int) throws -> UploadReservation {
        lock.lock()
        defer { lock.unlock() }
        try prepareLocked()
        sweepLocked()
        guard pending.count < limits.maxConcurrent else { throw UploadStoreError.busy }
        let limit = limits.maxStoredBytes
        let kept = keptBytesLocked
        let held = pending.values.filter { !$0.published }.reduce(0) { $0 + $1.reservation.limit }
        guard kept + held + limit <= limits.quotaBytes else { throw UploadStoreError.quota }
        // The image as sent stays on disk with the body, then with the
        // image as kept; the other uploads being received may still write
        // theirs. The real free space counts whatever else is on the disk.
        let source = Int64(min(bodyBytes, limits.maxBytes))
        let disk = source + Int64(max(bodyBytes, limit))
        let others = pending.values.filter { !$0.published }.reduce(Int64(0)) { $0 + $1.reservation.diskBytes }
        if let free = freeSpace(directory), free < disk + others + limits.diskMarginBytes {
            throw UploadStoreError.diskFull
        }
        let reservation = UploadReservation(id: UUID(), bodyBytes: bodyBytes, limit: limit, diskBytes: disk)
        pending[reservation.id] = (reservation, false)
        return reservation
    }

    /// The kept images' real sizes together.
    private var keptBytesLocked: Int { records.values.reduce(0) { $0 + $1.stored.bytes } }

    /// A private folder for the reservation's files (the body as received,
    /// the image copied out of it).
    func makeStaging(for reservation: UploadReservation) throws -> URL {
        let folder = stagingDirectory.appendingPathComponent(reservation.id.uuidString, isDirectory: true)
        guard mkdir(folder.path, 0o700) == 0 else {
            throw UploadStoreError.io("cannot make a staging folder: \(String(cString: strerror(errno)))")
        }
        return folder
    }

    /// Keeps a normalized image (in the reservation's staging folder) as a
    /// new upload - only a NormalizedUpload, which only the normalizer makes:
    /// its record is written beside it, then both are moved into the folder
    /// - the record last, which is what makes it an upload, here and after a
    /// restart. The PNG's size and chunk layout are checked again first.
    func publish(_ reservation: UploadReservation, _ upload: NormalizedUpload) throws -> APIUploadRecord {
        lock.lock()
        defer { lock.unlock() }
        let stored = upload.stored
        let imageURL = upload.stagedOutput
        guard let entry = pending[reservation.id], !entry.published, stored.bytes > 0,
              stored.bytes <= reservation.limit, stored.mime == "image/png",
              imageURL.deletingLastPathComponent().deletingLastPathComponent().standardizedFileURL.path
                == stagingDirectory.standardizedFileURL.path else {
            throw UploadStoreError.io("the reservation is not open")
        }
        var info = stat()
        guard lstat(imageURL.path, &info) == 0, info.st_mode & S_IFMT == S_IFREG, info.st_size == stored.bytes,
              PNGLayout.isNormalized(fileAt: imageURL.path, width: upload.width, height: upload.height,
                                     bytes: stored.bytes) else {
            throw UploadStoreError.io("the image to keep is not the PNG it was said to be")
        }
        let created = now()
        let record = APIUploadRecord(schemaVersion: APIUploadRecord.schemaVersion, id: UUID(), source: upload.source,
                                     stored: stored, normalizationProfile: APIUploadRecord.profile,
                                     width: upload.width, height: upload.height,
                                     createdAt: created, expiresAt: created.addingTimeInterval(limits.ttlSeconds))
        let recordStaging = imageURL.deletingLastPathComponent().appendingPathComponent("record.json")
        let imageTarget = directory.appendingPathComponent(record.fileName)
        let recordTarget = recordURL(record.id)
        do {
            try Self.writePrivate(Self.encoder.encode(record), to: recordStaging)
        } catch {
            throw UploadStoreError.io("cannot write the record: \(posixCode(of: error))")
        }
        // Only the app reads it, whoever wrote it.
        guard chmod(imageURL.path, 0o600) == 0,
              renamex_np(imageURL.path, imageTarget.path, UInt32(RENAME_EXCL)) == 0 else {
            throw UploadStoreError.io("cannot store the image: \(String(cString: strerror(errno)))")
        }
        guard renamex_np(recordStaging.path, recordTarget.path, UInt32(RENAME_EXCL)) == 0 else {
            let failure = String(cString: strerror(errno))
            unlink(imageTarget.path)
            throw UploadStoreError.io("cannot store the record: \(failure)")
        }
        records[record.id] = record
        pending[reservation.id] = (reservation, true)
        return record
    }

    /// Ends a reservation, published or not: its share of the uploads taken
    /// at once is free again. A published upload stays. Again is harmless.
    func finish(_ reservation: UploadReservation) {
        lock.lock()
        pending.removeValue(forKey: reservation.id)
        lock.unlock()
        try? FileManager.default.removeItem(at: stagingDirectory.appendingPathComponent(reservation.id.uuidString))
    }

    // MARK: Using

    /// The upload, if it is still there (not expired, its file on disk).
    func record(_ id: UUID) -> APIUploadRecord? {
        lock.lock()
        defer { lock.unlock() }
        guard (try? prepareLocked()) != nil else { return nil }
        return usableLocked(id, allowExpired: false)
    }

    /// Where the upload's image is.
    func path(of record: APIUploadRecord) -> String {
        directory.appendingPathComponent(record.fileName).path
    }

    /// Keeps all of `ids` from being deleted or expiring until the lease is
    /// released - all of them or, when one is not there, none. With
    /// `allowExpired`, one already held by another lease may be past its
    /// time (a job taking over from the request that started it).
    func acquire(_ ids: [UUID], allowExpired: Bool = false) throws -> UploadLease {
        lock.lock()
        defer { lock.unlock() }
        try prepareLocked()
        var unique: [UUID] = []
        var paths: [UUID: String] = [:]
        for id in ids where !unique.contains(id) {
            guard let record = usableLocked(id, allowExpired: allowExpired && useCounts[id] != nil) else {
                throw UploadStoreError.notFound(id)
            }
            unique.append(id)
            paths[id] = path(of: record)
        }
        let lease = UploadLease(id: UUID(), paths: paths)
        leases[lease.id] = unique
        for id in unique { useCounts[id, default: 0] += 1 }
        return lease
    }

    /// Ends a lease; once nothing holds an upload it may be deleted again,
    /// and expires if its time is up. Again is harmless.
    func release(_ lease: UploadLease) {
        lock.lock()
        defer { lock.unlock() }
        guard let ids = leases.removeValue(forKey: lease.id) else { return }
        for id in ids {
            let count = (useCounts[id] ?? 1) - 1
            useCounts[id] = count > 0 ? count : nil
        }
        sweepLocked()
    }

    /// DELETE /api/uploads/{id}: the image and its record go. Refused while
    /// a copy or a job reads it.
    func delete(_ id: UUID) throws {
        lock.lock()
        defer { lock.unlock() }
        try prepareLocked()
        sweepLocked()
        guard let record = records[id] else { throw UploadStoreError.notFound(id) }
        guard useCounts[id] == nil else { throw UploadStoreError.inUse(id) }
        try removeLocked(record)
    }

    /// Removes the uploads whose time is up and that nothing holds.
    func sweep() {
        lock.lock()
        defer { lock.unlock() }
        guard (try? prepareLocked()) != nil else { return }
        sweepLocked()
    }

    /// The uploads these paths are the images of (paths elsewhere ignored).
    func ids(forPaths paths: [String]) -> [UUID] {
        lock.lock()
        defer { lock.unlock() }
        var ids: [UUID] = []
        for path in paths {
            guard let id = idLocked(forPath: path), !ids.contains(id) else { continue }
            ids.append(id)
        }
        return ids
    }

    /// The upload whose image `path` is, if any (whether or not it is
    /// still there).
    func id(forPath path: String) -> UUID? {
        lock.lock()
        defer { lock.unlock() }
        return idLocked(forPath: path)
    }

    /// Whether a request may name `path`: never a file in the uploads
    /// folders (this one, its staging folder, the first design's), however
    /// it is spelled (ProtectedPaths.swift). Requests name uploads as
    /// "upload:<id>", so each use is held and only normalized images are read.
    func pathVerdict(_ path: String) -> ProtectedPathSnapshot.Verdict {
        ProtectedPathSnapshot(protectedFolders).verdict(for: path)
    }

    /// The kept uploads.
    var count: Int {
        lock.lock()
        defer { lock.unlock() }
        return records.count
    }

    /// Uploads being received or checked now.
    var receivingCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return pending.count
    }

    // MARK: Inside the lock

    private func usableLocked(_ id: UUID, allowExpired: Bool) -> APIUploadRecord? {
        guard let record = records[id] else { return nil }
        if !allowExpired, record.expiresAt <= now() {
            if useCounts[id] == nil { try? removeLocked(record) }
            return nil
        }
        var info = stat()
        guard lstat(path(of: record), &info) == 0, info.st_mode & S_IFMT == S_IFREG, info.st_size == record.stored.bytes else {
            // Gone from the caches folder (or changed): not an upload any more.
            if useCounts[id] == nil { try? removeLocked(record) }
            return nil
        }
        return record
    }

    /// From the image's own name in this folder (`upload-<id>.png`, the id in
    /// lower case), not from the record: an upload deleted or expired while
    /// a form still names its image is still named upload:<id>, and using it
    /// gets 404 from acquire.
    private func idLocked(forPath path: String) -> UUID? {
        let url = URL(fileURLWithPath: path).standardizedFileURL
        guard url.deletingLastPathComponent().path == directory.path else { return nil }
        let name = url.lastPathComponent
        guard name.hasPrefix("upload-"), name.hasSuffix(".png"),
              let id = UUID(uuidString: String(name.dropFirst("upload-".count).dropLast(".png".count))),
              name == "upload-\(id.uuidString.lowercased()).png" else { return nil }
        return id
    }

    private func recordURL(_ id: UUID) -> URL {
        directory.appendingPathComponent("upload-\(id.uuidString.lowercased()).json")
    }

    /// The image first: when it cannot be removed the upload stays counted.
    private func removeLocked(_ record: APIUploadRecord) throws {
        if unlink(path(of: record)) != 0, errno != ENOENT {
            throw UploadStoreError.io("cannot delete the image: \(String(cString: strerror(errno)))")
        }
        unlink(recordURL(record.id).path)
        records.removeValue(forKey: record.id)
    }

    private func sweepLocked() {
        let time = now()
        for record in records.values where record.expiresAt <= time && useCounts[record.id] == nil {
            try? removeLocked(record)
        }
    }

    /// Once: makes the folder (owner only, not a link), empties the staging
    /// folder - what a previous run left half received - and takes back the
    /// uploads still in time whose record and image are both whole. Files
    /// it did not write are left alone.
    private func prepareLocked() throws {
        guard !prepared else { return }
        let fm = FileManager.default
        do {
            try fm.createDirectory(at: directory, withIntermediateDirectories: true,
                                   attributes: [.posixPermissions: 0o700])
        } catch {
            throw UploadStoreError.io("cannot make the folder: \(posixCode(of: error))")
        }
        var info = stat()
        guard lstat(directory.path, &info) == 0, info.st_mode & S_IFMT == S_IFDIR, info.st_uid == getuid() else {
            throw UploadStoreError.io("the folder is not a folder of this user's")
        }
        chmod(directory.path, 0o700)
        try? fm.removeItem(at: stagingDirectory)
        guard mkdir(stagingDirectory.path, 0o700) == 0 || errno == EEXIST else {
            throw UploadStoreError.io("cannot make the staging folder: \(String(cString: strerror(errno)))")
        }
        let names = (try? fm.contentsOfDirectory(atPath: directory.path)) ?? []
        var kept: Set<String> = []
        let time = now()
        for name in names where name.hasPrefix("upload-") && name.hasSuffix(".json") {
            let url = directory.appendingPathComponent(name)
            // Only a record of this form and profile, of a PNG kept in
            // full: nothing missing is filled in, nothing else counts as
            // normalized.
            guard let data = fm.contents(atPath: url.path), data.count <= 64 << 10,
                  let record = try? Self.decoder.decode(APIUploadRecord.self, from: data),
                  record.schemaVersion == APIUploadRecord.schemaVersion,
                  record.normalizationProfile == APIUploadRecord.profile,
                  record.stored.mime == "image/png",
                  recordURL(record.id).lastPathComponent == name else {
                unlink(url.path)
                continue
            }
            var image = stat()
            if record.expiresAt > time, lstat(path(of: record), &image) == 0,
               image.st_mode & S_IFMT == S_IFREG, image.st_size == record.stored.bytes {
                records[record.id] = record
                kept.insert(record.fileName)
                kept.insert(name)
            } else {
                unlink(path(of: record))
                unlink(url.path)
            }
        }
        // Images whose record never got written (a publish cut short).
        for name in names where name.hasPrefix("upload-") && !kept.contains(name) && !name.hasSuffix(".json") {
            let stem = (name as NSString).deletingPathExtension
            if UUID(uuidString: String(stem.dropFirst("upload-".count))) != nil {
                unlink(directory.appendingPathComponent(name).path)
            }
        }
        prepared = true
    }

    // MARK: Files

    private static let encoder: JSONEncoder = {
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        encoder.outputFormatting = [.sortedKeys]
        return encoder
    }()

    private static let decoder: JSONDecoder = {
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        return decoder
    }()

    /// A new file of mode 0600 holding `data`; never one that was there.
    static func writePrivate(_ data: Data, to url: URL) throws {
        let fd = open(url.path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0o600)
        guard fd >= 0 else { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
        let handle = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
        try handle.write(contentsOf: data)
        try handle.close()
    }

    /// A new, empty file of mode 0600 to write to.
    static func createPrivate(_ url: URL) throws -> FileHandle {
        let fd = open(url.path, O_RDWR | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0o600)
        guard fd >= 0 else { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
        return FileHandle(fileDescriptor: fd, closeOnDealloc: true)
    }

    /// The free space on `url`'s volume (or its nearest existing parent's).
    @Sendable static func volumeFreeSpace(_ url: URL) -> Int64? {
        var candidate = url
        while !FileManager.default.fileExists(atPath: candidate.path), candidate.path != "/" {
            candidate = candidate.deletingLastPathComponent()
        }
        var info = statfs()
        guard statfs(candidate.path, &info) == 0 else { return nil }
        return Int64(info.f_bavail) * Int64(info.f_bsize)
    }
}

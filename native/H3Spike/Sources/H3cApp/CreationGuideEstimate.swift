import Foundation

// One estimate of a download for 制作設定ガイド's screens ① ② ③ and the
// check before starting (spec 2B §4.2): from the files to fetch, where
// they go and what is on disk there. Reading it changes nothing: no
// location is set, nothing registered, no file moved.

struct GuideDownloadEstimate: Equatable {
    /// Every file in full: a new install.
    var fullBytes: Int64
    /// Bytes on disk that the download goes on from (ModelDownloader
    /// appends to the file itself); nil: the place cannot be checked.
    var reusableBytes: Int64?
    /// Why the place cannot be checked or written (not connected...).
    var problem: String?
    /// Free space on the place's own disk; nil when it cannot be read.
    var free: Int64?
    var margin: Int64 = ModelDownloader.spaceMargin

    /// What is still to download (also: what more it puts on disk).
    var remainingBytes: Int64? { reusableBytes.map { fullBytes - $0 } }
    /// Free space needed to start: the rest and the headroom.
    var requiredFree: Int64? { remainingBytes.map { $0 + margin } }
    var complete: Bool { remainingBytes == 0 }
    /// Can start here: known place, and its free space covers the rest
    /// and the headroom (exactly enough is enough, as in the downloader).
    var fits: Bool {
        guard problem == nil, let remainingBytes, let free else { return false }
        return ModelDownloader.fits(free: free, remaining: remainingBytes)
    }

    /// How to look at the place: the real disk, or files given in a test.
    struct Probe {
        /// A file's length, nil when it is not there.
        var size: (String) -> Int64?
        /// Why `location` cannot be used, nil when it can.
        var problem: (String) -> String?
        /// Free space at `location`'s own disk.
        var free: (String) -> Int64?
    }

    /// `files`: (path under `folder`, expected bytes).
    static func make(files: [(path: String, bytes: Int64)], in folder: String, location: String,
                     probe: Probe) -> GuideDownloadEstimate {
        let full = files.reduce(Int64(0)) { $0 + $1.bytes }
        if let problem = probe.problem(location) {
            return GuideDownloadEstimate(fullBytes: full, reusableBytes: nil, problem: problem, free: nil)
        }
        let reusable = files.reduce(Int64(0)) { sum, file in
            sum + ModelDownloader.reusableBytes(present: probe.size(folder + "/" + file.path), expected: file.bytes)
        }
        return GuideDownloadEstimate(fullBytes: full, reusableBytes: reusable, problem: nil, free: probe.free(location))
    }
}

extension GuideDownloadEstimate.Probe {
    /// The real disk. A location not made yet is asked through the app's
    /// own folder only (it is made when needed); any other place that is
    /// not there reports a problem rather than a parent disk's space.
    static let live = GuideDownloadEstimate.Probe(
        size: { path in (try? FileManager.default.attributesOfItem(atPath: path)[.size]) as? Int64 },
        // The app's own folders are made when needed.
        problem: { $0.hasPrefix(h3AppSupportDirectory + "/") ? nil : H3ImageModel.locationProblem($0) },
        free: { location in
            volumeFreeBytes(at: FileManager.default.fileExists(atPath: location) ? location : h3AppSupportDirectory)
        })
}

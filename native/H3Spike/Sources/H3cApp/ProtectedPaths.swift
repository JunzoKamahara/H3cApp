import Darwin
import Foundation

// Folders no request may name by path (GitHub issue #18, v1.1 4.4): the
// uploads stores - the current APIUploads-v2 and the old APIUploads, which
// this build never reads - with their staging folders, where an image that
// is still being received sits before anything has checked it. A request
// names an upload as "upload:<id>" only, so each use is held and only
// normalized images are read.
//
// A path is judged by what it reaches, not by how it is spelled: the file
// is opened and its real path (F_GETPATH, which undoes firmlinks such as
// /System/Volumes/Data, symbolic links and letter case) and its identity
// (device and inode, which a hard link shares) are compared with the
// folders' - and so are those of every folder above it. A path that does
// not exist yet is judged by the nearest folder above it that does, so a
// staging file named before it is written is refused too. What cannot be
// checked (no permission, a loop of links) is refused.

/// One folder to keep requests out of, by the path the app uses for it.
struct ProtectedFolder: Sendable, Equatable {
    let path: String
}

/// The folders and the files in them, as they are now: built once for a
/// request, then asked about each path in it.
struct ProtectedPathSnapshot {
    enum Verdict: Equatable {
        case allowed
        /// The path reaches one of the folders or a file in them.
        case protected
        /// The path could not be checked - no permission to look, a loop of
        /// links (refused all the same).
        case uncheckable
    }

    private struct Identity: Hashable {
        let device: dev_t
        let inode: ino_t
    }

    /// Each folder's real path, lowercased, with a trailing "/".
    private var prefixes: [String] = []
    /// The folders themselves and every folder inside them.
    private var folders: Set<Identity> = []
    /// Every file inside them (staging folders included).
    private var files: Set<Identity> = []

    init(_ protected: [ProtectedFolder]) {
        for folder in protected {
            // A folder that is not there (yet) is known by the real path of
            // the folder above it and its own name.
            if let resolved = Self.resolve(folder.path), let real = resolved.realPath {
                let full = resolved.missing.isEmpty ? real : real + "/" + resolved.missing
                prefixes.append(Self.folded(Self.lexical(full)) + "/")
            }
            prefixes.append(Self.folded(Self.lexical(folder.path)) + "/")
            collect(folder.path, depth: 0)
        }
    }

    /// Whether a request may name `value` as a path. Only text that could be
    /// a path is looked at: with a "/" in it, starting with "~", or a file
    /// URL; anything else names nothing here.
    func verdict(for value: String) -> Verdict {
        var candidates: [String] = []
        // C stops at a NUL; what a call would open is the part before it.
        let text = value.split(separator: "\0", maxSplits: 1, omittingEmptySubsequences: false).first.map(String.init) ?? value
        if text.hasPrefix("~") { candidates.append((text as NSString).expandingTildeInPath) }
        if text.lowercased().hasPrefix("file:"), let url = URL(string: text), url.isFileURL {
            candidates.append(url.path)
        }
        if text.contains("/") { candidates.append(text) }
        var worst = Verdict.allowed
        for candidate in candidates {
            switch check(candidate) {
            case .protected: return .protected
            case .uncheckable: worst = .uncheckable
            case .allowed: break
            }
        }
        return worst
    }

    private func check(_ raw: String) -> Verdict {
        let absolute = raw.hasPrefix("/") ? raw : FileManager.default.currentDirectoryPath + "/" + raw
        guard let resolved = Self.resolve(absolute) else { return .uncheckable }
        guard let real = resolved.realPath else { return .allowed } // names nothing a call could open
        if files.contains(resolved.identity) || folders.contains(resolved.identity) { return .protected }
        // The real path with what does not exist yet after it, its "." and
        // ".." taken as written (they are never resolved by the system
        // while a folder before them is missing).
        let full = Self.folded(Self.lexical(real + (resolved.missing.isEmpty ? "" : "/" + resolved.missing))) + "/"
        if prefixes.contains(where: { full.hasPrefix($0) }) { return .protected }
        // Every folder above, by identity.
        var parent = (real as NSString).deletingLastPathComponent
        while true {
            var info = stat()
            guard stat(parent, &info) == 0 else { return .uncheckable }
            if folders.contains(Identity(device: info.st_dev, inode: info.st_ino)) { return .protected }
            if parent == "/" { break }
            parent = (parent as NSString).deletingLastPathComponent
        }
        return .allowed
    }

    private struct Resolved: Equatable {
        /// The real path of the deepest part that exists (nil: the path can
        /// name no file at all, e.g. a part longer than a name may be).
        let realPath: String?
        let identity: Identity
        /// What follows it that does not exist (empty when all of it does).
        let missing: String

        static func == (a: Resolved, b: Resolved) -> Bool {
            a.realPath == b.realPath && a.identity == b.identity && a.missing == b.missing
        }
    }

    /// Opens `path` - or, part by part from the end, the nearest folder
    /// above it that exists - and reads its real path and identity. nil
    /// when that fails for any other reason than a part not being there.
    private static func resolve(_ path: String) -> Resolved? {
        var probe = path
        while probe.count > 1, probe.hasSuffix("/") { probe.removeLast() }
        var missing: [String] = []
        for _ in 0 ..< 4096 {
            // For events only: no read permission needed, no data read.
            let fd = open(probe, O_EVTONLY | O_NONBLOCK | O_CLOEXEC)
            if fd >= 0 {
                defer { close(fd) }
                var info = stat()
                var buffer = [CChar](repeating: 0, count: Int(MAXPATHLEN))
                guard fstat(fd, &info) == 0, fcntl(fd, F_GETPATH, &buffer) == 0 else { return nil }
                return Resolved(realPath: String(cString: buffer),
                                identity: Identity(device: info.st_dev, inode: info.st_ino),
                                missing: missing.reversed().joined(separator: "/"))
            }
            switch errno {
            case ENOENT, ENOTDIR:
                guard let slash = probe.lastIndex(of: "/") else { return nil }
                missing.append(String(probe[probe.index(after: slash)...]))
                probe = slash == probe.startIndex ? "/" : String(probe[..<slash])
                while probe.count > 1, probe.hasSuffix("/") { probe.removeLast() }
            case ENAMETOOLONG:
                return Resolved(realPath: nil, identity: Identity(device: 0, inode: 0), missing: "")
            default:
                return nil
            }
        }
        return nil
    }

    /// `path` with "//", "." and ".." taken away as written.
    private static func lexical(_ path: String) -> String {
        var parts: [Substring] = []
        for part in path.split(separator: "/", omittingEmptySubsequences: true) {
            if part == "." { continue }
            if part == ".." { _ = parts.popLast(); continue }
            parts.append(part)
        }
        return "/" + parts.joined(separator: "/")
    }

    /// How the file system compares names: letter case and Unicode forms aside.
    private static func folded(_ path: String) -> String {
        path.decomposedStringWithCanonicalMapping.lowercased()
    }

    /// Records the folder at `path`, the folders in it and every file in
    /// them, three levels deep (the store, .staging, one reservation).
    private mutating func collect(_ path: String, depth: Int) {
        var info = stat()
        guard lstat(path, &info) == 0 else { return }
        let identity = Identity(device: info.st_dev, inode: info.st_ino)
        if (info.st_mode & S_IFMT) == S_IFDIR {
            folders.insert(identity)
            guard depth < 3, let names = try? FileManager.default.contentsOfDirectory(atPath: path) else { return }
            for name in names { collect(path + "/" + name, depth: depth + 1) }
        } else {
            files.insert(identity)
        }
    }
}

enum ProtectedPaths {
    /// The answer to a request that names a protected path.
    static func refusal(_ verdict: ProtectedPathSnapshot.Verdict, field: String? = nil) -> HTTPResponse? {
        let place = field.map { "\"\($0)\" " } ?? "the request "
        switch verdict {
        case .allowed:
            return nil
        case .protected:
            return .error(400, "\(place)names a file in H3cApp's uploads folder; name an upload as \"upload:<upload_id>\"",
                          code: "upload_path_not_allowed")
        case .uncheckable:
            return .error(400, "\(place)names a path that could not be checked", code: "path_not_checkable")
        }
    }

    /// Every text in `value` (a decoded JSON body), with where it is.
    static func strings(in value: Any, at place: String = "") -> [(field: String, text: String)] {
        switch value {
        case let text as String:
            return [(place, text)]
        case let list as [Any]:
            return list.enumerated().flatMap { strings(in: $1, at: "\(place)[\($0)]") }
        case let object as [String: Any]:
            return object.sorted { $0.key < $1.key }
                .flatMap { strings(in: $1, at: place.isEmpty ? $0 : "\(place).\($0)") }
        default:
            return []
        }
    }

    /// The first text in `request` (its JSON body, its query) that names a
    /// protected path, as the answer to give; nil when none does. The
    /// folders are only listed when some text could be a path.
    static func refusal(for request: HTTPRequest, protecting folders: [ProtectedFolder]) -> HTTPResponse? {
        var texts = request.query.sorted { $0.key < $1.key }.map { (field: $0.key, text: $0.value) }
        if !request.body.isEmpty, let body = try? JSONSerialization.jsonObject(with: request.body, options: [.fragmentsAllowed]) {
            texts += strings(in: body)
        }
        let candidates = texts.filter { $0.text.contains("/") || $0.text.hasPrefix("~") || $0.text.lowercased().hasPrefix("file:") }
        guard !candidates.isEmpty else { return nil }
        let snapshot = ProtectedPathSnapshot(folders)
        for candidate in candidates {
            if let refusal = refusal(snapshot.verdict(for: candidate.text), field: candidate.field.isEmpty ? nil : candidate.field) {
                return refusal
            }
        }
        return nil
    }
}

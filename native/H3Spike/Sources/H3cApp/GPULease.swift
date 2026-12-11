import Foundation

// The GPU shared with another process (docs/plans/PROMPT_PLAN.ja.md 9.2 and 10,
// H6): H3cApp Prompt Helper's local LLM (tools/h3_llm_worker.c) and this app
// both lock one file, Application Support/H3cApp/gpu.lock, with flock(2).
// The worker holds it exclusively from before it loads its weights until
// it exits; this app holds it shared while it generates, joins clips,
// enlarges or makes a RefMod, so either one can see the other is using the
// GPU, and windows of this app do not stop each other. The kernel lets go
// of a lock when its process ends, crashed or not, so nothing is left held.
// The worker writes who it is into the file ({"holder", "pid", "since"});
// that is only read to say who holds the lock, never trusted as the lock.

final class GPULease {
    static let path = h3AppSupportDirectory + "/gpu.lock"
    private var descriptor: Int32 = -1

    deinit { release() }

    var isHeld: Bool { descriptor >= 0 }

    /// Takes the lock shared (without waiting). False when another process
    /// holds it exclusively.
    @discardableResult
    func holdShared() -> Bool {
        if descriptor >= 0 { return true }
        let fd = Self.open()
        guard fd >= 0 else { return true }   // no lock file possible: do not stop the app
        guard flock(fd, LOCK_SH | LOCK_NB) == 0 else { close(fd); return false }
        descriptor = fd
        return true
    }

    func release() {
        guard descriptor >= 0 else { return }
        flock(descriptor, LOCK_UN)
        close(descriptor)
        descriptor = -1
    }

    /// Why this app should not start GPU work now: another process (the
    /// helper's local LLM) holds the lock exclusively. Nil when it is free.
    static func heldElsewhereMessage() -> String? {
        let fd = open()
        guard fd >= 0 else { return nil }
        defer { close(fd) }
        if flock(fd, LOCK_SH | LOCK_NB) == 0 {
            flock(fd, LOCK_UN)
            return nil
        }
        return String(localized: "H3cApp Prompt Helper のローカルの LLM が GPU を使っています。LLM を終了してから始めてください")
    }

    private static func open() -> Int32 {
        try? FileManager.default.createDirectory(atPath: h3AppSupportDirectory, withIntermediateDirectories: true)
        return Darwin.open(path, O_RDWR | O_CREAT | O_CLOEXEC, 0o644)
    }
}

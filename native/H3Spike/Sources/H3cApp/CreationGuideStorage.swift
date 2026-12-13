import AppKit
import SwiftUI

// 制作設定ガイド, screen ③ (spec 2C-2): where a preparation writes, checked
// on the disk itself, and the space it takes there. A place is recorded
// with its disk when the preparation starts; at a resume, a change of
// place and before each start it is checked again: a disk that is not
// connected, another disk of the same name, a folder that cannot be
// written. Space is summed per disk from what each step writes there.

/// A folder and the disk it was on when the preparation started.
struct GuidePlace: Codable, Equatable {
    var path: String
    var volumeUUID: String?
    var volumeName: String?
}

enum GuidePlaceProblem: Equatable {
    /// The disk the path names (/Volumes/<name>) is not connected.
    case notConnected(String)
    /// A disk of that name is connected, but not the one the preparation used.
    case otherDisk(String)
    case notWritable(String)

    var message: String {
        switch self {
        case .notConnected(let name):
            return String(localized: "保存先のディスク「\(name)」がつながっていません。つなぎ直すか、保存先を選び直してください。")
        case .otherDisk(let name):
            return String(localized: "「\(name)」は、準備を始めたときとは別のディスクです（同じ名前の別のディスク）。元のディスクをつなぐか、保存先を選び直してください。")
        case .notWritable(let path):
            return String(localized: "「\(path)」には書き込めません（読み出し専用のディスクや、書き込みを許可されていないフォルダです）。保存先を選び直してください。")
        }
    }
}

/// How to look at disks: the real ones, or ones given in a test.
struct GuidePlaceProbe {
    var exists: (String) -> Bool
    var writable: (String) -> Bool
    /// The disk a folder that exists is on.
    var volume: (String) -> (uuid: String?, name: String?)
    var free: (String) -> Int64?
}

extension GuidePlaceProbe {
    static let live = GuidePlaceProbe(
        exists: { FileManager.default.fileExists(atPath: $0) },
        writable: { FileManager.default.isWritableFile(atPath: $0) },
        volume: { path in
            let values = try? URL(fileURLWithPath: path).resolvingSymlinksInPath()
                .resourceValues(forKeys: [.volumeUUIDStringKey, .volumeNameKey])
            return (values?.volumeUUIDString, values?.volumeName)
        },
        free: { volumeFreeBytes(at: $0) })
}

enum GuidePlaceCheck {
    /// The nearest folder that exists, never leaving the disk the path
    /// names: a path on /Volumes/<name> with that disk gone has none
    /// (its parent is the startup disk, whose space would be wrong).
    static func existingAncestor(_ path: String, probe: GuidePlaceProbe) -> String? {
        let parts = URL(fileURLWithPath: path).standardized.pathComponents
        var floor = "/"
        if parts.count >= 3, parts[1] == "Volumes" {
            floor = "/Volumes/" + parts[2]
            if !probe.exists(floor) { return nil }
        }
        var current = URL(fileURLWithPath: path).standardized.path
        while true {
            if probe.exists(current) { return current }
            if current == floor || current == "/" { return nil }
            current = (current as NSString).deletingLastPathComponent
        }
    }

    static func diskName(_ path: String) -> String? {
        let parts = URL(fileURLWithPath: path).standardized.pathComponents
        return parts.count >= 3 && parts[1] == "Volumes" ? parts[2] : nil
    }

    /// The place as it is now, against the one recorded at the start.
    static func check(_ path: String, recorded: GuidePlace? = nil,
                      probe: GuidePlaceProbe) -> (place: GuidePlace?, problem: GuidePlaceProblem?) {
        guard let folder = existingAncestor(path, probe: probe) else {
            return (nil, .notConnected(diskName(path) ?? path))
        }
        let volume = probe.volume(folder)
        let place = GuidePlace(path: path, volumeUUID: volume.uuid, volumeName: volume.name)
        if let was = recorded?.volumeUUID, let now = volume.uuid, was != now {
            return (place, .otherDisk(volume.name ?? diskName(path) ?? path))
        }
        if !probe.writable(folder) { return (place, .notWritable(folder)) }
        return (place, nil)
    }
}

/// Something a preparation writes.
struct GuideWrite: Equatable {
    enum Kind: Equatable {
        /// Still to download (a resumed file: the rest).
        case download
        /// Copied from another disk (on the same disk a part is cloned:
        /// nothing, so it is not listed).
        case copy
        /// Written by the import itself (a text encoder cut to 50 layers),
        /// while its source is still there.
        case convert
        /// The int8 cache made after the import.
        case cache
    }
    var location: String
    var bytes: Int64
    var kind: Kind

    /// A part of a registered model copied into `root`: nothing on its
    /// own disk (a clone), all of it on another.
    static func copy(_ bytes: Int64, from source: String, into root: String, probe: GuidePlaceProbe) -> GuideWrite? {
        guard bytes > 0 else { return nil }
        let a = GuidePlaceCheck.existingAncestor(source, probe: probe).flatMap { probe.volume($0).uuid }
        let b = GuidePlaceCheck.existingAncestor(root, probe: probe).flatMap { probe.volume($0).uuid }
        if let a, let b, a == b { return nil }
        return GuideWrite(location: root, bytes: bytes, kind: .copy)
    }
}

/// One disk's share of a preparation. Nothing is freed before it ends
/// (the downloads go to the Trash on the same disk, a cut encoder's
/// source stays until the import is done, the cache comes last), so the
/// peak on each disk is what is written to it, plus the headroom once.
struct GuideVolumeSpace: Equatable, Identifiable {
    var id: String
    var name: String?
    var locations: [String]
    var download: Int64 = 0
    var copy: Int64 = 0
    var convert: Int64 = 0
    var cache: Int64 = 0
    var free: Int64?
    var problem: GuidePlaceProblem?
    var margin: Int64 = ModelDownloader.spaceMargin

    var peak: Int64 { download + copy + convert + cache }
    var requiredFree: Int64 { peak + margin }
    /// Exactly enough is enough (the downloader's rule).
    var fits: Bool { problem == nil && (free.map { ModelDownloader.fits(free: $0, remaining: peak) } ?? false) }
    var shortBy: Int64? { free.map { max(0, requiredFree - $0) } }
    var holdsCacheOnly: Bool { cache > 0 && download == 0 && copy == 0 && convert == 0 }

    /// `recorded`: the places as the preparation started, by path.
    static func sum(_ writes: [GuideWrite], recorded: [String: GuidePlace] = [:],
                    probe: GuidePlaceProbe) -> [GuideVolumeSpace] {
        var disks: [GuideVolumeSpace] = []
        for write in writes where write.bytes > 0 {
            let checked = GuidePlaceCheck.check(write.location, recorded: recorded[write.location], probe: probe)
            let id: String
            if checked.problem != nil {
                id = "problem:" + write.location
            } else {
                id = checked.place?.volumeUUID ?? write.location
            }
            var index = disks.firstIndex { $0.id == id }
            if index == nil {
                let folder = GuidePlaceCheck.existingAncestor(write.location, probe: probe)
                disks.append(GuideVolumeSpace(id: id, name: checked.place?.volumeName, locations: [],
                                              free: checked.problem == nil ? folder.flatMap(probe.free) : nil,
                                              problem: checked.problem))
                index = disks.count - 1
            }
            guard let i = index else { continue }
            if !disks[i].locations.contains(write.location) { disks[i].locations.append(write.location) }
            switch write.kind {
            case .download: disks[i].download += write.bytes
            case .copy: disks[i].copy += write.bytes
            case .convert: disks[i].convert += write.bytes
            case .cache: disks[i].cache += write.bytes
            }
        }
        return disks
    }
}

extension View {
    /// Runs `action` when a disk is connected, removed or renamed, so a
    /// screen that shows a place's disk reads it again while it is open.
    func onVolumesChange(_ action: @escaping () -> Void) -> some View {
        let center = NSWorkspace.shared.notificationCenter
        return onReceive(center.publisher(for: NSWorkspace.didMountNotification)) { _ in action() }
            .onReceive(center.publisher(for: NSWorkspace.didUnmountNotification)) { _ in action() }
            .onReceive(center.publisher(for: NSWorkspace.didRenameVolumeNotification)) { _ in action() }
    }
}

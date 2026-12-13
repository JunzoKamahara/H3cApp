import Foundation
import H3Engine

/// What the guide's setups can reuse from this Mac (spec 3): the
/// registered video models' parts and caches, the light text encoders,
/// a pi-H3 adapter and a still-image model. Read from the files
/// themselves, off the main thread; plain data, so the planner can be
/// tested without files.
struct InstalledInventory: Equatable {
    /// A DiT: how fine its weights are (1 = 4-bit, 2 = 8-bit, 3 = 16-bit
    /// and up), and whether pi-H3 can run on it.
    struct DiT: Equatable {
        var rank: Double
        var curve: Bool
        var hyperflow = false
    }

    struct VideoModel: Equatable {
        var id: UUID
        var name: String
        var fl2va: DiT?
        var ref2va: DiT?
        /// The standard 32B text encoder in the folder: its rank, nil when
        /// the folder has none (a model for light encoders) or a cut one.
        var encoderRank: Double?
        /// The vision part next to that encoder.
        var vision = false
        var vae = false
        var fl2vaCache = false
        var ref2vaCache = false
        /// The model the creation window uses now.
        var active = false
        /// Imported or downloaded by the app (its record is in the folder).
        /// A folder registered by hand may hold a merged or distilled DiT
        /// that its files do not tell apart, so it comes after these.
        var imported = false
        /// Prepared by the guide and not registered yet (2C): applying it
        /// registers it under this id (stage 3).
        var prepared = false
    }

    var models: [VideoModel] = []
    /// Bytes still to download, by text encoder component id ("qwen3vl4b",
    /// "h3_qwen3vl_keys"...): absent means the whole component.
    var lightMissing: [String: Int64] = [:]
    /// A registered pi-H3 adapter with its pixel head.
    struct PiH3Found: Equatable {
        var id: UUID
        var name: String
        var path: String
        var enabled: Bool
        var identity: PiH3Identity
    }

    var piH3Entries: [PiH3Found] = []
    /// The registered pi-H3 1.5 2-step release (running as 1.5), by name.
    var piH3Adapter: String?
    var piH3AdapterID: UUID?
    /// A 1.0 2-step one, when that is all there is.
    var piH3Older: String?
    /// The guide fetched and checked the 1.5 2-step release, not registered.
    var piH3Downloaded = false
    /// Fetching it where the guide puts it, when it is not here.
    var piH3Estimate: GuideDownloadEstimate?
    /// The P-H3-Image install (either form), by its listed name.
    var stillImageModel: String?
    /// Its entry, for applying it: the one in use when it is one.
    var stillImageEntry: H3ModelEntry?
    /// Fetching it where it would go (files part-way down counted), when
    /// it is not installed: screens ① ② show what screen ③ does.
    var stillImageEstimate: GuideDownloadEstimate?

    static let empty = InstalledInventory()

    /// 1 for 4-bit, 2 for 8-bit (GGUF Q8, ComfyUI int8), 3 for 16 bits and up.
    static func rank(ofType type: String) -> Double {
        let t = type.uppercased()
        if t.contains("BF16") || t.contains("F16") || t.contains("F32") { return 3 }
        if t.contains("Q8") || t.contains("INT8") || t == "I8" { return 2 }
        if t.contains("Q6") || t.contains("Q5") { return 1.5 }
        if t.contains("Q4") { return 1 }
        return 0
    }

    /// Reads the library's entries. Header reads only; call off the main thread.
    static func read(models entries: [H3ModelEntry], activeModel: UUID?, loras: [LoRAEntry],
                     imageModels: [H3ModelEntry], activeImageModel: UUID? = nil,
                     lightComponents: [TextEncoderComponent],
                     prepared: [GuideVideoJob] = []) -> InstalledInventory {
        var inventory = InstalledInventory()
        let fm = FileManager.default
        // The guide's candidates: a folder whose import finished, not
        // registered (once registered, the entry stands for it).
        let candidates = prepared.filter { job in
            job.kind == .newModel && job.stage == .done
                && fm.fileExists(atPath: job.root + "/" + ModelImportManifest.fileName)
                && !entries.contains { ModelLibrary.folderIdentity($0.path) == ModelLibrary.folderIdentity(job.root) }
        }.map { H3ModelEntry(id: $0.modelID, name: $0.name, path: $0.root) }
        for entry in entries + candidates where fm.fileExists(atPath: entry.path) {
            var model = VideoModel(id: entry.id, name: entry.name)
            model.prepared = candidates.contains { $0.id == entry.id }
            model.active = entry.id == activeModel
            model.imported = ModelImportManifest.load(modelPath: entry.path) != nil
            model.fl2va = dit(entry.path + "/FL2VA/transformer")
            model.ref2va = dit(entry.path + "/Ref2VA/transformer")
            let encoder = entry.path + "/FL2VA/text_encoder"
            if let gguf = ModelDetail.files(encoder, ".gguf").first(where: { !$0.hasSuffix("/mmproj.gguf") }),
               let info = try? H3GGUFInfo.inspect(path: gguf), info.textLayers >= 50 {
                model.encoderRank = rank(ofType: info.mainType)
                model.vision = info.hasVision || fm.fileExists(atPath: encoder + "/mmproj.gguf")
            } else if let st = SafetensorsSummary(dir: encoder),
                      st.layerCount(prefix: "model.language_model.layers.") >= 50 {
                model.encoderRank = rank(ofType: st.mainType)
                model.vision = st.names.contains { $0.hasPrefix("model.visual.") }
                    || fm.fileExists(atPath: encoder + "/vision.safetensors")
            }
            model.vae = fm.fileExists(atPath: entry.path + "/FL2VA/video_vae/source")
                && fm.fileExists(atPath: entry.path + "/FL2VA/audio_vae")
            let cache = modelCacheDirectory(path: entry.path, id: entry.id)
            model.fl2vaCache = ModelDetail.fileSize(cache + "/dit_int8_v2.cache") > 0
            model.ref2vaCache = ModelDetail.fileSize(cache + "/dit_int8_v2_ref2va.cache") > 0
            inventory.models.append(model)
        }
        for component in lightComponents {
            inventory.lightMissing[component.id] = component.missingBytes
        }
        // The version a file runs as (the engine's rule) and the release it
        // is (its SHA-256): a renamed 1.5 file runs as 1.0 and does not count.
        for entry in loras {
            guard let size = PiH3Release.fileSize(entry.path),
                  let info = try? H3LoRAInfo.inspect(path: entry.path), info.piH3 == .pixels else { continue }
            var sha = entry.sha256Bytes == size ? entry.sha256 : nil
            if sha == nil, PiH3Release.all.contains(where: { $0.bytes == size }) {
                sha = try? FileHash.sha256(ofFile: entry.path)
            }
            inventory.piH3Entries.append(PiH3Found(id: entry.id, name: entry.name, path: entry.path, enabled: entry.enabled,
                                                   identity: PiH3Identity.of(path: entry.path, sha256: sha)))
        }
        let release = PiH3Release.v15TwoStep
        let adapter = inventory.piH3Entries.first { $0.identity.is(release) }
        inventory.piH3Adapter = adapter?.name
        inventory.piH3AdapterID = adapter?.id
        if inventory.piH3Adapter == nil {
            inventory.piH3Older = inventory.piH3Entries.first { $0.identity.version == .v1_0 && $0.identity.steps == 2 }?.name
            if release.verified(), !loras.contains(where: { $0.path == release.localPath }) {
                inventory.piH3Downloaded = true
            } else {
                inventory.piH3Estimate = release.estimate()
            }
        }
        let ph3 = imageModels.filter { H3ImageModel.installed(at: $0.path)?.kind == .ph3 }
        inventory.stillImageEntry = ph3.first { $0.id == activeImageModel } ?? ph3.first
        inventory.stillImageModel = inventory.stillImageEntry?.name
        return inventory
    }

    private static func dit(_ transformer: String) -> DiT? {
        if let gguf = ModelDetail.files(transformer, ".gguf").first, let info = try? H3GGUFInfo.inspect(path: gguf) {
            return DiT(rank: rank(ofType: info.mainType), curve: info.curveAdaLN, hyperflow: info.hyperflow)
        }
        let safetensors = ModelDetail.files(transformer, ".safetensors")
        if safetensors.count == 1, let info = try? H3GGUFInfo.inspect(path: safetensors[0]), info.comfyInt8 {
            return DiT(rank: 2, curve: info.curveAdaLN, hyperflow: info.hyperflow)
        }
        if let st = SafetensorsSummary(dir: transformer) {
            return DiT(rank: rank(ofType: st.mainType), curve: st.names.contains("adaln_t_table"))
        }
        return nil
    }
}

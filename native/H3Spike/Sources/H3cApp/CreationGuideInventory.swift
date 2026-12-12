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
    }

    var models: [VideoModel] = []
    /// Bytes still to download, by text encoder component id ("qwen3vl4b",
    /// "h3_qwen3vl_keys"...): absent means the whole component.
    var lightMissing: [String: Int64] = [:]
    /// A pi-H3 1.5 2-step adapter with its pixel head, by its listed name
    /// (the version is told from the file name, as the app does).
    var piH3Adapter: String?
    /// An earlier (1.0) one, when that is all there is.
    var piH3Older: String?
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
                     lightComponents: [TextEncoderComponent]) -> InstalledInventory {
        var inventory = InstalledInventory()
        let fm = FileManager.default
        for entry in entries where fm.fileExists(atPath: entry.path) {
            var model = VideoModel(id: entry.id, name: entry.name)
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
        let twoStep = loras.filter { entry in
            guard fm.fileExists(atPath: entry.path), entry.path.lowercased().contains("2step"),
                  let info = try? H3LoRAInfo.inspect(path: entry.path) else { return false }
            return info.piH3 == .pixels
        }
        inventory.piH3Adapter = twoStep.first { $0.path.lowercased().contains("pi_h3_1_5") }?.name
        if inventory.piH3Adapter == nil { inventory.piH3Older = twoStep.first?.name }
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

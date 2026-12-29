import Foundation
import H3Engine

/// A dense AdaLN LoRA (issue #13's 8-step Turbo v1.2) on a curve-form
/// ("pruned") transformer: the engine needs the same model's time embedder
/// (H3_TIME_EMBEDDER) and refuses at DiT setup, after the text encoder has
/// run. Told before anything starts, for every transformer the run uses.
enum DenseAdaLNRule {
    /// The first transformer that cannot take the adapter, or nil.
    /// `transformers` is whether each clip uses Ref2VA, in order.
    static func refusedTransformer(denseAdapter: Bool, timeEmbedder: String?,
                                   transformers: [Bool], curveForm: (Bool) -> Bool) -> Bool? {
        guard denseAdapter, timeEmbedder == nil else { return nil }
        return transformers.first(where: curveForm)
    }

    /// Whether a LoRA that is on adds dense AdaLN factors: its header says
    /// so, it is no pi-H3 (whose own refusal is the engine's), its strength
    /// is not 0 (a negative one counts) and H3_LORA_NO_ADALN does not turn
    /// the factors off - h3_lora.c drops them in both cases.
    static func addsDenseAdaLN(denseAdaLN: Bool, piH3: Bool, strength: Float,
                               adaLNDisabled: Bool = H3Engine.loraAdaLNDisabled) -> Bool {
        denseAdaLN && !piH3 && strength != 0 && !adaLNDisabled
    }
}

extension GenerationViewModel {
    /// The LoRA that is on and adds dense AdaLN factors (read from its
    /// header; nil until that is in - the API reads it first, readLoRAInfoNow
    /// - and for pi-H3 or a strength of 0, DenseAdaLNRule.addsDenseAdaLN).
    var denseAdaLNAdapter: LoRAEntry? {
        guard modelFamily.can(.lora) else { return nil }
        return library.enabledLoRAs.first { entry in
            guard let info = try? library.loraInfo(for: entry)?.get() else { return false }
            return DenseAdaLNRule.addsDenseAdaLN(denseAdaLN: info.denseAdaLN, piH3: info.piH3 != .none,
                                                 strength: entry.strength)
        }
    }

    var denseAdaLNProblem: String? {
        guard let adapter = denseAdaLNAdapter else { return nil }
        let transformers = isChained
            ? chainClipsUseReferences(chainClipImagePlans(), formReferences: effectiveReferenceImages)
            : [currentUsesReferences]
        guard let ref2va = DenseAdaLNRule.refusedTransformer(
            denseAdapter: true, timeEmbedder: H3Engine.timeEmbedderOption,
            transformers: transformers, curveForm: { self.transformerIsCurveForm(usesReferences: $0) })
        else { return nil }
        return String(localized: "追加モデル「\(adapter.name)」はAdaLNも補正するため、軽量版（pruned）の\(ref2va ? "Ref2VA" : "FL2VA")では同じモデルのtime embedderが要ります（H3_TIME_EMBEDDER）。完全版のモデルを使うか、このLoRAをオフにしてください")
    }
}

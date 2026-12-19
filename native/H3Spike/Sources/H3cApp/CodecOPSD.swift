import Foundation
import H3Engine

// 参照を圧縮（実験的）: CodecOPSD's reference pruning (docs/plans/CODECOPSD_SPEC.ja.md
// §1, §8). The engine analyses the reference pictures and videos in the
// process (native-v1 masks), leaves out the DiT rows they find redundant and
// shows H3's text encoder only the kept vision tokens. No adapter weights:
// the reference-row LoRA was not adopted (docs/plans/CODECOPSD_VERIFY.ja.md §7,
// §8), so nothing is registered, converted or cached on disk.
//
// Offered for what was verified: Ref2VA with picture or video references,
// plain MiniMax H3 (with or without pi-H3), all 50 DiT blocks, standard or
// fast attention. Not with RefMod references, a continuation or a つなげて生成
// (whose later clips continue the first), HyperFlow, Pika-H3-Flex, Sol-Attn
// or the 最速 preset's token reduction.

/// Why 参照を圧縮 cannot be used with a form.
enum CodecOPSDBlock: Equatable {
    case notReferences, refmod, noVisualReference, hyperflow, continuation,
         chained, solAttention, tokenReduction, layerSkip, pikaFlex

    var label: String {
        switch self {
        case .notReferences: return String(localized: "参照画像・動画で作るときに使えます")
        case .refmod: return String(localized: "RefModの参照とは一緒に使えません")
        case .noVisualReference: return String(localized: "画像か動画の参照があるときに使えます")
        case .hyperflow: return String(localized: "HyperFlowでは使えません")
        case .continuation: return String(localized: "続きを作るときは使えません")
        case .chained: return String(localized: "つなげて生成では使えません")
        case .solAttention: return String(localized: "Sol-Attnとは一緒に使えません")
        case .tokenReduction: return String(localized: "速さ「最速」とは一緒に使えません")
        case .layerSkip: return String(localized: "層を省くときは使えません")
        case .pikaFlex: return String(localized: "Pika-H3-Flexとは一緒に使えません")
        }
    }

    /// For the API's 400 ("\"codecopsd\" ...").
    var apiMessage: String {
        switch self {
        case .notReferences: return "needs reference_paths"
        case .refmod: return "does not take RefMod references"
        case .noVisualReference: return "needs a picture or video reference"
        case .hyperflow: return "is not available for HyperFlow"
        case .continuation: return "cannot be combined with continue_from"
        case .chained: return "cannot be used for a chained length"
        case .solAttention: return "cannot be combined with sol_attention"
        case .tokenReduction: return "cannot be combined with speed_mode fastest"
        case .layerSkip: return "needs all 50 DiT layers"
        case .pikaFlex: return "cannot be combined with Pika-H3-Flex"
        }
    }
}

extension GenerationViewModel {
    /// Why 参照を圧縮 cannot be used with the form as it is; nil when it can.
    var codecopsdBlock: CodecOPSDBlock? {
        guard creationMethod == .image, imageInputMode == .referenceImage else { return .notReferences }
        if referenceImages.contains(where: { $0.kind == .refmod }) { return .refmod }
        if !referenceImages.contains(where: { $0.kind == .image || $0.kind == .video || $0.kind == .videoAudio }) {
            return .noVisualReference
        }
        if isHyperFlow { return .hyperflow }
        if usesPikaFlex { return .pikaFlex }
        if continuation != nil { return .continuation }
        if isChained { return .chained }
        if useSolAttention { return .solAttention }
        let speed = speedSettings
        if speed.tokenReduction { return .tokenReduction }
        if speed.ditLayers < 50 { return .layerSkip }
        return nil
    }

    var codecopsdUnavailableReason: String? { codecopsdBlock?.label }

    /// What a generation started now would request.
    var useCodecOPSD: Bool { compressReferences && codecopsdUnavailableReason == nil }

    /// The note under the switch while it is on: the references' share of
    /// the work, when the plan says it is too small to gain much.
    var codecopsdNote: String? {
        guard useCodecOPSD, let codec = currentGenerationPlan?.codecopsd else { return nil }
        if codec.limitedSpeedup {
            return String(localized: "参照は計算全体の\(Int((codec.pictureShare * 100).rounded()))%なので、速くなるのはわずかです（遅くなることもあります）")
        }
        return nil
    }
}

extension GenerationViewModel {
    /// Why 参照を圧縮 cannot be used on the image form's edit; nil when it can.
    /// Verified on MiniMax H3 Image with its standard and light text
    /// encoders (docs/plans/CODECOPSD_VERIFY.ja.md §12); not P-H3-Image.
    var imageCodecopsdUnavailableReason: String? {
        if imageEditReferences.isEmpty { return String(localized: "参照画像で編集するときに使えます") }
        if imageModelIsPH3 { return String(localized: "P-H3-Imageでは使えません") }
        return nil
    }

    /// For the API's 400.
    var imageCodecopsdAPIBlock: String? {
        if imageEditReferences.isEmpty { return "needs references" }
        if imageModelIsPH3 { return "is not available for P-H3-Image" }
        return nil
    }

    var useImageCodecOPSD: Bool { compressImageReferences && imageCodecopsdUnavailableReason == nil }
}

extension H3CodecOPSDRun {
    /// "参照を圧縮: 9,324 → 2,797" for the video's details: the visual
    /// references' DiT rows before and after.
    var summary: String {
        let total = references.reduce(0) { $0 + $1.ditTotal }
        let kept = references.reduce(0) { $0 + $1.ditKept }
        return String(localized: "参照を圧縮（\(total.formatted()) → \(kept.formatted())）")
    }
}

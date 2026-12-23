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
// plain MiniMax H3 (with or without pi-H3, or Pika-H3-Flex's Ref2VA adapter),
// all 50 DiT blocks, standard or fast attention. Not with RefMod references,
// a continuation or a つなげて生成 (whose later clips continue the first),
// HyperFlow, Sol-Attn or the 最速 preset's token reduction.
//
// Pika-H3-Flex keeps its own switch (compressPikaReferences): a choice made
// for plain H3 never turns it on under Pika, and an older Pika draft starts
// without it. Under Pika, 参照補正（実験的） (CodecOPSDCorrection.swift) can
// add the reference-row LoRA at strength 1, with standard attention.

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
        case .pikaFlex: return String(localized: "Pika-H3-Flexでは参照画像用（Ref2VA）のときだけ使えます")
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
        case .pikaFlex: return "needs Pika-H3-Flex's Ref2VA adapter"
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
        if let pika = pikaFlexAdapter?.file.release, pika.model != .ref2va { return .pikaFlex }
        if continuation != nil { return .continuation }
        if isChained { return .chained }
        if useSolAttention { return .solAttention }
        let speed = speedSettings
        if speed.tokenReduction { return .tokenReduction }
        if speed.ditLayers < 50 { return .layerSkip }
        return nil
    }

    var codecopsdUnavailableReason: String? { codecopsdBlock?.label }

    /// The form's switch as it reads now: Pika-H3-Flex's own, or the one
    /// for every other model. Turning it off turns 参照補正 off too.
    var codecopsdChoice: Bool {
        get { usesPikaFlex ? compressPikaReferences : compressReferences }
        set {
            if usesPikaFlex { compressPikaReferences = newValue } else { compressReferences = newValue }
            if !newValue { correctReferences = false }
        }
    }

    /// What a generation started now would request.
    var useCodecOPSD: Bool { codecopsdChoice && codecopsdUnavailableReason == nil }

    /// 参照補正（実験的） is shown: compression on, under Pika-H3-Flex.
    var codecopsdCorrectionOffered: Bool { useCodecOPSD && usesPikaFlex }

    /// Why it cannot be switched on as the form is, or nil.
    var codecopsdCorrectionUnavailableReason: String? {
        guard codecopsdCorrectionOffered else { return nil }
        if useFastAttention { return String(localized: "注意の計算「高速」とは一緒に使えません") }
        return nil
    }

    /// The next generation adds the reference-row LoRA.
    var useCodecOPSDCorrection: Bool {
        codecopsdCorrectionOffered && correctReferences && codecopsdCorrectionUnavailableReason == nil
    }

    /// The file it would read, when it is registered and as published.
    var codecopsdCorrectionPath: String? {
        useCodecOPSDCorrection ? CodecOPSDCorrection.shared.state.path : nil
    }

    /// Why a generation asking for it cannot start (no file, a file being
    /// checked, missing or changed): never silently run without it.
    var codecopsdCorrectionProblem: String? {
        useCodecOPSDCorrection ? CodecOPSDCorrection.shared.state.problem : nil
    }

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
    /// With 参照補正: the SHA-256 of the file it read (the published one,
    /// the only file the app passes: CodecOPSDCorrectionState.ready).
    var recordingCorrection: H3CodecOPSDRun {
        var run = self
        if run.correctionStrength != nil { run.correctionSHA256 = CodecOPSDCorrectionRelease.sha256 }
        return run
    }

    /// The API's "codecopsd" of a video: the DiT rows before and after, per
    /// reference, and 参照補正 when it was on.
    var apiItem: [String: Any] {
        var item: [String: Any] = [
            "dit_sequence": [ditSequenceBefore, ditSequenceAfter],
            "text_rows": [textRowsBefore, textRowsAfter],
            "references": references.map {
                ["index": $0.index, "dit_total": $0.ditTotal, "dit_kept": $0.ditKept]
            },
        ]
        if let correctionStrength {
            item["correction"] = ["strength": Double(correctionStrength),
                                  "sha256": correctionSHA256 as Any? ?? NSNull()]
        }
        return item
    }

    /// "参照を圧縮: 9,324 → 2,797" for the video's details: the visual
    /// references' DiT rows before and after.
    var summary: String {
        let total = references.reduce(0) { $0 + $1.ditTotal }
        let kept = references.reduce(0) { $0 + $1.ditKept }
        if correctionStrength != nil {
            return String(localized: "参照を圧縮＋参照補正（\(total.formatted()) → \(kept.formatted())）")
        }
        return String(localized: "参照を圧縮（\(total.formatted()) → \(kept.formatted())）")
    }
}

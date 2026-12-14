import Foundation

/// Use macOS's per-app preference so menus, SwiftUI and String(localized:)
/// all pick the same localization at launch.
enum AppLanguage: String, CaseIterable {
    case system, english = "en", japanese = "ja", simplifiedChinese = "zh-Hans"

    private static let key = "AppleLanguages"

    static func current(in defaults: UserDefaults = .standard,
                        domain: String? = Bundle.main.bundleIdentifier) -> Self {
        // Reading the merged defaults would mistake the system languages for an override.
        guard let domain, let languages = defaults.persistentDomain(forName: domain)?[key] as? [String],
              !languages.isEmpty else { return .system }
        // System Settings can store regional identifiers and fallbacks.
        let supported = allCases.filter { $0 != .system }.map(\.rawValue)
        return Bundle.preferredLocalizations(from: supported, forPreferences: languages)
            .first.flatMap(Self.init(rawValue:)) ?? .english
    }

    func save(in defaults: UserDefaults = .standard) {
        if self == .system {
            defaults.removeObject(forKey: Self.key)
        } else {
            defaults.set([rawValue], forKey: Self.key)
        }
    }
}

/// 全体設定 > 生成: the generation preferences every window shares. One copy
/// here rather than one per window's model, so a change made in 全体設定 (or
/// through the API) reaches every open window at once.
@MainActor
final class AppPreferences: ObservableObject {
    static let shared = AppPreferences()

    /// Curve-form AdaLN (H3GenerationParams.adalnCurveDirectory): ~10 s
    /// faster setup per video in every compute mode, values as close to
    /// exact as the dense path but not bit-identical, so the same seed gives
    /// a slightly different video than the dense path. Not part of a draft;
    /// on by default.
    @Published var useAdaLNCurve: Bool =
        UserDefaults.standard.object(forKey: "h3c-app.useAdaLNCurve") as? Bool ?? true {
        didSet { UserDefaults.standard.set(useAdaLNCurve, forKey: "h3c-app.useAdaLNCurve") }
    }
    /// A first or last frame that is a generated image of the clip's own
    /// size conditions the clip by the latent it was generated as, instead
    /// of being encoded by the VAE again (H3GenerationParams.
    /// firstFrameLatent). Off unless turned on: measured on 768x768 clips
    /// (docs/plans/IMAGE_PLAN.ja.md, appendix E), it saves the ~6 s encode - less
    /// than one run differs from the next - and the first frame comes out
    /// no closer to the image than when the image is encoded. No control
    /// in the app sets it; the API's "frame_latents" does per request.
    @Published var useImageLatents: Bool =
        UserDefaults.standard.object(forKey: "h3c-app.useImageLatents") as? Bool ?? false {
        didSet { UserDefaults.standard.set(useImageLatents, forKey: "h3c-app.useImageLatents") }
    }
    /// An image edit takes a reference that is an image generated here, used
    /// at its own size, by the latent it was generated as instead of
    /// encoding the picture again (H3ImageReference.latentPath). On: in the
    /// one pair compared (docs/plans/IMAGE_PLAN.ja.md, appendix F) the parts the
    /// edit leaves alone stayed closer to the reference, and the ~8 s
    /// encode is saved; an edit of an edit does not pass through the VAE
    /// twice. Only for a picture whose file is still the one generated (its
    /// hash is checked). No control in the app sets it; the API's
    /// "reference_latents" does per request.
    @Published var useImageLatentsForEdits: Bool =
        UserDefaults.standard.object(forKey: "h3c-app.useImageLatentsForEdits") as? Bool ?? true {
        didSet { UserDefaults.standard.set(useImageLatentsForEdits, forKey: "h3c-app.useImageLatentsForEdits") }
    }
    /// The longest short side a reference picture of an image edit is
    /// encoded at for the image model (H3ImageParams.referenceMaxShortEdge):
    /// 1024, or the released pipeline's 2048 - four times the reference
    /// rows for a large picture, and several times the time. No control in
    /// the app sets it yet; the API's "reference_short_edge" does per
    /// request.
    @Published var imageReferenceShortEdge: Int =
        UserDefaults.standard.object(forKey: "h3c-app.imageReferenceShortEdge") as? Int ?? 1024 {
        didSet { UserDefaults.standard.set(imageReferenceShortEdge, forKey: "h3c-app.imageReferenceShortEdge") }
    }
    /// 途中の様子: show what the video is turning into while it denoises
    /// (DenoisePreview.swift). Off until turned on, since it needs the
    /// 22.7 MB decoder downloaded first.
    @Published private(set) var showDenoisePreview: Bool =
        UserDefaults.standard.bool(forKey: "h3c-app.showDenoisePreview") {
        didSet { UserDefaults.standard.set(showDenoisePreview, forKey: "h3c-app.showDenoisePreview") }
    }
    /// 途中の様子 for still images (ImageDenoisePreview.swift): a linear map
    /// shipped in the app, so nothing to download and on by default.
    @Published var showImageDenoisePreview: Bool =
        UserDefaults.standard.object(forKey: "h3c-app.showImageDenoisePreview") as? Bool ?? true {
        didSet { UserDefaults.standard.set(showImageDenoisePreview, forKey: "h3c-app.showImageDenoisePreview") }
    }
    /// One download for the whole app, whichever window asked for it.
    let denoisePreviewDownloader = DenoisePreviewDownloader()

    /// Turns 途中の様子 on or off, fetching the decoder when it is turned on
    /// and not there yet.
    func setShowDenoisePreview(_ on: Bool) {
        showDenoisePreview = on
        if on && !DenoisePreviewWeights.isPresent { denoisePreviewDownloader.download() }
    }
}

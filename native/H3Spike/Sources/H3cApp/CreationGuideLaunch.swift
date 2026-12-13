import Foundation

// 制作設定ガイド at launch (spec §1, G1): the first window of a launch opens
// the guide when nothing is installed, or every time when 全体設定 asks
// for it. Only one thing is offered by itself per launch, whichever window
// it would come from: the guide, or (a registered model that does not
// load) the existing download wizard.

/// What opens by itself.
enum LaunchOffer: Equatable {
    case none
    /// firstTime: nothing installed (まず試す says まずはここから).
    case guide(firstTime: Bool)

    static let opensGuideKey = "h3c-app.opensGuideAtLaunch"

    /// At the first window of a launch. A still-image model alone is a
    /// setup of its own: nothing is pressed on it.
    nonisolated static func atFirstWindow(videoModels: Int, imageModels: Int, opensGuideAtLaunch: Bool) -> LaunchOffer {
        if videoModels == 0 && imageModels == 0 { return .guide(firstTime: true) }
        return opensGuideAtLaunch ? .guide(firstTime: false) : .none
    }

    /// When a window's engine fails: only a registered video model that
    /// does not load (a disk not connected, a broken file) brings the
    /// download wizard; with none registered, the guide answered already.
    nonisolated static func offersDownloadWizard(videoModels: Int, engineFailed: Bool) -> Bool {
        engineFailed && videoModels > 0
    }
}

/// Once per launch, across windows.
@MainActor
final class LaunchOffers {
    static let shared = LaunchOffers()
    init() {}

    private(set) var decidedFirstWindow = false
    private(set) var offered = false

    /// The first window's offer; .none for every later one, or when
    /// something was offered already.
    func firstWindow(videoModels: Int, imageModels: Int, opensGuideAtLaunch: Bool) -> LaunchOffer {
        guard !decidedFirstWindow else { return .none }
        decidedFirstWindow = true
        guard !offered else { return .none }
        let offer = LaunchOffer.atFirstWindow(videoModels: videoModels, imageModels: imageModels,
                                              opensGuideAtLaunch: opensGuideAtLaunch)
        if offer != .none { offered = true }
        return offer
    }

    func downloadWizard(videoModels: Int, engineFailed: Bool) -> Bool {
        guard !offered, LaunchOffer.offersDownloadWizard(videoModels: videoModels, engineFailed: engineFailed) else { return false }
        offered = true
        return true
    }
}

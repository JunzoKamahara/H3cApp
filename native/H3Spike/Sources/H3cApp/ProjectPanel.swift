import AppKit
import SwiftUI

// プロジェクトの動画と画像 as a panel that stays open: docked at the left
// of its creation window (the default), or floating as a tool window that
// docks again when dragged against that window's left edge. Each creation
// window has its own panel, showing that window's project.

enum ProjectPanelPlacement: String {
    case docked, floating

    private static let key = "h3c-app.projectPanelPlacement"

    /// Where the panel opens: where it was last put, docked at first.
    static var preferred: ProjectPanelPlacement {
        get { UserDefaults.standard.string(forKey: key).flatMap(Self.init(rawValue:)) ?? .docked }
        set { UserDefaults.standard.set(newValue.rawValue, forKey: key) }
    }
}

/// The panel's own buttons: dock or float, fold, close.
struct ProjectPanelControls: View {
    @ObservedObject var viewModel: GenerationViewModel
    let placement: ProjectPanelPlacement

    var body: some View {
        HStack(spacing: 2) {
            switch placement {
            case .docked:
                Button { viewModel.placeProjectPanel(.floating) } label: {
                    Image(systemName: "rectangle.portrait.on.rectangle.portrait")
                }
                .help("ウィンドウから切り離して、別の小さなウィンドウにします")
            case .floating:
                Button { viewModel.placeProjectPanel(.docked) } label: {
                    Image(systemName: "sidebar.left")
                }
                .help("制作画面の左側にドッキングします（このウィンドウを制作画面の左端に寄せてもドッキングします）")
            }
            Button { viewModel.projectPanelCollapsed.toggle() } label: {
                Image(systemName: viewModel.projectPanelCollapsed ? "chevron.down" : "minus")
            }
            .help(viewModel.projectPanelCollapsed ? Text("元の大きさに戻します") : Text("最小化します"))
            Button { viewModel.showingProjectVideos = false } label: {
                Image(systemName: "xmark")
            }
            .help("閉じます")
        }
        .buttonStyle(.borderless)
        .imageScale(.medium)
    }
}

/// The docked panel at the window's left: the list with a handle to widen
/// it, or a narrow strip while it is minimized.
struct DockedProjectPanel: View {
    @ObservedObject var viewModel: GenerationViewModel
    @AppStorage("h3c-app.projectPanelWidth") private var width = 380.0
    @State private var dragStart: Double?

    static let stripWidth = 34.0
    static let widthRange = 300.0 ... 720.0

    var body: some View {
        if viewModel.projectPanelCollapsed {
            VStack(spacing: H3Spacing.md) {
                Button { viewModel.projectPanelCollapsed = false } label: {
                    Image(systemName: "sidebar.left")
                }
                .help("プロジェクトの動画と画像を開きます")
                Image(systemName: "film.stack").foregroundStyle(.secondary)
                Text("\(viewModel.projectVideos.count)").font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                Image(systemName: "photo").foregroundStyle(.secondary)
                Text("\(viewModel.projectImages.count)").font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                Spacer()
                Button { viewModel.showingProjectVideos = false } label: {
                    Image(systemName: "xmark")
                }
                .help("閉じます")
            }
            .buttonStyle(.borderless)
            .padding(.vertical, H3Spacing.md)
            .frame(width: Self.stripWidth)
            .frame(maxHeight: .infinity)
            .background(.regularMaterial)
            .overlay(alignment: .trailing) { Divider() }
        } else {
            ProjectVideosPanel(viewModel: viewModel, placement: .docked)
                .frame(width: width)
                .frame(maxHeight: .infinity)
                .background(.regularMaterial)
                .overlay(alignment: .trailing) { resizeHandle }
        }
    }

    /// The right edge: drag to make the panel wider or narrower.
    private var resizeHandle: some View {
        ZStack {
            Divider()
            Color.clear.frame(width: 8).contentShape(Rectangle())
        }
        .frame(width: 8)
        .onHover { inside in
            if inside { NSCursor.resizeLeftRight.push() } else { NSCursor.pop() }
        }
        .gesture(DragGesture(minimumDistance: 1)
            .onChanged { value in
                let start = dragStart ?? width
                dragStart = start
                width = min(max(start + value.translation.width, Self.widthRange.lowerBound), Self.widthRange.upperBound)
            }
            .onEnded { _ in dragStart = nil })
    }

    /// The room it takes beside the creation area, for the window's minimum width.
    static func occupied(by viewModel: GenerationViewModel, width: Double) -> Double {
        guard viewModel.projectPanel == .docked, viewModel.project != nil else { return 0 }
        return viewModel.projectPanelCollapsed ? stripWidth : width
    }
}

/// Hands the hosting NSWindow of a SwiftUI view to `found`.
struct WindowReader: NSViewRepresentable {
    let found: (NSWindow) -> Void

    final class Probe: NSView {
        var found: ((NSWindow) -> Void)?
        override func viewDidMoveToWindow() {
            super.viewDidMoveToWindow()
            if let window { found?(window) }
        }
    }

    func makeNSView(context: Context) -> Probe {
        let view = Probe()
        view.found = found
        return view
    }

    func updateNSView(_ view: Probe, context: Context) {
        view.found = found
        if let window = view.window { found(window) }
    }
}

/// The floating panel of one creation window: a tool window above the
/// app's windows, kept open while working; folding leaves its header.
@MainActor
final class ProjectPanelWindow: NSObject, NSWindowDelegate {
    private static var panels: [ObjectIdentifier: ProjectPanelWindow] = [:]
    private static let minSize = NSSize(width: 320, height: 200)

    private let panel: NSPanel
    private weak var viewModel: GenerationViewModel?
    private weak var parent: NSWindow?
    /// The height to go back to after being minimized.
    private var expandedHeight: CGFloat?
    private var dockCheck: DispatchWorkItem?
    private var closingByModel = false

    /// Opens, folds or closes the floating panel to match the window's state.
    static func sync(_ viewModel: GenerationViewModel, parent: NSWindow?) {
        let key = ObjectIdentifier(viewModel)
        guard viewModel.projectPanel == .floating, viewModel.project != nil else {
            panels.removeValue(forKey: key)?.close()
            return
        }
        let window = panels[key] ?? {
            let made = ProjectPanelWindow(viewModel: viewModel, parent: parent)
            panels[key] = made
            return made
        }()
        if let parent { window.attach(to: parent) }
        window.panel.orderFront(nil)
        // After SwiftUI has laid the panel out folded or whole.
        let folded = viewModel.projectPanelCollapsed
        DispatchQueue.main.async { window.fold(folded) }
    }

    /// The creation window closed: its panel goes too.
    static func close(_ viewModel: GenerationViewModel) {
        panels.removeValue(forKey: ObjectIdentifier(viewModel))?.close()
    }

    private init(viewModel: GenerationViewModel, parent: NSWindow?) {
        self.viewModel = viewModel
        self.parent = parent
        let size = NSSize(width: 420, height: min(640, (parent?.frame.height ?? 640)))
        panel = NSPanel(contentRect: NSRect(origin: .zero, size: size),
                        styleMask: [.titled, .closable, .resizable, .utilityWindow, .fullSizeContentView],
                        backing: .buffered, defer: false)
        super.init()
        panel.title = String(localized: "プロジェクトの動画と画像")
        panel.titleVisibility = .visible
        // Kept above its own creation window (a child window), not above
        // every app: it stays in sight beside the work while another app
        // is in front, and goes behind other apps' windows with its window.
        panel.isFloatingPanel = false
        panel.hidesOnDeactivate = false
        panel.becomesKeyOnlyIfNeeded = true
        panel.isReleasedWhenClosed = false
        panel.minSize = Self.minSize
        let host = NSHostingView(rootView: ProjectVideosPanel(viewModel: viewModel, placement: .floating))
        // The panel's height is kept here (folding), not fitted to the list.
        host.sizingOptions = []
        panel.contentView = host
        panel.delegate = self
        place()
        if let parent { attach(to: parent) }
    }

    private func attach(to window: NSWindow) {
        if panel.parent !== window {
            panel.parent?.removeChildWindow(panel)
            window.addChildWindow(panel, ordered: .above)
        }
        parent = window
    }

    /// Beside the creation window's left edge when there is room, else
    /// just inside it.
    private func place() {
        guard let parent else {
            panel.center()
            return
        }
        let screen = (parent.screen ?? NSScreen.main)?.visibleFrame ?? parent.frame
        var frame = panel.frame
        frame.size.height = min(frame.height, parent.frame.height)
        frame.origin.y = parent.frame.maxY - frame.height
        frame.origin.x = parent.frame.minX - frame.width - 8
        if frame.minX < screen.minX { frame.origin.x = parent.frame.minX + 24 }
        panel.setFrame(frame, display: false)
    }

    private func fold(_ folded: Bool) {
        var frame = panel.frame
        if folded {
            guard expandedHeight == nil, let viewModel else { return }
            expandedHeight = frame.height
            // The folded panel's own height, measured apart (the panel's
            // hosting view does not size itself), plus the title bar.
            let measure = NSHostingView(rootView: ProjectVideosPanel(viewModel: viewModel, placement: .floating))
            measure.frame.size.width = panel.contentLayoutRect.width
            let header = max(measure.fittingSize.height, 44)
            let height = header + (frame.height - panel.contentLayoutRect.height)
            frame.origin.y += frame.height - height
            frame.size.height = height
            // No taller while folded.
            panel.minSize = NSSize(width: Self.minSize.width, height: height)
            panel.maxSize = NSSize(width: CGFloat.greatestFiniteMagnitude, height: height)
            panel.setFrame(frame, display: true, animate: true)
        } else if let height = expandedHeight {
            expandedHeight = nil
            panel.minSize = Self.minSize
            panel.maxSize = NSSize(width: CGFloat.greatestFiniteMagnitude, height: CGFloat.greatestFiniteMagnitude)
            frame.origin.y -= height - frame.height
            frame.size.height = height
            panel.setFrame(frame, display: true, animate: true)
        }
    }

    private func close() {
        closingByModel = true
        dockCheck?.cancel()
        panel.parent?.removeChildWindow(panel)
        panel.close()
    }

    // MARK: NSWindowDelegate

    func windowWillClose(_ notification: Notification) {
        guard !closingByModel, let viewModel else { return }
        // Closed with its own button: the panel is closed, not moved.
        Self.panels.removeValue(forKey: ObjectIdentifier(viewModel))
        if viewModel.projectPanel == .floating { viewModel.projectPanel = nil }
    }

    /// Being dragged by its title bar (not moved along with its window).
    private var userDragging = false

    func windowWillMove(_ notification: Notification) {
        userDragging = true
    }

    /// Dragged against the creation window's left edge: docks there once
    /// the mouse is let go.
    func windowDidMove(_ notification: Notification) {
        dockCheck?.cancel()
        guard userDragging else { return }
        guard nearParentsLeftEdge else {
            if NSEvent.pressedMouseButtons == 0 { userDragging = false }
            return
        }
        let check = DispatchWorkItem { [weak self] in self?.dockIfLetGo(tries: 40) }
        dockCheck = check
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.15, execute: check)
    }

    private var nearParentsLeftEdge: Bool {
        guard let parent, parent.isVisible else { return false }
        let mine = panel.frame, theirs = parent.frame
        let overlap = min(mine.maxY, theirs.maxY) - max(mine.minY, theirs.minY)
        guard overlap > min(mine.height, theirs.height) / 3 else { return false }
        return abs(mine.maxX - theirs.minX) < 28 || abs(mine.minX - theirs.minX) < 28
    }

    private func dockIfLetGo(tries: Int) {
        guard userDragging, nearParentsLeftEdge else { return }
        if NSEvent.pressedMouseButtons != 0 {
            guard tries > 0 else { return }
            let check = DispatchWorkItem { [weak self] in self?.dockIfLetGo(tries: tries - 1) }
            dockCheck = check
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.15, execute: check)
            return
        }
        userDragging = false
        viewModel?.placeProjectPanel(.docked)
    }
}

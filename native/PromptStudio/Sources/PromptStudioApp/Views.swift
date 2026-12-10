import AppKit
import SharedModels
import StudioCore
import SwiftUI

@main
struct PromptStudioApp: App {
    @StateObject private var model = AppModel()

    init() {
        // Run from `swift run` as a regular app with a window and a menu.
        NSApplication.shared.setActivationPolicy(.regular)
        DispatchQueue.main.async { NSApplication.shared.activate(ignoringOtherApps: true) }
    }

    var body: some Scene {
        WindowGroup("H3cApp Prompt Helper") {
            ContentView().environmentObject(model)
                .frame(minWidth: 900, minHeight: 600)
                .onReceive(NotificationCenter.default.publisher(for: NSApplication.willTerminateNotification)) { _ in
                    model.stopWorker()
                }
        }
        Settings {
            SettingsView().environmentObject(model).frame(width: 640, height: 520)
        }
    }
}

struct ContentView: View {
    @EnvironmentObject var model: AppModel

    var body: some View {
        NavigationSplitView {
            VStack(spacing: 0) {
                Picker("", selection: $model.sidebarMode) {
                    Text("プロンプト").tag(0)
                    Text("クリップの制作プラン").tag(1)
                }.pickerStyle(.segmented).padding(8)
                if model.sidebarMode == 0 {
                    List(selection: $model.selection) {
                        ForEach(model.items) { item in
                            VStack(alignment: .leading, spacing: 2) {
                                Text(item.title.isEmpty ? "無題" : item.title).lineLimit(1)
                                Text(item.original.isEmpty ? "（依頼文なし）" : item.original)
                                    .font(.caption).foregroundStyle(.secondary).lineLimit(1)
                            }
                            .tag(item.id)
                            .contextMenu { Button("ゴミ箱に入れる") { model.delete(item.id) } }
                        }
                    }
                } else {
                    List(selection: $model.clipSelection) {
                        ForEach(model.clipProjects) { project in
                            VStack(alignment: .leading, spacing: 2) {
                                Text(project.title.isEmpty ? "無題" : project.title).lineLimit(1)
                                Text("\(project.clips.count) 本・約 \(String(format: "%.0f", ClipMath.totalSeconds(project.clips))) 秒")
                                    .font(.caption).foregroundStyle(.secondary)
                            }
                            .tag(project.id)
                            .contextMenu { Button("ゴミ箱に入れる") { model.deleteClip(project.id) } }
                        }
                    }
                }
            }
            .toolbar {
                Button {
                    if model.sidebarMode == 0 { model.newItem() } else { model.newClipProject() }
                } label: { Label("新しく作る", systemImage: "plus") }
            }
            .navigationSplitViewColumnWidth(min: 220, ideal: 260)
        } detail: {
            if model.sidebarMode == 1 {
                if let id = model.clipSelection, model.clipProject(id) != nil {
                    ClipProjectEditor(id: id)
                } else {
                    Text("左の「＋」で新しいクリップの制作プランを作ります").foregroundStyle(.secondary)
                }
            } else if let id = model.selection, model.binding(for: id) != nil {
                ItemEditor(id: id)
            } else {
                Text("左の「＋」で新しいプロンプトを作ります").foregroundStyle(.secondary)
            }
        }
        .alert(model.message ?? "", isPresented: Binding(get: { model.message != nil },
                                                          set: { if !$0 { model.message = nil } })) {
            Button("OK") { model.message = nil }
        }
    }
}

struct ItemEditor: View {
    @EnvironmentObject var model: AppModel
    let id: UUID

    private func field<T>(_ keyPath: WritableKeyPath<PromptItem, T>) -> Binding<T> {
        Binding(get: { model.binding(for: id)![keyPath: keyPath] },
                set: { value in
                    guard var item = model.binding(for: id) else { return }
                    item[keyPath: keyPath] = value
                    model.update(item)
                })
    }

    var body: some View {
        let item = model.binding(for: id)!
        let busy = model.busyItem == id
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                if model.readOnly.contains(id) {
                    Label("新しい版のアプリの形式です。表示だけで、保存しません。", systemImage: "lock")
                        .foregroundStyle(.orange)
                }
                TextField("題名", text: field(\.title)).font(.title3)
                HStack {
                    Picker("種類", selection: field(\.kind)) {
                        Text("動画").tag(GenerationKind.video)
                        Text("画像").tag(GenerationKind.image)
                    }.frame(width: 160)
                    if item.kind == .video {
                        Picker("始まり", selection: field(\.mode)) {
                            Text("文章から").tag(VideoMode.t2va)
                            Text("最初の画像から").tag(VideoMode.i2va)
                            Text("最初と最後の画像").tag(VideoMode.fl2va)
                        }.frame(width: 240)
                        Stepper("長さ \(item.seconds) 秒", value: field(\.seconds), in: 3...15)
                    }
                }
                HStack {
                    Picker("レベル", selection: field(\.level)) {
                        Text("原文のまま").tag(EnhanceLevel.original)
                        Text("英訳だけ").tag(EnhanceLevel.translateOnly)
                        Text("Minimal").tag(EnhanceLevel.minimal)
                        Text("Standard").tag(EnhanceLevel.standard)
                        Text("Creative").tag(EnhanceLevel.creative)
                    }.frame(width: 260)
                    Picker("生成のテキストエンコーダ", selection: field(\.targetEncoder)) {
                        ForEach(TargetEncoder.allCases, id: \.self) { Text($0.rawValue).tag($0) }
                    }.frame(width: 340)
                }
                if item.kind == .video && item.level != .original && item.level != .translateOnly {
                    MethodPicker(method: Binding(get: { item.writingMethod }, set: { value in
                        guard var current = model.binding(for: id) else { return }
                        current.method = value
                        model.update(current)
                    }))
                }
                Text("依頼文（原文。拡張しても変わりません）").font(.headline)
                TextEditor(text: field(\.original))
                    .font(.body).frame(minHeight: 70).border(.quaternary)
                HStack {
                    Button(busy ? "書いています…" : "拡張案を作成") { model.enhance(id) }
                        .disabled(busy || model.busyItem != nil || item.original.isEmpty || model.readOnly.contains(id))
                        .keyboardShortcut(.return, modifiers: .command)
                    if busy {
                        ProgressView().controlSize(.small)
                        Text(model.progress).font(.caption).foregroundStyle(.secondary)
                        Button("中止") { model.cancelWriting() }
                    }
                    Spacer()
                    Text("書き手: \(model.writerDescription)").font(.caption).foregroundStyle(.secondary)
                    if model.workerRunning {
                        Button("ローカルの LLM を終了") { model.stopWorker() }
                            .help("メモリを空けます。H3cApp で生成する前に")
                    }
                }
                if !item.candidates.isEmpty {
                    Text("拡張案").font(.headline)
                    ForEach(item.candidates) { candidate in
                        CandidateView(candidate: candidate, accepted: item.accepted?.fromCandidate == candidate.id) {
                            model.accept(candidate, in: id)
                        }
                    }
                }
                AcceptedView(id: id)
            }
            .padding()
        }
    }
}

struct CandidateView: View {
    let candidate: PromptCandidate
    let accepted: Bool
    let accept: () -> Void
    @State private var showRaw = false

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text(candidate.createdAt.formatted(date: .omitted, time: .standard)).font(.caption)
                Text(candidate.level.rawValue).font(.caption).padding(.horizontal, 4)
                    .background(.quaternary, in: RoundedRectangle(cornerRadius: 3))
                if candidate.templateID.hasSuffix("-ryko") {
                    Text(PromptMethod.ryko.label).font(.caption).padding(.horizontal, 4)
                        .background(.quaternary, in: RoundedRectangle(cornerRadius: 3))
                }
                if let writer = candidate.writer {
                    Text("\(writer.model)").font(.caption).foregroundStyle(.secondary)
                }
                if let seconds = candidate.seconds {
                    Text(String(format: "%.1f 秒", seconds)).font(.caption).foregroundStyle(.secondary)
                }
                Spacer()
                if candidate.failedChecks.isEmpty && candidate.isUsable {
                    Label("検査を通過", systemImage: "checkmark.circle").foregroundStyle(.green).font(.caption)
                } else if !candidate.failedChecks.isEmpty {
                    Label(candidate.failedChecks.joined(separator: ", "), systemImage: "exclamationmark.triangle")
                        .foregroundStyle(.orange).font(.caption).lineLimit(2)
                }
                Button(accepted ? "採用中" : "採用") { accept() }
                    .disabled(!candidate.isUsable || accepted)
            }
            if let error = candidate.error { Text(error).foregroundStyle(.red).font(.callout) }
            if let summary = candidate.fields?.summaryJa, !summary.isEmpty {
                Text(summary).font(.callout)
            }
            if let text = candidate.text {
                Text(text).font(.system(.caption, design: .monospaced)).textSelection(.enabled)
                    .padding(6).frame(maxWidth: .infinity, alignment: .leading)
                    .background(.quaternary.opacity(0.4), in: RoundedRectangle(cornerRadius: 4))
            }
            if let raw = candidate.rawReply {
                DisclosureGroup("書き手の返事（そのまま）", isExpanded: $showRaw) {
                    Text(raw).font(.system(.caption2, design: .monospaced)).textSelection(.enabled)
                }.font(.caption)
            }
        }
        .padding(8)
        .overlay(RoundedRectangle(cornerRadius: 6).stroke(accepted ? Color.accentColor : Color.secondary.opacity(0.3)))
    }
}

struct AcceptedView: View {
    @EnvironmentObject var model: AppModel
    let id: UUID

    var body: some View {
        let item = model.binding(for: id)!
        VStack(alignment: .leading, spacing: 8) {
            Text("採用した版（手で直せます）").font(.headline)
            if item.accepted == nil {
                Text("拡張案の「採用」を押すと、ここに入ります。").foregroundStyle(.secondary)
            } else {
                TextEditor(text: Binding(
                    get: { model.binding(for: id)?.accepted?.text ?? "" },
                    set: { text in
                        guard var current = model.binding(for: id), current.accepted != nil else { return }
                        current.accepted!.text = text
                        current.accepted!.editedByUser = true
                        model.update(current)
                    }))
                .font(.system(.body, design: .monospaced)).frame(minHeight: 140).border(.quaternary)
                if item.accepted?.editedByUser == true {
                    Text("手で直しました。").font(.caption).foregroundStyle(.secondary)
                }
                Text("送る版（\(item.targetEncoder.rawValue) 向け）").font(.headline)
                if let note = item.renderNote { Text(note).font(.caption).foregroundStyle(.orange) }
                Text(item.rendered ?? "").font(.system(.caption, design: .monospaced)).textSelection(.enabled)
                    .padding(6).frame(maxWidth: .infinity, alignment: .leading)
                    .background(.quaternary.opacity(0.4), in: RoundedRectangle(cornerRadius: 4))
                HStack {
                    Button("送る版をコピー") { model.copyRendered(id) }
                    Button("JSON を出力…") { model.export(id) }
                    Spacer()
                }
                GenerateView(id: id)
            }
        }
    }
}

/// H2: one generation through H3cApp's API.
struct GenerateView: View {
    @EnvironmentObject var model: AppModel
    let id: UUID
    @State private var confirming = false

    private func profile<T>(_ keyPath: WritableKeyPath<GenerationProfile, T>) -> Binding<T> {
        Binding(get: { model.profile(for: model.binding(for: id)!)[keyPath: keyPath] },
                set: { value in
                    guard var item = model.binding(for: id) else { return }
                    var profile = model.profile(for: item)
                    profile[keyPath: keyPath] = value
                    item.profile = profile
                    model.update(item)
                })
    }

    var body: some View {
        let item = model.binding(for: id)!
        let busy = model.generatingItem == id
        VStack(alignment: .leading, spacing: 8) {
            Divider()
            HStack {
                Text("H3cApp で生成").font(.headline)
                Spacer()
                if let environment = model.h3Environment {
                    Text("動画モデル: \(environment.videoModel?.name ?? "なし")・画像モデル: \(environment.imageModel?.name ?? "なし")")
                        .font(.caption).foregroundStyle(.secondary).lineLimit(1)
                } else {
                    Text(model.h3Problem ?? "未確認").font(.caption).foregroundStyle(.orange).lineLimit(2)
                }
                Button("確かめ直す") { Task { await model.refreshH3() } }
            }
            HStack {
                if item.kind == .video {
                    TextField("大きさ（size_profile）", text: profile(\.sizeProfile)).frame(width: 220)
                    Stepper("ステップ \(model.profile(for: item).steps)", value: profile(\.steps), in: 2...40)
                } else {
                    TextField("画像の大きさ（image_size）", text: profile(\.imageSize)).frame(width: 220)
                }
                Toggle("シードを固定", isOn: Binding(
                    get: { model.profile(for: item).seed != nil },
                    set: { fixed in
                        guard var current = model.binding(for: id) else { return }
                        var profile = model.profile(for: current)
                        profile.seed = fixed ? 20261201 : nil
                        current.profile = profile
                        model.update(current)
                    }))
                if model.profile(for: item).seed != nil {
                    TextField("シード", value: profile(\.seed), format: .number).frame(width: 140)
                }
            }
            let problems = model.sendProblems(item)
            ForEach(problems, id: \.self) { Text("・" + $0).font(.caption).foregroundStyle(.orange) }
            HStack {
                Button(busy ? "生成しています…" : "送る内容を確かめて生成…") { confirming = true }
                    .disabled(busy || model.generatingItem != nil || !problems.isEmpty || item.accepted == nil)
                Button("H3cApp のフォームに入れる") { model.sendToH3Form(model.formBody(item)) }
                    .disabled(busy || item.accepted == nil || item.kind != .video)
                    .help("H3cApp のいま開いているウィンドウのフォームを、この内容に置き換えます。生成は始めません（H3cApp が /api/draft を持つとき）")
                if busy {
                    ProgressView().controlSize(.small)
                    Text(model.generationProgress).font(.caption).foregroundStyle(.secondary)
                    Button("中止") { model.cancelGeneration() }
                }
            }
            .sheet(isPresented: $confirming) {
                VStack(alignment: .leading, spacing: 10) {
                    Text("H3cApp で生成します").font(.headline)
                    Text("H3cApp のウィンドウのプロジェクトを「\(model.projectPath)」に切り替えます（無ければ作ります）。ローカルの LLM は止めて、メモリを空けます。")
                        .font(.callout)
                    Text("送る内容（シードは送るときに決めます。ここでは \(model.profile(for: item).seed.map(String.init) ?? "0（仮）")）")
                        .font(.caption)
                    ScrollView {
                        Text(model.previewBody(item)).font(.system(.caption, design: .monospaced))
                            .textSelection(.enabled).frame(maxWidth: .infinity, alignment: .leading)
                    }.frame(height: 200).border(.quaternary)
                    HStack {
                        Spacer()
                        Button("やめる") { confirming = false }.keyboardShortcut(.cancelAction)
                        Button("生成する") { confirming = false; model.generate(id) }.keyboardShortcut(.defaultAction)
                    }
                }.padding().frame(width: 620)
            }
            ForEach(item.jobs ?? []) { job in
                HStack(alignment: .top) {
                    Text(job.createdAt.formatted(date: .omitted, time: .shortened)).font(.caption)
                    Text(job.state.rawValue).font(.caption)
                        .foregroundStyle(job.state == .completed ? .green : .orange)
                    if let result = job.result {
                        Text(result.file).font(.caption).textSelection(.enabled)
                        if let seconds = result.generationSeconds { Text(String(format: "%.0f 秒", seconds)).font(.caption) }
                        Button("Finder で表示") { model.reveal(result.path) }.font(.caption)
                    } else if let message = job.message {
                        Text(message).font(.caption).foregroundStyle(.secondary)
                    }
                    if job.canReconnect {
                        Button("つなぎ直す") { model.reconnect(job, for: id) }.font(.caption)
                            .disabled(model.generatingItem != nil)
                            .help("H3cApp でこの生成を探して、終わりまで見届けます（送り直しはしません）")
                    }
                }
            }
        }
    }
}

struct SettingsView: View {
    @EnvironmentObject var model: AppModel
    @State private var serverKey = ""

    var body: some View {
        Form {
            Section("書き手（LLM）") {
                Picker("使うもの", selection: $model.writerKind) {
                    ForEach(WriterKind.allCases) { Text($0.label).tag($0) }
                }
                Slider(value: $model.temperature, in: 0...1.2, step: 0.1) {
                    Text("temperature \(model.temperature, specifier: "%.1f")")
                }
            }
            if model.writerKind == .worker {
                Section("ローカル") {
                    TextField("ワーカー（空ならアプリに入っているもの）", text: $model.workerPath)
                    Stepper(model.idleStopMinutes == 0 ? "使わなくなっても終了しない"
                                                       : "\(model.idleStopMinutes) 分使わなければ終了する",
                            value: $model.idleStopMinutes, in: 0...60)
                    Picker("モデル", selection: $model.modelDirectory) {
                        Text("選んでいません").tag("")
                        ForEach(model.sharedModels) { status in
                            Text("\(status.model.label) — \(stateText(status.state))（\(status.source)）")
                                .tag(status.directory.path)
                        }
                    }
                    Text("H3cApp の軽量テキストエンコーダの重みを、読むだけで使います。H3 用の行列は読みません。追加のダウンロードはしません。")
                        .font(.caption).foregroundStyle(.secondary)
                    Text("ほかに探すフォルダ（1 行に 1 つ）").font(.caption)
                    TextEditor(text: $model.extraFolders).frame(height: 48)
                    ForEach(model.sharedModels.filter { !$0.isReady }) { status in
                        HStack {
                            Text("\(status.model.label): \(stateText(status.state))").font(.caption)
                            Button("H3cApp で準備する") { model.showSetupInH3(status.model.id) }.font(.caption)
                        }
                    }
                    Button("探し直す") { Task { await model.refreshModels() } }
                }
            }
            Section("H3cApp") {
                TextField("API のポート", value: $model.h3Port, format: .number)
                TextField("生成先のプロジェクトを置くフォルダ", text: $model.projectDirectory)
                TextField("生成先のプロジェクトの名前", text: $model.projectName)
                Text("H3cApp Prompt Helper はこのプロジェクトだけに生成します。いつものプロジェクトは使いません。").font(.caption).foregroundStyle(.secondary)
            }
            if model.writerKind == .openAI {
                Section("OpenAI 互換のサーバー") {
                    TextField("URL", text: $model.serverURL)
                    TextField("モデル名", text: $model.serverModel)
                    SecureField("鍵（キーチェーンに保存）", text: $serverKey)
                        .onSubmit { Keychain.write(model.serverURL + " " + model.serverModel, serverKey) }
                    Toggle("依頼文をこのサーバーに送ることに同意します", isOn: $model.serverConsent)
                    Text("依頼文と指示はこのサーバーに送られます。").font(.caption).foregroundStyle(.secondary)
                }
            }
        }
        .formStyle(.grouped)
        .padding()
    }

    func stateText(_ state: SharedModelStatus.State) -> String {
        switch state {
        case .missing: return "ありません"
        case .incomplete(let files): return "そろっていません（\(files.count)）"
        case .recordMismatch(let reason): return reason
        case .ready: return "準備済み"
        }
    }
}

/// The way a video prompt or a clip plan is written (PromptMethod).
struct MethodPicker: View {
    @Binding var method: PromptMethod

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            Picker("書き方", selection: $method) {
                ForEach(PromptMethod.allCases, id: \.self) { Text($0.label).tag($0) }
            }.pickerStyle(.segmented).frame(width: 280)
            Text(method == .ryko
                 ? "公式と同じ形のまま、短く書きます。人物は初めに一文で、台詞はショットの頭に、してほしくないことは書きません（Ryko のメモによる）"
                 : "公式の手引きの形のとおりに書きます")
                .font(.caption2).foregroundStyle(.secondary)
        }
    }
}

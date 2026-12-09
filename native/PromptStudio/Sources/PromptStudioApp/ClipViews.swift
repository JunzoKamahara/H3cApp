import SwiftUI
import StudioCore

/// H3: a clip plan (5): the story, the settings, the common prompt, the
/// clips, their length, the storyboard file and the chain through H3cApp.
struct ClipProjectEditor: View {
    @EnvironmentObject var model: AppModel
    let id: UUID
    @State private var confirming = false

    private func field<T>(_ keyPath: WritableKeyPath<ClipProject, T>, staleAll: Bool = false) -> Binding<T> {
        Binding(get: { model.clipProject(id)![keyPath: keyPath] },
                set: { value in
                    guard var project = model.clipProject(id) else { return }
                    project[keyPath: keyPath] = value
                    if staleAll { for index in project.clips.indices { project.clips[index].stale = true } }
                    model.updateClip(project)
                })
    }

    private func clipField<T>(_ clipID: UUID, _ keyPath: WritableKeyPath<ClipSpec, T>) -> Binding<T> {
        Binding(get: { model.clipProject(id)?.clips.first { $0.id == clipID }?[keyPath: keyPath]
                        ?? ClipSpec()[keyPath: keyPath] },
                set: { value in
                    guard var project = model.clipProject(id),
                          let index = project.clips.firstIndex(where: { $0.id == clipID }) else { return }
                    project.clips[index][keyPath: keyPath] = value
                    project.clips[index].stale = true
                    project.markStale(after: index)
                    model.updateClip(project)
                })
    }

    static let commonWarningText = [
        "action_in_common": "共通のプロンプトに動きやカメラの語があります。動きは各クリップに書きます",
        "place_in_common": "共通のプロンプトに場所の語があります。場所は各クリップに書きます",
        "time_in_common": "共通のプロンプトに時刻か天気の語があります。話の途中で変わるなら、各クリップに書きます",
    ]

    /// A character's name or looks; the clips that show them change.
    private func castField(_ memberID: UUID, _ keyPath: WritableKeyPath<ClipCharacter, String>) -> Binding<String> {
        Binding(get: { model.clipProject(id)?.bible.cast.first { $0.id == memberID }?[keyPath: keyPath] ?? "" },
                set: { value in
                    guard var project = model.clipProject(id),
                          let index = project.bible.cast.firstIndex(where: { $0.id == memberID }) else { return }
                    project.bible.cast[index][keyPath: keyPath] = value
                    for clip in project.clips.indices where project.clips[clip].cast.contains(memberID) {
                        project.clips[clip].stale = true
                    }
                    model.updateClip(project)
                })
    }

    private func removeCharacter(_ memberID: UUID) {
        guard var project = model.clipProject(id) else { return }
        project.bible.cast.removeAll { $0.id == memberID }
        for clip in project.clips.indices where project.clips[clip].cast.contains(memberID) {
            project.clips[clip].cast.removeAll { $0 == memberID }
            project.clips[clip].stale = true
        }
        if project.bible.cast.isEmpty { project.commonPrompt = ClipPlanner.assembleCommon(project.bible) }
        model.updateClip(project)
    }

    private func move(_ clipID: UUID, by offset: Int) {
        guard var project = model.clipProject(id), let index = project.clips.firstIndex(where: { $0.id == clipID }) else { return }
        let target = index + offset
        guard project.clips.indices.contains(target) else { return }
        project.clips.swapAt(index, target)
        project.clips[0].connection = .continuation
        for clip in project.clips.indices { project.clips[clip].stale = true }
        model.updateClip(project)
    }

    var body: some View {
        let project = model.clipProject(id)!
        let planning = model.planningProject == id
        let busy = model.generatingItem == id
        ScrollView {
            VStack(alignment: .leading, spacing: 12) {
                TextField("題名", text: field(\.title)).font(.title3)
                Text("ストーリー（原文）").font(.headline)
                TextEditor(text: field(\.story)).frame(minHeight: 70).border(.quaternary)
                HStack {
                    Stepper("目標の長さ \(project.targetSeconds) 秒", value: field(\.targetSeconds), in: 5...90)
                    Button(planning ? "書いています…" : (project.clips.isEmpty ? "プランを作る" : "プランを作り直す")) {
                        model.planClips(id)
                    }
                    .disabled(planning || project.story.isEmpty || model.planningProject != nil || model.busyItem != nil)
                    if planning {
                        ProgressView().controlSize(.small)
                        Text(model.progress).font(.caption).foregroundStyle(.secondary)
                        Button("中止") { model.cancelWriting() }
                    }
                    Spacer()
                    Text("書き手: \(model.writerDescription)").font(.caption).foregroundStyle(.secondary)
                }
                MethodPicker(method: Binding(get: { project.writingMethod }, set: { value in
                    guard var current = model.clipProject(id) else { return }
                    current.method = value
                    model.updateClip(current)
                }))
                if let summary = project.summaryJa, !summary.isEmpty { Text(summary).font(.callout) }
                if let raw = project.lastRawReply {
                    DisclosureGroup("読めなかった返事（そのまま）") {
                        Text(raw).font(.system(.caption2, design: .monospaced)).textSelection(.enabled)
                    }.font(.caption)
                }

                Text("設定").font(.headline)
                Grid(alignment: .leading) {
                    GridRow { Text("画風"); TextField("", text: field(\.bible.style, staleAll: true)) }
                    if !project.bible.characters.isEmpty || project.bible.cast.isEmpty {
                        GridRow {
                            Text("人物（全クリップ）").bold()
                            VStack(alignment: .leading, spacing: 2) {
                                TextField("", text: field(\.bible.characters, staleAll: true))
                                Text(project.bible.cast.isEmpty
                                     ? "以前のプランの形です。どのクリップにも入ります。下の「人物を足す」で一人ずつにすると、出るクリップだけに入ります"
                                     : "どのクリップにも入ります。一人ずつの欄に移すと、出るクリップだけに入ります")
                                    .font(.caption2).foregroundStyle(.secondary)
                            }
                        }
                    }
                    ForEach(project.bible.cast) { member in
                        GridRow {
                            TextField("名前", text: castField(member.id, \.name)).bold().frame(width: 120)
                            HStack {
                                TextField("見た目", text: castField(member.id, \.looks))
                                Button { removeCharacter(member.id) } label: { Image(systemName: "trash") }
                            }
                        }
                    }
                    GridRow {
                        Text("")
                        VStack(alignment: .leading, spacing: 2) {
                            Button("人物を足す") {
                                guard var current = model.clipProject(id) else { return }
                                current.bible.cast.append(ClipCharacter())
                                model.updateClip(current)
                            }.font(.caption)
                            Text("名前はクリップのプロンプトで呼ぶ英語（snowman など）。見た目は、そのクリップに出る人物の分だけ、クリップのプロンプトの前に入ります。ストーリーで指定した特徴（動物の頭、面、色、数など）が残っているか確かめてください")
                                .font(.caption2).foregroundStyle(.secondary)
                        }
                    }
                    GridRow { Text("舞台"); TextField("", text: field(\.bible.setting, staleAll: true)) }
                    GridRow { Text("音"); TextField("", text: field(\.bible.sound, staleAll: true)) }
                }.font(.callout)
                HStack {
                    Text(project.bible.cast.isEmpty ? "共通のプロンプト（どのクリップにも先に入る。画風と人物の見た目だけ）"
                                                    : "共通のプロンプト（どのクリップにも先に入る。画風だけ）").font(.headline)
                    Spacer()
                    Button("設定から組み立て直す") {
                        guard var current = model.clipProject(id) else { return }
                        current.commonPrompt = ClipPlanner.assembleCommon(current.bible)
                        for index in current.clips.indices { current.clips[index].stale = true }
                        model.updateClip(current)
                    }.font(.caption)
                }
                ForEach(ClipPlanner.commonWarnings(project.commonPrompt, setting: project.bible.setting), id: \.self) { warning in
                    Text(Self.commonWarningText[warning] ?? warning).font(.caption).foregroundStyle(.orange)
                }
                TextEditor(text: field(\.commonPrompt, staleAll: true)).frame(minHeight: 60).border(.quaternary)
                    .font(.system(.body, design: .monospaced))

                HStack {
                    Text("クリップ").font(.headline)
                    Spacer()
                    Text(String(format: "合計 %d コマ ≈ %.1f 秒（目標 %d 秒）", ClipMath.totalFrames(project.clips),
                                ClipMath.totalSeconds(project.clips), project.targetSeconds))
                        .font(.caption).foregroundStyle(.secondary)
                    Button("クリップを足す") {
                        guard var current = model.clipProject(id) else { return }
                        current.clips.append(ClipSpec(title: "クリップ \(current.clips.count + 1)"))
                        model.updateClip(current)
                    }
                }
                ForEach(Array(project.clips.enumerated()), id: \.element.id) { index, clip in
                    ClipRow(projectID: id, clip: clip, index: index, cast: project.bible.cast,
                            sentPrompt: project.sentPrompt(for: clip),
                            field: { clipField(clip.id, $0) }, moveUp: { move(clip.id, by: -1) },
                            moveDown: { move(clip.id, by: 1) },
                            remove: {
                                guard var current = model.clipProject(id) else { return }
                                current.clips.removeAll { $0.id == clip.id }
                                if !current.clips.isEmpty { current.clips[0].connection = .continuation }
                                model.updateClip(current)
                            })
                }

                Divider()
                HStack {
                    Text("H3cApp で生成").font(.headline)
                    Spacer()
                    Button("確かめ直す") { Task { await model.refreshH3() } }
                }
                HStack {
                    Picker("生成のテキストエンコーダ", selection: field(\.targetEncoder)) {
                        ForEach(TargetEncoder.allCases, id: \.self) { Text($0.rawValue).tag($0) }
                    }.frame(width: 340)
                    TextField("大きさ", text: Binding(
                        get: { (model.clipProject(id)?.profile ?? .standard).sizeProfile },
                        set: { value in
                            guard var current = model.clipProject(id) else { return }
                            var profile = current.profile ?? .standard
                            profile.sizeProfile = value
                            current.profile = profile
                            model.updateClip(current)
                        })).frame(width: 160)
                    Stepper("ステップ \((project.profile ?? .standard).steps)", value: Binding(
                        get: { (model.clipProject(id)?.profile ?? .standard).steps },
                        set: { value in
                            guard var current = model.clipProject(id) else { return }
                            var profile = current.profile ?? .standard
                            profile.steps = value
                            current.profile = profile
                            model.updateClip(current)
                        }), in: 2...40)
                }
                let problems = model.clipProblems(project)
                ForEach(problems, id: \.self) { Text("・" + $0).font(.caption).foregroundStyle(.orange) }
                HStack {
                    Button("H3cApp のフォームに入れる") { model.sendToH3Form(model.formBody(project)) }
                        .disabled(project.clips.isEmpty || busy)
                        .help("H3cApp のいま開いているウィンドウのフォームを、このカスタムクリップに置き換えます。生成は始めません（H3cApp が /api/draft を持つとき）")
                    Button("ストーリーボードとして書き出す…") { model.exportStoryboard(id) }
                        .help("H3cApp のカスタムクリップの画面で読み込めます（生成は始まりません）")
                        .disabled(project.clips.isEmpty)
                    if project.targetEncoder == .standard {
                        Button(busy ? "生成しています…" : "つなげて生成…") { confirming = true }
                            .disabled(busy || model.generatingItem != nil || !problems.isEmpty)
                    } else {
                        Button(busy ? "生成しています…" : "1 本ずつ別の動画として生成") { model.generateClips(id, independently: true) }
                            .disabled(busy || model.generatingItem != nil || project.clips.isEmpty)
                            .help("軽量のエンコーダはつなげて生成に使えないので、つなぎも続きもない別々の動画になります")
                    }
                    if busy {
                        ProgressView().controlSize(.small)
                        Text(model.generationProgress).font(.caption).foregroundStyle(.secondary)
                        Button("中止") { model.cancelGeneration() }
                    }
                }
                .sheet(isPresented: $confirming) {
                    VStack(alignment: .leading, spacing: 10) {
                        Text("H3cApp でつなげて生成します").font(.headline)
                        Text("H3cApp のウィンドウのプロジェクトを「\(model.projectPath)」に切り替えます。ローカルの LLM は止めます。合計 約 \(String(format: "%.1f", ClipMath.totalSeconds(project.clips))) 秒。")
                            .font(.callout)
                        ScrollView {
                            Text(model.clipPreviewBody(project)).font(.system(.caption, design: .monospaced))
                                .textSelection(.enabled).frame(maxWidth: .infinity, alignment: .leading)
                        }.frame(height: 240).border(.quaternary)
                        HStack {
                            Spacer()
                            Button("やめる") { confirming = false }.keyboardShortcut(.cancelAction)
                            Button("生成する") { confirming = false; model.generateClips(id, independently: false) }
                                .keyboardShortcut(.defaultAction)
                        }
                    }.padding().frame(width: 640)
                }
                ForEach(project.jobs ?? []) { job in
                    HStack(alignment: .top) {
                        Text(job.createdAt.formatted(date: .omitted, time: .shortened)).font(.caption)
                        Text(job.state.rawValue).font(.caption).foregroundStyle(job.state == .completed ? .green : .orange)
                        if let result = job.result {
                            Text(result.file).font(.caption).textSelection(.enabled)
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
            .padding()
        }
    }
}

struct ClipRow: View {
    @EnvironmentObject var model: AppModel
    let projectID: UUID
    let clip: ClipSpec
    let index: Int
    let cast: [ClipCharacter]
    let sentPrompt: String
    let field: (WritableKeyPath<ClipSpec, String>) -> Binding<String>
    let moveUp: () -> Void
    let moveDown: () -> Void
    let remove: () -> Void
    @State private var showSent = false

    init(projectID: UUID, clip: ClipSpec, index: Int, cast: [ClipCharacter], sentPrompt: String,
         field: @escaping (WritableKeyPath<ClipSpec, String>) -> Binding<String>,
         moveUp: @escaping () -> Void, moveDown: @escaping () -> Void, remove: @escaping () -> Void) {
        self.projectID = projectID
        self.clip = clip
        self.index = index
        self.cast = cast
        self.sentPrompt = sentPrompt
        self.field = field
        self.moveUp = moveUp
        self.moveDown = moveDown
        self.remove = remove
    }

    private func update(_ change: (inout ClipSpec) -> Void) {
        guard var project = model.clipProject(projectID),
              let position = project.clips.firstIndex(where: { $0.id == clip.id }) else { return }
        change(&project.clips[position])
        project.clips[position].stale = true
        project.markStale(after: position)
        model.updateClip(project)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("\(index + 1)").font(.headline)
                TextField("題名", text: field(\.title)).frame(width: 200)
                Stepper("\(clip.seconds) 秒", value: Binding(get: { clip.seconds }, set: { value in update { $0.seconds = value } }),
                        in: 3...15).frame(width: 110)
                if index > 0 {
                    Picker("", selection: Binding(get: { clip.connection }, set: { value in update { $0.connection = value } })) {
                        Text("続き").tag(ClipConnection.continuation)
                        Text("カット").tag(ClipConnection.cut)
                    }.pickerStyle(.segmented).frame(width: 130)
                }
                if clip.stale { Text("変更あり").font(.caption2).foregroundStyle(.orange) }
                Spacer()
                Button { moveUp() } label: { Image(systemName: "arrow.up") }.disabled(index == 0)
                Button { moveDown() } label: { Image(systemName: "arrow.down") }
                Button { remove() } label: { Image(systemName: "trash") }
            }
            if index > 0 && clip.connection == .cut {
                HStack {
                    Text("最初の画像:").font(.caption)
                    Text(clip.firstFramePath.map { URL(fileURLWithPath: $0).lastPathComponent } ?? "未解決（選んでください）")
                        .font(.caption).foregroundStyle(clip.firstFramePath == nil ? .orange : .primary)
                    Button("画像を選ぶ…") { model.chooseFirstFrame(projectID, clip: clip.id) }.font(.caption)
                }
            }
            if !cast.isEmpty {
                HStack {
                    Text("出る人物:").font(.caption)
                    ForEach(cast) { member in
                        Toggle(member.name.isEmpty ? "（名前なし）" : member.name, isOn: Binding(
                            get: { clip.cast.contains(member.id) },
                            set: { on in update { spec in
                                spec.cast.removeAll { $0 == member.id }
                                // Kept in the cast's order.
                                if on { spec.cast = cast.map(\.id).filter { spec.cast.contains($0) || $0 == member.id } }
                            } }))
                        .toggleStyle(.checkbox).font(.caption)
                    }
                }
                let unlisted = ClipPlanner.unlisted(cast, in: clip)
                if !unlisted.isEmpty {
                    Text("プロンプトに \(unlisted.map(\.name).joined(separator: "・")) が出てきますが、出る人物に入っていません（見た目が入りません）")
                        .font(.caption).foregroundStyle(.orange)
                }
            }
            TextEditor(text: field(\.prompt)).frame(minHeight: 44).border(.quaternary)
                .font(.system(.callout, design: .monospaced))
            DisclosureGroup(cast.isEmpty ? "H3cApp が読むプロンプト（共通＋このクリップ）"
                                         : "H3cApp が読むプロンプト（共通＋出る人物＋このクリップ）", isExpanded: $showSent) {
                Text(sentPrompt).font(.system(.caption, design: .monospaced)).textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }.font(.caption)
        }
        .padding(8)
        .overlay(RoundedRectangle(cornerRadius: 6).stroke(Color.secondary.opacity(0.3)))
    }
}

# H3cApp　第3段階　Sparkle更新の実装・試験設計

基準は [制作設定ガイドとSparkle更新の仕様 §6–8](CREATION_GUIDE_AND_SPARKLE_SPEC.ja.md) の確定版。作業ブランチは `sparkle-update`（`main@93e78c2` の上に仕様と本書を載せ直したもの。元は `feature/sparkle-appcast-check`）。制作ガイドの実装と独立して進める。

今回実装したのは、配布前に累積セキュリティ情報を検査するコードと、Macの配布検査環境を記録・照合するコードである。次に組み込むSwift側の責務・入力例と、署名したアプリで初めて判定できる合格条件を以下に示す。

## 1　配布時に更新の重要度を確定する

通常の新機能を加えた版でも、利用者が以前のセキュリティ修正をまだ導入していれば、その旨を通知する。たとえばビルド49で修正し、50では機能だけを追加した場合、50の配布データは `severity=normal`、`securityFixedInBuild=49`。48から更新する人にはセキュリティの案内、すでに49の人には通常の案内が出る。以下の番号・版名はすべて独立した試験用データであり、実リリースの修正内容や次のビルド番号を示さない。

| 配布前に検査するもの | 公開を止める例 |
|---|---|
| ビルド番号と重要度 | ビルド番号の重複、符号・小数点・先頭ゼロ・UInt64の上限超過。重要度の欠落・重複・未知値。 |
| 新たなセキュリティ修正 | `security` で修正ビルドが自ビルドと異なる。通常版が自ビルドを新たな修正境界にする。 |
| 後続版への引き継ぎ | 直前に公開した安定版に境界49があり、新しい通常版で境界が消える、48に戻る、根拠なく50に進む。配信一覧から49を取り除いても前回の公開記録で検出する。 |
| 修正の影響説明 | 境界がある項目で、日本語または英語の説明が空・欠落、同一言語が重複。複数の修正をまたぐ人にも説明が通じるかはリリース担当者が確認する。 |
| スキップと公開済み項目 | `sparkle:criticalUpdate` など一版ずつのスキップと衝突する指定。同じビルドの重要度・修正情報・表示版・配布物URL・長さ・署名を変更する再公開。 |

検査コードは [check_appcast.py](../../tools/release/check_appcast.py)。Sparkle名前空間のURIと `h3c` 固定接頭辞の独自要素を読む。前回公開分は、公開時に照合・保存した最終XMLを入力する。編集中のフィードから前回分を作り直すと、境界を消した事故を発見できない。日英の通常リリースノート、配布物の実バイト数・暗号署名・公証は後続の配布検査で確かめる。

```sh
# 初回公開時。初回だけは比較対象となるフィードが存在しない。
python3 tools/release/check_appcast.py candidate.xml --initial

# 2回目以降。末尾の引数は、ある利用者に見える重要度を調べるときだけ指定する。
python3 tools/release/check_appcast.py candidate.xml --previous last-published.xml --installed-build 48
```

終了コード0が合格、1がポリシーまたはファイルのエラー、2が引数エラー。各項目の並び順・表示版の文字列には依存しない。全量の配布物への `enclosure` を持つ安定版フィードが対象。検査成功後のXMLにSparkleのツールで署名し、公開先から取得した内容が署名済みの最終バイト列と一致することを検証する。配布担当者の作業に使うPythonはアプリに同梱しない。

## 2　アプリ内の判定と操作を実装する

| 実装先 | 責務と試験で観測する値 |
|---|---|
| `native/H3Spike/Package.swift`、`H3cApp.swift` | H3cAppターゲットにSparkle 2.10.1を固定。アプリごとに1個の `SPUUpdater` とユーザードライバを保持する。ウィンドウをすべて閉じてもメニューから手動確認できる。 |
| `GeneralSettingsView.swift` とバンドルのInfo.plist | 既定は `SUEnableAutomaticChecks=NO`、`SUAllowsAutomaticUpdates=NO`。全体設定のトグルから本人が変更したときだけ `automaticallyChecksForUpdates` に書く。初回からの起動回数と手動確認が同意を変えないことをU7で観測する。 |
| フィードから表示用の値への変換 | 検証済みの `SUAppcastItem.propertiesDictionary` から重要度・境界・ローカライズ済み説明を取り出す。2.10.1で日英それぞれの実フィードを読み、カスタム要素のキー・値の型・言語選択を記録して変換テストに使う。 |
| 重要度を決めるSwift関数 | 入力はインストール済みと候補のビルド、配布側の重要度、修正境界、説明。候補が新しい場合に、表示レベル、確認の要否、説明文を返す。UIと切り離して既存の `H3cAppTests` から直接呼ぶ。 |
| `SPUUserDriver` の更新画面 | セキュリティと重要度不明の場合だけ、スキップ選択後に二次確認。戻る・Escは元の案内に戻り、コールバックを保留する。確定時は応答を取り出して消費し、一度だけ `.skip`。案内で「あとで」は `.dismiss`。スキップの記憶と手動確認での再提示はSparkleが担う。 |

署名設定は `SURequireSignedFeed=YES`、`SUVerifyUpdateBeforeExtraction=YES`、`SUSignedFeedFailureExpirationInterval=0`。試験版には専用のbundle ID、公開鍵、フィードを使う。全体設定、スキップ履歴、制作物の読み書きは試験用のアカウントまたはVMに隔離する。

### XCTest用の入力と期待値

「再確認あり」は、その版をスキップしようとしたときの動作。通常の更新確認時や「あとで」には挟まない。

| 現在→候補 | 署名検証後のメタデータ | 表示 | スキップ再確認 |
|---|---|---|---|
| 48→49 | security、境界49、日英の説明あり | 重要なセキュリティ更新と影響説明 | あり |
| 48→50 / 49→50 | normal、境界49 | 順にセキュリティ / 通常 | あり / なし |
| 48→50 / 49→50 | important、境界49 | 順にセキュリティ / 重要な修正 | あり / なし |
| 50→51 | normal、修正境界なし、表示版は50と同じ。過去にセキュリティ修正がない独立フィード | 通常の新しいビルド | なし |
| 48→50 | 未知・欠落の重要度、または数値にできない境界・候補を超える境界 | 「更新の重要度を確認できません」 | あり |
| 48→49 | security、境界49、説明だけ欠落 | セキュリティ、汎用の影響案内 | あり |
| 50→50、51→50 | 同じビルド、または過去のビルド | 更新候補なし | 対象外 |

二次確認では、戻る→再度スキップ→確定を続けて操作し、応答の列が最後の `[.skip]` だけになることをテストする。確定のダブルクリック、確認を閉じた直後に元の案内で「あとで」を選ぶ経路も試す。後者の応答は `[.dismiss]`。署名検証に失敗したXMLからは重要度を解釈しない。

## 3　U3・U4を署名したMacアプリで通す

| 試験 | 配布物・操作 | 合格条件 |
|---|---|---|
| U3　修正を一版飛ばす | A=48、B=49（修正）、C=50（通常、境界49）。AでBをスキップして再起動し、自動確認、手動確認、Cの追加後の自動確認を順に行う。別の環境ではBからCを確認する。 | AからBの自動再通知は消え、手動で再表示される。AにはCがセキュリティとして現れ、BにはCが通常として現れる。BとCを同じ表示版にしても結果は同じ。 |
| U4　署名は正しいが意味が不明 | 試験専用フィードで未知重要度・不正な境界を各1件作り、それぞれ正規の試験鍵で署名する。これらは公開前チェッカーの負例にもする。 | チェッカーは公開を止める。アプリで試験フィードを読むと「重要度不明」と再確認を表示し、最終的にスキップできる。説明だけが欠落したセキュリティ版は汎用文言になる。 |
| U4　XML改変／別鍵 | 有効なフィードを署名した後にXML本文を1か所変更する。別の試験では同じ有効な内容を試験アプリと対応しない鍵で署名する。 | フィードの検証が失敗し、更新候補の案内に進まない。いずれもインストール済みビルドとプロジェクトを維持する。 |
| U4　DMGの改変 | 有効な署名済みXMLをそのままにし、配信する試験DMGだけ同じ長さで内容を変える。 | 更新の案内は表示できる。取得した配布物の検証が失敗し、置換・再起動しない。再度、正規の配布物から更新できる。 |

試験フィードは切り替えごとに取得記録を残す。U3は実際にSparkleが選んだ候補ビルド・表示レベル・スキップ応答回数を記録する。U4ではフィード検証と配布物検証のどちらで失敗したか、再起動前後の実ビルド、試験用プロジェクトの再読込結果を記録する。ダウンロードと再起動の成功も署名済みA→Bで一度通してから、異常系を評価する。

## 4　配布検査を実行するMacを固定する

[macos_release_environment.sh](../../tools/release/macos_release_environment.sh) は、macOSの製品版・OSビルド番号・CPUアーキテクチャ・SDK版・有効なXcodeの版とビルド番号を出力する。単体のCommand Line Toolsを選んでいる場合は、そのパッケージの版を記録する。`syspolicy_check` の所在を確認し、実際のツールパスは標準エラーへ記録する。OSビルドも照合対象なので、Xcodeの版が同じでもOS更新を検知できる。

```sh
# 最初の1回。実際に配布に使うmacOS 15以降のMacで採取し、内容をレビューして保管する。
sh tools/release/macos_release_environment.sh --record > reviewed-release-mac.txt

# 各配布検査。ログを残し、環境不一致や検査失敗で処理を止める。
set -e
sh tools/release/macos_release_environment.sh --expect reviewed-release-mac.txt > environment.log 2>&1
xcrun stapler validate "$dmg"
spctl -a -t open -vvv --context context:primary-signature "$dmg"
# $app は最終DMGを読み取り専用マウントし、検査場所へコピーした .app を指す。
codesign --verify --deep --strict --verbose=2 "$app"
xcrun stapler validate "$app"
syspolicy_check distribution "$app"
```

実際の配布Macの版は採取時に決める。環境を更新する際は新旧の記録を比較し、既知の正常な配布物と検査に失敗する試験コピーの両方で結果を確認してから基準を更新する。毎回の自動上書きは照合を無効にする。配布ジョブでは上記各コマンドの標準出力・標準エラー、終了状態、検査対象のビルドとDMGのSHA-256をまとめて保存する。環境の一致は署名・公証・Gatekeeper検査に先立つ条件である。

## 5　実行済みの範囲と引き継ぎ

リポジトリ直下で次を実行できる。必要なのはPython 3の標準ライブラリとPOSIXシェル。環境照合の単体試験はOSコマンドの出力を固定データに置き換える。

```sh
python3 -m unittest discover -s tools/release -p 'test_*.py' -v
```

配布側の14テスト（XMLが10件、検査環境が4件）が通過。`macos_release_environment.sh --record` はmacOS 27.0（26A428）・Xcode 27.2（27B52）のMacでも通った。

### アプリへの組み込み（2026年12月11日、ブランチ `sparkle-update`）

| 実装 | 内容 |
|---|---|
| `Package.swift` | Sparkle 2.10.1を `exact` で固定し、H3cAppターゲットだけにリンク。rpathに `@executable_path/../Frameworks` を加えた。解決版は `Package.resolved`。 |
| `UpdatePolicy.swift` | 表示レベルの判定（§2の表）と、1回の決定に1回だけ応答する `UpdateDecision`。Sparkleに依存しない。 |
| `AppUpdater.swift` | アプリ単位の `SPUUpdater` と `SPUUserDriver`、更新ウィンドウ、「アップデートを確認…」、全体設定の「アップデート」タブ。公開鍵とhttpsのフィードがないビルドは更新器を起動せず、「このビルドではアップデートを確認できません」と表示する。 |
| `Packaging/Info.plist` | `SUFeedURL`、自動確認・自動インストールの無効、署名済みフィードの必須化、展開前の検証、署名失敗後の救済表示なし。 |
| `package_app.sh` | Sparkle.frameworkを `ditto` で同梱し、版・中身・シンボリックリンク・rpathが想定と違えば停止。XPCサービスは同梱しない（非サンドボックスのため使わない）。署名は `Autoupdate`→`Updater.app`→framework→アプリの順で、Team ID・hardened runtime・entitlementsなしを照合。公開鍵は `H3C_SPARKLE_PUBLIC_KEY`、試験用のフィードとbundle IDは `H3C_SPARKLE_FEED_URL`・`H3C_BUNDLE_ID` で入れる。公証するビルドは公開鍵がないか試験用の指定があれば停止する。 |

確かめたこと：
- XCTest `UpdatePolicyTests` 12件が通過。
- ad hoc署名（`H3C_SIGN_IDENTITY=-`）で署名・照合まで通過。
- 公証指定で公開鍵がない場合は停止。
- 試験用bundle IDの未署名ビルドが起動し、日英でメニュー・更新ウィンドウ・全体設定のタブが表示された。全体設定はタブが5つになって幅560では全タブがツールバーの「»」に隠れたため、640に広げた。

ad hoc署名とhardened runtimeを組み合わせると、Team IDがないためSparkle.frameworkを読み込めず起動時に終了した。画面の試験は未署名のビルドで行い、更新の試験（U3・U4・U6）はDeveloper IDで署名した試験用bundle IDのビルドで行う。

### 署名鍵

Sparkleの `generate_keys` で2本作り、秘密鍵はリリース担当のMacのログインキーチェーンに置いた（2026年12月11日）。

| 用途 | キーチェーンのアカウント | 公開鍵（`SUPublicEDKey`） |
|---|---|---|
| 配布 | `dev.kamahara.h3c-app` | `pD+zdbg0EevPjt69Ii1Y3kwyvmtdgJMM3IUxplNsqsc=` |
| 試験（bundle ID `dev.kamahara.h3c-app.updtest`） | `dev.kamahara.h3c-app.updtest` | `orfYeEKpJqy/uxG3PwtJoS6LIZR4NeT5nY01BnFUNDg=` |

### 署名済みA→Bの試験（2026年12月11日）

試験用bundle ID・試験鍵・`http://127.0.0.1:8431` の署名済みフィードで、Developer ID署名（公証なし）のA（0.99.0、ビルド9001）とB（0.99.1、ビルド9002、`security`・境界9002・日英の説明）を作った。Bはzip。フィードは `check_appcast.py --initial` を通してから `sign_update` で署名した。

| 確かめたこと | 結果 |
|---|---|
| 自動確認オフでの起動 | Aは起動時にフィードを取得しない。 |
| 手動確認 | 「重要なセキュリティ更新があります」、日本語の説明（`xml:lang` による選択）、リリースノートを表示。 |
| スキップの二次確認 | 「重要なセキュリティ更新をスキップしますか？」と影響・再表示の方法を表示。「更新の案内に戻る」で元の案内に戻り、スキップは記録されない。 |
| 取得と検証 | 「更新する」でzipを取得し、EdDSA検証と展開を通って「インストールの準備ができました」。 |
| 終了時のインストール | 「あとで」→終了で、同じ場所のアプリがBに置き換わった。Developer ID署名（Team ID `VEHTH38HA5`）は有効、再起動はしない。 |
| Bでの手動確認 | 「お使いのH3cAppは最新です」と「自動確認の設定…」。リンクは全体設定のアップデートタブを開き、自動確認はオフのまま。Sparkleの設定に自動確認の値は書かれていない。 |

未確認：
- 背景で操作したため、二次確認での Esc と既定ボタンの強調。
- 「インストールして再起動」の経路。再起動したアプリは隔離した設定（`CFFIXED_USER_HOME`）を引き継がず実際のApplication Supportを読むため、試験用アカウントかVMで行う。

残りの作業：
- U3（境界をまたぐ累積更新とビルド単位のスキップ）、U4（未知の重要度、XML・DMGの改変、別鍵）、U6（DMG経由と失敗系）、U7、U8
- 作業中の保護（§6.4、第4段階）は2026年12月13日に実装した（結果は仕様書§6.4の後）。本物の更新での再起動までは未確認。
- DMGの配布検査、本番フィードの生成・公開後の照合は2026年12月13日に実装した（`tools/release/README.md`、結果は仕様書§6.6の後）。公証した正規DMGでの合格と、配布鍵の控えの作成（配布担当者）は未了。

### Sparkle 2.10.1のソースで確かめたこと（2026年12月11日）

- 独自名前空間の子要素は、フィードに書いた接頭辞付きの名前（`h3c:severity`）をキーとして `propertiesDictionary` に文字列で入る。名前を正規化するのはSparkle自身の名前空間だけなので、接頭辞 `h3c` の固定は必須。`<item>` 直下の要素だけが読まれる。
- 同じ名前の要素が複数あると、`xml:lang` から `NSBundle preferredLocalizationsFromArray:` で1件だけ選び、残りは捨てる。合わなければ文書順で最初の1件。`h3c:securitySummary` は日英のどちらか1件だけがアプリに届く。
- フィード署名に失敗しても、Sparkleが空にするのは説明・リリースノート関連・`criticalUpdate` だけで、独自要素の値は残る。重要度はSparkleが案内した項目からだけ読み、U4で署名失敗時に案内自体が出ないことを確かめる。
- `SURequireSignedFeed`・`SUSignedFeedFailureExpirationInterval`・`SUVerifyUpdateBeforeExtraction` は2.10.1に存在する。

確認資料　[Sparkleの設定値](https://sparkle-project.org/documentation/customization/) · [更新UIの応答](https://sparkle-project.org/documentation/api-reference/Protocols/SPUUserDriver.html) · [フィードの署名と公開](https://sparkle-project.org/documentation/publishing/) · [Appleによる配布形式別の検査](https://developer.apple.com/forums/thread/130560)

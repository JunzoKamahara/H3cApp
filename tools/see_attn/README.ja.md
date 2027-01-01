# SEE-Attn ヘッド分類の実験準備

H3cApp向けの計画書に添えたオフラインの検証用ツール。Python 3.10以降の標準ライブラリのみを使用する。H3cAppの実行にPythonを追加しない。公式の分類表、重み、実QKV、アプリ、GPUカーネルは含まない。

## 取得前にできること

このフォルダ（`tools/see_attn/`）で実行する。

```bash
python3 -B -m unittest -v test_preflight
python3 -B tile_geometry.py > my_geometry.csv
python3 -B tile_geometry.py --shape 37 15 27 452 > my_864x480.csv
```

引数は潜在時点数F、映像のトークン格子の高さH・幅W、映像開始行Pの順。HとWは各画素数を32で割った値で、どちらも3の倍数に限定する。Pは生成ごとの実値に置き換える。出力のTは時間型、Sは空間型。時間型は層2〜49まで各1行、空間型は共通1行。`geometry.csv` は引数なしの実行結果で、4形状×49行。各行は仮想1ヘッドに対する全タイル対を数える。タイルに窓内の組が1組以上あるとき、半数以上あるときの個別計算率を示す。どちらも保護を含む。実際のGPU速度、ヘッド表に基づく加重平均、動的Sol判定の結果は含まない。

## 取得許諾後の実表

[公式配布元](https://huggingface.co/yunfengWu/See-Attn/tree/main)で利用条件を確認し、アクセス承認済みの環境で用意した2ファイルを同じフォルダに置く。取得する場合は別途Hugging Face CLIを使える。

```bash
hf download yunfengWu/See-Attn h3_head_groups.json SHA256SUMS \
  --revision 558a00586f0ff1c800bf2176ccff7c61131b7570 \
  --local-dir ./see-input
python3 -B prepare_groups.py ./see-input ./private-tables
```

出力先は新規ディレクトリとする。照合値は[上流のweights.py](https://github.com/WillWu111/See-Attn/blob/6d1a3092f6046237a47ffa933db2cc1c6aad207f/see_attn/weights.py#L15-L36)にある。SHA256SUMSにJSONの行があるかは要確認。照合できない場合はチェックを外さず、配布版、元のバイト列と発行者の情報を再確認する。プログラムはネットワークを使用しない。

- groups.u8 と shuffle_*.u8 は元の層番号×56＋head、時間1・空間0。後者は各層内の個数を維持した乱択対照。
- groups_T05_S10.f32le は時間0.5・空間1.0、T10_S05はその逆。shuffleにも同じ対を出す。uniform05、uniform075、uniform10は一律値。
- 各τ表はlittle endian float32、step→元のlayer→headの順に2×50×56、22,400バイト。2ステップの値は同じ。先頭2層を無視するのは呼び出し側の役割。
- meta.json は出所と照合値、層別の時間型の個数。これらは新規の実験用形式で、現行のアプリに直接読み込む機能はない。配布物や公開リポジトリには入れない。

テストの分類データは合成したもので公式ファイルの代用にはならない。認証、規約同意、ユーザー情報の送信、モデルのダウンロードはスクリプトでは行わない。

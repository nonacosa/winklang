# WinkLang v2.0.0

Apache-2.0 · 34 KB〜113 MiB のローカル CPU モデル · JS 0.02 ms / ONNX 0.89〜12.1 ms · クラウド API 不要 · PyTorch 不要

[English](README.md) | [简体中文](README.zh-CN.md) | 日本語 | [オンライン試用（インストール不要）](https://nonacosa.github.io/winklang/) | [Release v2.0.0 重みファイル](https://github.com/nonacosa/winklang/releases/tag/v2.0.0) | [商用ライセンス監査](COMPLIANCE.md)

WinkLang は、英語リーディング支援・字幕ツール・多言語フレーズ検索・発音採点のために作ったローカル CPU 向け軽量モデル群です。GPU も PyTorch も外部 API も使わず、ノート PC、ブラウザ拡張機能、一般的な x86_64 サーバーでそのまま動きます。

![WinkLang v2.0.0 概要と実測 CPU ベンチマーク](assets/winklang-overview.png)

## 各モデルの役割と具体例

v2.0.0 では用途別に 5 種類のモデルを提供しています。

### 1. WinkDOM（`34.2 KB` JSON、リポジトリ同梱）
ページ本文を読む前に、ナビゲーション、Cookie バナー、サイドバー、`<pre>`/`<code>` ブロックを除外します。
- **具体例**：`<article><p>Maya moved to Lisbon for good.</p></article>` は本文として残し、`<div class="cookie-banner"><button>Accept All</button></div>` はノイズとして捨てます。
- **実測スコア**：HTML 384 件の評価で Macro-F1 `0.8880`。

### 2. WinkSense-v4（`220.7 KB` JSON、リポジトリ同梱）
純粋な JavaScript / NumPy で動く TF-IDF + INT8 線形フィルタです。ブラウザ内で 20 マイクロ秒で判定し、明らかな文字通り表現や定番略語をニューラルモデル起動前に振り分けます。
- **具体例**：レビュー文中の `"LGTM"` を `TECH_ABBREV` と即判定し、`"raised $40k for good causes"` は文字通り表現としてポップアップを止めます。
- **実測スコア**：200 文ブラインド評価で Macro-F1 `0.8410`、難問 31 ペアで `30/31`（唯一ミスした文字通りの `"slapped a mosquito"` は次段の Ettin が正しく処理します）。

### 3. Ettin-17M / 32M / 68M v8 INT4（`10.5` / `19.9` / `43.2 MiB` ONNX）
文全体の文脈を読み、解説すべきイディオム・スラング・開発略語と、スルーすべき文字通りの英語・ソースコード・他言語を見分けます。3 サイズすべて難問ペア **`31/31` 全問正解**、コード `16/16` 誤反応ゼロ、フランス語 `14/14` 誤反応ゼロです。

| 表現 | ポップアップで解説する | 静かにスルーする |
| --- | --- | --- |
| `for good` | *"Maya moved to Lisbon **for good**."*（イディオム：永久に） | *"Raised $40k **for good** causes."*（文字通り：公益のために） |
| `slapped` | *"The live brass arrangement absolutely **slapped**."*（スラング：最高だった） | *"Owen **slapped** a mosquito on his arm."*（文字通り：蚊を叩いた） |
| `LGTM` | *"Left two tiny nits, otherwise **LGTM**."*（レビュー略語） | `const lgtm = reviews.every(r => r.state === 'APPROVED');`（コード変数） |
| `pour de bon` | *(英語以外の文では英語カードを出さない)* | *"Claire a ferme son atelier **pour de bon**."*（フランス語） |

端末に合わせてサイズを選べます。
- **Ettin-17M v8 INT4（`10.46 MiB`、リポジトリ同梱）**：Macro-F1 `0.9471`、`31/31`。ブラウザ拡張機能やノート PC 向け。
- **Ettin-32M v8 INT4（`19.86 MiB`、Release `v2.0.0`）**：Macro-F1 `0.9520`、`31/31`、紛らわしい文字通り表現 `26/26`。デスクトップアプリ・エッジ向け。
- **Ettin-68M v8 INT4（`43.21 MiB`、Release `v2.0.0`）**：Macro-F1 `0.9703`、`31/31`、文字通り `26/26`、技術略語 `44/44`、コード `16/16`、仏語 `14/14`。CPU バックエンド向け。

### 4. WinkIntent v5（`112.9 MiB` INT8 ONNX、Release `v2.0.0`）
5 言語（簡体字・繁体字・日本語・スペイン語・英語）の口語意図検索エンコーダです。`BAAI/bge-m3` から `intfloat/multilingual-e5-small` へ蒸留し、384 次元の L2 正規化ベクトルを出力します。
- **具体例**：`"query: あまり真に受けないで聞いておいて"`（日本語）、`"query: 别太当真，听听就好"`（中国語）、`"query: tómatelo con calma"`（スペイン語）から、自然な英語表現 `"take it with a grain of salt"` を検索できます。
- **ブラインド評価**：
  - 128 件のクエリマスク辞書パック（中・日）：**MRR `0.7901`**（Top-1 `72.7%`、Top-5 `86.7%`、中国語 `0.8234`、日本語 `0.7080`／元の E5-small ゼロショットは `0.5764`）。
  - 200 件のスペイン語から英語表現への純粋クロスリンガル検索：**MRR `0.5415`**（Top-5 `66.0%`／元の E5-small ゼロショットは `0.2327`）。

### 5. WinkPronounce v3（`511.4 KB` ONNX 採点ヘッド、リポジトリ同梱）
商用利用可能な音素モデル `anyspeech/zipa-small-crctc-500k`（`CC-BY-4.0`）の 96 次元音響・韻律特徴量から、発音の 5 指標（正確さ・流暢さ・プロソディ・完全性・総合、0〜10 点）を予測します。
- **具体例**：学習者の発話から ZIPA が音素確率と時間特徴を抽出し（Apple M6 4 スレッド INT8 CPU で中央値 `22.3 ms`）、`head_d_pronunciation_v3.onnx` が `0.014 ms` で 5 スコアを返します。
- **SpeechOcean762 テスト評価（非母語話者 2,500 発話）**：
  - **総合**：Pearson `r = 0.7637`、Spearman `rho = 0.7321`、MAE `0.74`（v1 の `rho = 0.6827` / MAE `0.88` から改善）。
  - **正確さ**：`r = 0.7442` / `rho = 0.7046` · **流暢さ**：`r = 0.7904` / `rho = 0.7747` · **プロソディ**：`r = 0.7794` / `rho = 0.7628`。

## 実測 CPU ベンチマークと環境別ガイド

以下の速度はすべて **`batch = 1`** で実機計測した値です（生データは [benchmarks/cpu_benchmarks.json](benchmarks/cpu_benchmarks.json)）。
- **ノート PC CPU**：`Apple M6`（12 コア：2 Super + 4 Performance + 6 Efficiency、ARM64）、ONNX Runtime `1.32.0`（`CPUExecutionProvider`）、Node.js `v26.13.0`、Python `3.12.14`。
- **サーバー CPU**：`Intel Xeon E3-1270 v6 @ 3.80GHz`（4 コア 8 スレッド、x86_64 Kaby Lake、AVX-512 なし）、ONNX Runtime `1.21.0`（`CPUExecutionProvider`）、Node.js `v20.19.5`、Python `3.11.18`。

| モデル | サイズ | 検証済み精度 | 入力条件（`batch=1`） | Apple M6 `1T` p50 / p95 | Apple M6 `4T` p50 / p95 | Xeon E3-1270 v6 `1T` p50 / p95 | Xeon E3-1270 v6 `4T` p50 / p95 | 推奨用途 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **WinkDOM** (`winkdom_45kb.json`) | `34.2 KB` | `0.8880` F1（HTML 384 件） | HTML 4 件（平均 196 文字） | `0.0045 / 0.0072 ms` (JS)<br>`0.014 / 0.019 ms` (Py) | - | `0.019 / 0.037 ms` (JS)<br>`0.062 / 0.089 ms` (Py) | - | ブラウザ本文抽出 |
| **WinkSense-v4** (`winksense_230kb.json`) | `220.7 KB` | `0.8410` F1 · `30/31` | 200 文（平均 18.6 語） | `0.020 / 0.026 ms` (JS)<br>`0.043 / 0.052 ms` (Py) | - | `0.043 / 0.068 ms` (JS)<br>`0.161 / 0.202 ms` (Py) | - | ブラウザ高速一次判定 |
| **Ettin-17M v8 INT4** (`ettin_17m_int4.onnx`) | `10.46 MiB` | `0.9471` F1 · `31/31` | 200 文（21〜42 tok、p50 `27`） | `1.11 / 1.31 ms` | `0.89 / 1.13 ms` | `4.28 / 6.09 ms` | `2.22 / 3.33 ms` | 拡張機能 WASM / PC |
| **Ettin-32M v8 INT4** (Release `v2.0.0`) | `19.86 MiB` | `0.9520` F1 · `31/31` | 200 文（21〜42 tok、p50 `27`） | `2.39 / 2.99 ms` | `1.92 / 2.49 ms` | `11.60 / 15.40 ms` | `4.70 / 7.37 ms` | デスクトップ / エッジ |
| **Ettin-68M v8 INT4** (Release `v2.0.0`) | `43.21 MiB` | `0.9703` F1 · `31/31` | 200 文（21〜42 tok、p50 `27`） | `10.49 / 13.34 ms` | `9.61 / 12.02 ms` | `31.69 / 42.84 ms` | `12.10 / 15.10 ms` | CPU サーバー主力 |
| **WinkIntent v5 INT8** (Release `v2.0.0`) | `112.89 MiB` | `0.7901` MRR（`ja 0.708`, `es 0.542`） | 5 言語クエリ（p50 `13` tok）<br>固定 `24` tok / `32` tok | `1.53 / 2.06 ms`<br>`2.57 ms` / `3.21 ms` | `1.04 / 1.31 ms`<br>`1.58 ms` / `1.94 ms` | `6.01 / 7.56 ms`<br>`9.49 ms` / `12.17 ms` | `3.12 / 4.36 ms`<br>`4.37 ms` / `5.56 ms` | 検索 API / ローカル索引 |
| **WinkPronounce v3** (`head_d_pronunciation_v3.onnx`) | `511.4 KB` | 総合 `r=0.7637`, `rho=0.7321` | `float32[1, 96]`（採点ヘッド単体） | `0.014 / 0.014 ms` | `0.011 / 0.014 ms` | `0.033 / 0.047 ms` | `0.043 / 0.057 ms` | 端末・CPU API（`1T`） |

補足事項：
1. **音声採点の合計時間**：`WinkPronounce v3` ヘッド自体は `0.014 ms`（M6）／`0.033 ms`（Xeon）です。前段の `anyspeech/zipa-small-crctc-500k` INT8 音響エンコーダは Apple M6 4 スレッド CPU で中央値 **`22.3 ms`**（`mean_rtf = 0.0067`）です。511 KB の小さなネットワークなので `1T` 実行が最速です。
2. **トークナイザのオーバーヘッド**：上の ONNX 時間は `session.run` 単体です。Python の `tokenizers` 処理を含めても Apple M6 で `+0.025〜0.035 ms` 程度です（`Ettin-17M` 1T 合計 p50 `1.13 ms`）。
3. **ARM64 と x86_64 の微小差**：`Ettin-17M v8 INT4` は x86_64 ORT 1.21.0 で `0.9471` Macro-F1（`31/31`）、Apple M6 ARM64 ORT 1.32.0 では INT4 演算の丸め差により 1 文だけ境界が動き `0.9469`（正解率 `0.9450`・難問 `31/31` は同一）です。
4. **30B モデルとの比較**：同一の 200 文ブラインド評価（`demo/holdout_200.jsonl`）で、`Qwen3-30B-A3B-FP8`（`31.2 GB`）ゼロショットは `0.8476`（コード `7/16`、仏語 `10/14`）、30B ラベルの盲目蒸留 17M は `0.7901`（コード `1/16`）でした。対照データで直接学習した `Ettin-17M` は `0.9471`、`Ettin-68M` は `0.9703` を記録しています。

### 運用構成の目安
- **Chrome MV3 / Safari 拡張機能**：`WinkDOM`（`34 KB`）+ `WinkSense-v4`（`221 KB`）を純粋 JS で常時実行（合計約 `0.025 ms`）し、確信度が低い文だけ OPFS キャッシュの `Ettin-17M v8 INT4`（`10.5 MiB`）に渡します。
- **デスクトップ / エッジ端末**：`Ettin-17M`（M6 4T `0.89 ms`）または文字通り表現 `26/26` の `Ettin-32M`（M6 4T `1.92 ms`）。
- **GPU なしの 4 コア VPS（Xeon E3-1270 v6 など）**：文脈判定に `Ettin-68M` 4T（`12.1 ms` p50、約 81 req/s）、5 言語検索に `WinkIntent v5` 4T（`3.1〜4.4 ms` p50、215〜304 queries/s）をそのまま載せられます。

## クイックスタート

### 1. 同梱モデルを Python で動かす（PyTorch 不要）

```bash
pip install -r requirements.txt

# 3 段階ローカルデモ（WinkDOM -> WinkSense-v4 -> Ettin-17M v8）
python3 demo/run_demo.py

# 200 文ブラインド評価と CPU 速度をローカルで再現
python3 demo/run_demo.py --benchmark

# 任意の英語表現と文をテスト（Apple M6 で約 1.1 ms）
python3 demo/run_demo.py \
  --span "take it with a grain of salt" \
  --sentence "I would take that hardware leak with a grain of salt until real benchmarks drop."
```

### 2. ブラウザ / Node.js で `WinkSense-v4` を動かす

`models/winkdom_45kb.json` と `models/winksense_230kb.json` は純粋な JSON なので、WASM や ML ランタイムなしで読み込めます。

```js
const model = await fetch('models/winksense_230kb.json').then(r => r.json());
// 起動時に 1 回だけ逆量子化: w[c][i] = model.weights_int8[c][i] * model.scales[c]
// `Span: ${span} | Context: ${sentence}` の word(1..2) と char_wb(3..5) の L2 正規化 TF-IDF を計算し、
// w[c] との内積 + model.bias[c] の最大クラスを返します。
```

### 3. Release `v2.0.0` から大容量モデルを取得して SHA-256 検証する

`Ettin-32M`、`Ettin-68M`、`WinkIntent v5` は git clone を軽く保つため [GitHub Release `v2.0.0`](https://github.com/nonacosa/winklang/releases/tag/v2.0.0) に配置しています。

```bash
RELEASE="https://github.com/nonacosa/winklang/releases/download/v2.0.0"

# Ettin-68M v8 INT4 (43.2 MiB) を取得してそのままベンチマーク実行
curl -LO "$RELEASE/ettin_68m_v8_int4.onnx"
python3 demo/run_demo.py --benchmark --model ettin_68m_v8_int4.onnx --threads 4

# WinkIntent v5 INT8 (112.9 MiB) とトークナイザ (3.8 MiB) を取得
curl -LO "$RELEASE/winkintent_v5_small_int8.onnx"
curl -LO "$RELEASE/winkintent_v5_tokenizer.tar.gz"
mkdir -p winkintent_tokenizer && tar -xzf winkintent_v5_tokenizer.tar.gz -C winkintent_tokenizer

# SHA-256 チェックサム検証
shasum -a 256 -c benchmarks/SHA256SUMS.txt --ignore-missing
```

**WinkIntent v5** と **WinkPronounce v3** の最小 Python コード：

```python
import numpy as np, onnxruntime as ort
from tokenizers import Tokenizer

# 1) WinkIntent v5 (384 次元の L2 正規化ベクトル)
tok = Tokenizer.from_file("winkintent_tokenizer/tokenizer.json")
sess_b = ort.InferenceSession("winkintent_v5_small_int8.onnx", providers=["CPUExecutionProvider"])
enc = tok.encode("query: あまり真に受けないで聞いておいて")
emb = sess_b.run(None, {
    "input_ids": np.asarray([enc.ids], dtype=np.int64),
    "attention_mask": np.asarray([enc.attention_mask], dtype=np.int64),
})[0][0]

# 2) WinkPronounce v3 (同梱 511.4 KB 採点ヘッド)
sess_d = ort.InferenceSession("models/head_d_pronunciation_v3.onnx", providers=["CPUExecutionProvider"])
scores = sess_d.run(None, {"features": np.zeros((1, 96), dtype=np.float32)})[0][0]
# [accuracy, fluency, prosody, completeness, total]
```

## ライセンスと商用利用の安全性

本リポジトリとすべての WinkLang 重みは **Apache-2.0** で公開しています（[LICENSE](LICENSE)、[NOTICE](NOTICE)）。採用している上流モデルと依存ライブラリは商用利用可能なものだけです。
- **Apache-2.0**：WinkLang 本体、`WinkDOM`、`WinkSense-v4`、`WinkPronounce v3`、`tokenizers`、`sherpa-onnx`
- **MIT**：`jhu-clsp/ettin-encoder-{17m,32m,68m}`、`intfloat/multilingual-e5-small`、`BAAI/bge-m3`（オフライン蒸留教師のみ）、`onnxruntime` / `onnxruntime-web`
- **BSD-3-Clause**：`numpy`
- **CC-BY-4.0（クレジット表記が必要）**：任意併用の音響エンコーダ `anyspeech/zipa-small-crctc-500k` および評価データ `mispeech/speechocean762`
- **明示的に除外**：`AGPL-3.0`（`OpenPronounce/wav2vec2-base-phones-en`）および非商用の `CC-BY-NC-SA-4.0`（ZIPA `-ns-` 派生重み）は一切含めていません。詳細は [COMPLIANCE.md](COMPLIANCE.md) をご覧ください。

WinkLang は英語学習プラットフォーム **[WinkLingo](https://winklingo.com)** からオープンコア化したローカル言語エンジンです（[1,574 本の映画発話速度調査](https://winklingo.com/en/data/movie-speaking-speed-study)も公開しています）。

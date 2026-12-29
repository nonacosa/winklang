# WinkLang

Apache-2.0 · 約 10.5 MB のローカル ONNX モデル · CPU 単スレッド約 1.1 ms · クラウド API 不要 · PyTorch 不要

[English](README.md) | [简体中文](README.zh-CN.md) | 日本語 | [オンライン試用（インストール不要）](https://nonacosa.github.io/winklang/) | [商用ライセンス監査](COMPLIANCE.md)

WinkLang は、手元の PC やブラウザ拡張機能の中で約 1.1 ミリ秒で動く 10.5 MB の軽量モデルです。英語リーディング支援や字幕ツールのために、**目の前の英語表現が「ポップアップで解説すべきイディオム・スラング・略語」なのか、それとも「そのまま静かにスルーすべき文字通りの英語・ソースコード・他言語」なのか**を判定します。

![WinkLang の 3 段階ローカル処理とベンチマーク概要](assets/winklang-overview.png)

## 2 秒でわかる 4 つの具体例

同じ単語でも、文脈によって正反対の振る舞いをします。

| 表現 | ポップアップで解説する | 静かにスルーする（表示しない） |
| --- | --- | --- |
| `for good` | *"Maya moved to Lisbon **for good**."*（イディオム：永久に） | *"Raised $40k **for good** causes."*（文字通り：良い目的のために） |
| `slapped` | *"The live brass arrangement absolutely **slapped**."*（スラング：最高だった） | *"Owen **slapped** a mosquito on his arm."*（文字通り：蚊を叩いた） |
| `LGTM` | *"Left two tiny nits, otherwise **LGTM**."*（レビュー略語） | `const lgtm = reviews.every(r => r.state === 'APPROVED');`（コード変数） |
| `pour de bon` | *(英語以外の文では英語ポップアップを出さない)* | *"Claire a ferme son atelier **pour de bon**."*（フランス語） |

## 3 段階のローカル処理

すべて端末内の CPU またはブラウザで完結し、外部 API は呼びません。

1. **WinkDOM（34 KB / 0.035 ms）**：メニュー、サイドバー、Cookie バナー、`<pre>`/`<code>` ブロックを先に除外して本文だけを残します。
2. **WinkSense（213 KB / 0.06 ms）**：軽量の線形フィルタで、明らかに解説不要なケースを素早く振り分けます。
3. **Ettin-17M（10.5 MB / 1.1 ms）**：文全体の文脈を読み、イディオム・スラング・技術略語と、文字通りの表現・ソースコード・他言語を見分けます。

## 30 秒でローカル実行する

まずはブラウザで動きを見たい場合は、[オフライン HTML プレイグラウンド](https://nonacosa.github.io/winklang/)から 31 件の難問ペアをすべて確認できます。

手元の CPU で実モデルを動かすには、軽量パッケージ 3 つ（`onnxruntime`、`tokenizers`、`numpy`）を入れるだけです。PyTorch も GPU も API キーも不要です。

```bash
pip install -r requirements.txt

# 1. 3 段階のローカル実行デモ（本文フィルタ -> 高速振り分け -> 10.5 MB 文脈判定）
python3 demo/run_demo.py

# 2. 200 文ブラインド評価のスコアと CPU 速度を手元で再現
python3 demo/run_demo.py --benchmark

# 3. 任意の英語表現と文を約 1.1 ms でテスト
python3 demo/run_demo.py \
  --span "take it with a grain of salt" \
  --sentence "I would take that benchmark leak with a grain of salt until the code drops."
```

## 実測ベンチマーク（200 文ブラインド評価）

小型モデルを作るとき、「30B クラスの LLM で自動ラベル付けして、そのまま蒸留すれば精度が出る」と考えがちです。学習データと一切重複しない 200 文のブラインド評価セット（`demo/holdout_200.jsonl`：難問ミニマルペア 31 件、紛らわしい文字通り表現 26 件、ソースコード 16 件、フランス語 14 件を含む）で試したところ、結果は逆でした。

- **30B ゼロショット（`Qwen3-30B-A3B-FP8` / 31.2 GB）** の Macro-F1 は `0.8476` でした。文字通りの英文ペア（`26/26`）には強い一方、`const lgtm = ...` のようなコード（`7/16`）やフランス語（`10/14`）で誤反応が目立ちました。
- **30B のラベルをそのまま 17M モデルへ盲目的に蒸留（10.3 MB）** すると、Macro-F1 は `0.7901`（難問ペア `25/31`）まで落ち込み、コードの誤検出回避は `1/16` まで崩れました。
- **同じ 17M モデルを厳選した対照ペア（文字通り・コード・他言語の負例を含む）で直接学習した同梱モデル（10.5 MB）** は、単スレッド CPU `1.1 ms` で Macro-F1 **`0.9455`** を達成しました（30B 比 `+9.79`、盲目蒸留比 `+15.54`）。難問ペア `30/31`、紛らわしい文字通り表現 `25/26`、コード `16/16` 誤反応ゼロ、フランス語 `14/14` 誤反応ゼロです。

| モデル | サイズ | 200 文 Macro-F1 | 難問 31 ペア | 文字通り (`26`) | コード (`16`) / 仏語 (`14`) | CPU 速度（1 スレッド） |
| --- | --- | --- | --- | --- | --- | --- |
| **Ettin-17M 4-bit ONNX（同梱）** | **10.5 MB** | **0.9455** | **30 / 31** | **25 / 26** | **16/16 · 14/14** | **1.1 ms** |
| Qwen3-30B-A3B-FP8（ゼロショット） | 31.2 GB | 0.8476 | 28 / 31 | 26 / 26 | 7/16 · 10/14 | クラウド A100 |
| 30B ラベル盲目蒸留 17M | 10.3 MB | 0.7901 | 25 / 31 | 18 / 26 | 1/16 · 12/14 | 1.15 ms |
| **WinkSense 高速フィルタ（同梱）** | **213 KB** | 0.8326 | 29 / 31 | 21 / 26 | 14/16 · 14/14 | **0.06 ms** |
| **WinkDOM 本文フィルタ（同梱）** | **34 KB** | 0.8880（HTML 384 件） | — | — | — | **0.035 ms** |

正直に 2 点補足しておきます。

1. **残る 1 件のミス（30/31）**：ラーメンのレビュー文中の `no cap` を、スラングではなくイディオム側へ分類しています。解説ポップアップ自体は正しく出るため実用上の誤動作は小さく、プレイグラウンド上でも隠さず公開しています。
2. **10.5 MB まで小さくできた理由**：元の 17M モデルは埋め込みテーブルだけで全体の 76%（FP32 で `51.5 MB`）を占めます。単純なテンソル単位の 8-bit 量子化では F1 が `0.8685` まで落ちますが、ブロック単位の 4-bit 量子化により `64.5 MB` から 6.2 分の 1 の `10.5 MB` へ圧縮しつつ精度を保ちました。

### 同梱の発音スコア較正ファイル（任意）

リポジトリには `models/zipa_gop_calibration_v1.json`（`4.2 KB`）も同梱しています。商用利用可能な音素モデル `anyspeech/zipa-small-crctc-500k`（`CC-BY-4.0` / `67.4 MB`）と組み合わせて SpeechOcean762 で評価したところ、人間評価の総合スコアとの **Spearman 相関 `0.6827`**（`MAE 0.88`）、CPU 推論 **`22.3 ms`** を記録しています。

## リポジトリ構成

- `models/`：同梱 ONNX 重み（`ettin_17m_int4.onnx` 10.5 MB）、トークナイザ、`winkdom_45kb.json`、`winksense_230kb.json`、`zipa_gop_calibration_v1.json`
- `demo/run_demo.py`：ローカル CPU デモおよび 200 文ベンチマーク再現スクリプト
- `demo/holdout_200.jsonl`：上記すべての数値に用いた 200 文ブラインド評価データ
- `docs/index.html`：GitHub Pages 公開用のオフライン対話プレイグラウンド
- `COMPLIANCE.md`・`NOTICE`：依存ライブラリおよび上流モデルの商用ライセンス監査記録

## ライセンスと開発元

本リポジトリは **Apache-2.0** で公開されています（[LICENSE](LICENSE) / [NOTICE](NOTICE)）。同梱の重みと推奨構成はすべて商用利用可能なライセンス（`Apache-2.0` / `MIT` / `BSD-3-Clause` / `CC-BY-4.0`）のみを採用し、`AGPL-3.0`（wav2vec2）および非商用ライセンスの `CC-BY-NC-SA-4.0`（ZIPA `-ns-` 派生重み）は明確に除外しています。詳細は [COMPLIANCE.md](COMPLIANCE.md) をご覧ください。

WinkLang は、英語学習プラットフォーム **[WinkLingo](https://winklingo.com)** からローカル文脈判定エンジン部分をオープンコア化したプロジェクトです（[1,574 本の映画発話速度調査](https://winklingo.com/en/data/movie-speaking-speed-study)も公開しています）。本リポジトリでは軽量モデル・デモ・評価セットを公開しており、WinkLingo 本体ではこれに 189 万件の映画セリフクリップ、二言語字幕検索、個人の分散学習レビューを組み合わせています。

# WinkLang

> **v6.0 Wave 1 更新（2026-12-28）：** 同梱 `ettin_17m_int4.onnx` を **9,700 文ゼロリーク対照ゴールド + FP32 ヘッド** へ強化（`Macro-F1: 0.9277 → 0.9455`、30B 比 **`+9.79 F1`**、`30/31` 代表難例、`hard_literal 25/26`、コード `16/16`、仏語 `14/14`、`CPU p50 = 1.097ms`、`10.46 MiB` INT4）。また `models/zipa_gop_calibration_v1.json` を追加（CC-BY-4.0 `zipa-small-crctc-500k` + `speechocean762`、人間スコア **Spearman `0.6827`**、`22.3ms` CPU）。

> **ライブ対話 Playground（インストール不要・オフライン HTML）：** [31 難例の全比較と 16:9 カード生成 →](https://nonacosa.github.io/winklang/)

**わずか 10.46 MiB の 17M 小型モデルが対照ゴールドデータで 30B FP8 ゼロショット教師を +9.79 F1 上回り、盲目的な LLM 蒸留による -15.6pt 精度崩壊を実証したオープンコア NLP ランタイム。**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Size](https://img.shields.io/badge/Ettin--17M_INT4_v6-10.46_MiB-047857.svg)](models/ettin_17m_int4.onnx)
[![Latency](https://img.shields.io/badge/CPU_p50-1.097_ms-D97706.svg)](demo/run_demo.py)
[![Compliance](https://img.shields.io/badge/AGPL_%2F_NC-0_Hits-047857.svg)](COMPLIANCE.md)

[English](README.md) | [简体中文](README.zh-CN.md) | 日本語 | [ライセンス・商用監査](COMPLIANCE.md) | [NOTICE](NOTICE)

![WinkLang Open-Core アーキテクチャ](assets/winklang-architecture.svg)

---

## 実験で覆された常識：対照ゴールド学習 17M vs. 盲目的 30B 蒸留

エッジ向け英語文脈判定モデルを作るとき、「30B クラスの LLM で自動ラベル付けして小型モデルへ蒸留すれば精度が出る」と考えがちです。

私たちは実機 A100 GPU で Wave 0 カナリア比較実験（消費 **`1.08 CU`**、`Qwen/Qwen3-30B-A3B-Instruct-2507-FP8` が **`40,831 tok/s`**・`15.28` 秒で 1,000 文を処理）を実施し、学習データと重複ゼロの **200 文ブラインド評価セット**（難問ミニマルペア 31 件、ソースコード負例 16 件、フランス語負例 14 件）で直接比較しました。

**結果は以下の通り、通説を完全に覆しました：**

1. **30B FP8 ゼロショット教師は `Macro-F1 = 0.8476` 止まり**：文字通りの英文ペア（`26/26`）は得意な一方、`const lgtm = ...` のようなコード変数（**`7/16`**）やフランス語 `pour de bon`（**`10/14`**）で誤反応が多発しました。
2. **盲目的な 30B ハード蒸留は `-15.6pt` 崩壊**：ノイズを含む 30B のハードラベルをそのまま `Ettin-17M` に蒸留すると、INT8（`53.64 MiB`）で **`0.8185`**、INT4（`10.25 MiB`）では **`0.7901`**（代表 31 例は **`25/31`**、コード負例の誤検出回避は **`1/16`** まで崩壊）へ急落。同一条件のゴールド直学習リファレンス（`0.9465`）比で **`-15.6pt`** 低下しました。
3. **対照ゴールド学習の 17M モデルが 30B を逆転（+8.0 〜 +9.9 F1）**：同じ 17M エンコーダ（`jhu-clsp/ettin-encoder-17m`, MIT）を、イディオム対文字通りペア＋コード・非英語負例で直接学習すると：
   - A100 800 文ゴールド参照（FP32）：**`0.9465`**（30B 比 **`+9.9 F1`**）
   - ローカル 8,000 文均衡対照セット（`v5.2` INT4 / `10.25 MiB` ピーク）：**`0.9375`**（30B 比 **`+9.0 F1`**、`30/31`、`1.13 ms`）
   - 本リポジトリ同梱の **`v6.0` Block-32 INT4 + FP32 ヘッド版**（`models/ettin_17m_int4.onnx`, `10.46 MiB`）：**`0.9455`**（30B 比 **`+9.79 F1`**、盲目蒸留比 **`+15.54 F1`**、**`30/31` 代表難例、`25/26` 難文字通り、コード `16/16`・仏語 `14/14` 完全サイレント**、CPU 単スレッド **`1.097 ms`**）

---

## 実測ベンチマーク比較（同一 200 文厳格ブラインド評価）

**同梱** マークのモデルは `python3 demo/run_demo.py --benchmark` で API キーなし・数秒でローカル再現できます。

| モデル / 実験設定 | 学習ラベル | 形式・サイズ | 200 文 Macro-F1 | 30B ゼロショット比 | 代表 31 難例 | 難文字通り (`26`) | コード (`16`) / 仏語 (`14`) | CPU p50 (1t) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `Qwen3-30B-A3B-FP8`（Wave 0 A100） | ゼロショット（`40,831 tok/s`, `1.08 CU`） | `31.20 GB` FP8 | `0.8476` | 基準 | `28 / 31` | `26 / 26` | `7/16` · `10/14` | クラウド A100 |
| `Ettin-17M` INT4（盲目 30B 蒸留） | 30B ハードラベル（800 文） | `10.25 MiB` INT4 | **`0.7901`** | **`-5.75`（金標比 `-15.6pt`）** | `25 / 31` | `18 / 26` | **`1/16`** · `12/14` | `1.15 ms` |
| `Ettin-17M` INT8（盲目 30B 蒸留） | 30B ハードラベル（800 文） | `53.64 MiB` INT8 | `0.8185` | `-2.91` | `28 / 31` | `23 / 26` | `3/16` · `14/14` | `0.82 ms` (VM) |
| `Ettin-17M` FP32（A100 金標参照） | 800 文ゴールド | PyTorch FP32 | **`0.9465`** | **`+9.89 F1`** | `27 / 31` | `17 / 26` | `16/16` · `14/14` | A100 参照 |
| `Ettin-17M` INT4（`v5.2` ピーク） | 8,000 文均衡対照ゴールド | `10.25 MiB` INT4 | **`0.9375`** | **`+8.99 (+9.0) F1`** | **`30 / 31`** | — | — | `1.13 ms` |
| **`Ettin-17M` INT4（`v6.0` 同梱 ★）** | 9,700 文ゼロリーク対照ゴールド + FP32 ヘッド | **`10.46 MiB` ONNX** | **`0.9455`** | **`+9.79 F1`（蒸留比 `+15.5`）** | **`30 / 31`** | **`25 / 26`** | **`16/16` · `14/14`** | **`1.097 ms`** |
| `Ettin-17M` INT4（`v5.3` 旧版） | 9,700 文対照ゴールド | `10.25 MiB` ONNX | `0.9277` | `+8.01 F1`（蒸留比 `+13.8`） | `29 / 31` | `23 / 26` | `16/16` · `14/14` | `1.13 ms` |
| **`WinkSense` ゲート（同梱 ★）** | 8,000 文均衡対照ゴールド | **`212.59 KB` JSON** | `0.8326` | Stage-1 高速フィルタ | `29 / 31` | `21 / 26` | `14/16` · `14/14` | **`0.063 ms`** |
| **`WinkDOM` フィルタ（同梱 ★）** | 1,536 HTML ブロック | **`34.20 KB` JSON** | `0.8880` (`384` 評価) | Stage-0 本文判定 | — | — | — | **`0.035 ms`** |
| **`Head D · ZIPA GOP` 較正（同梱 ★）** | 2,500 SpeechOcean762 発話 | **`4.15 KB` JSON** | **`0.6827` Spearman ρ** | 人間総合スコア（`MAE 0.88`） | — | — | `CC-BY-4.0` 準拠 | **`22.3 ms`** |

---

## キー不要クイックスタート（PyTorch・scikit-learn・通信すべて不要）

必要な依存は `onnxruntime`・`tokenizers`・`numpy` の 3 つのみです。

```bash
pip install -r requirements.txt

# 1. 3 段階ローカルカスケード実行（WinkDOM 34KB -> WinkSense 213KB -> Ettin-17M INT4 v6.0 10.46MiB）
python3 demo/run_demo.py

# 2. 同梱 200 文ブラインドベンチマークと CPU レイテンシを再現
python3 demo/run_demo.py --benchmark

# 3. 任意の英語表現と文を約 1.1 ms でテスト
python3 demo/run_demo.py \
  --span "take it with a grain of salt" \
  --sentence "I would take that benchmark leak with a grain of salt until the code drops."
```

---

## 商用安全ライセンス監査（AGPL 0 件・CC-BY-NC 0 件）

本リポジトリは **Apache-2.0** で公開されています（詳細は [LICENSE](LICENSE)・[NOTICE](NOTICE)・[COMPLIANCE.md](COMPLIANCE.md) を参照）。

- **商用利用可（検証済み）**：`Ettin-17M`（MIT）、`onnxruntime`（MIT）、`defuddle`（MIT）、`@mozilla/readability`（Apache-2.0）、`k2-fsa/sherpa-onnx`（Apache-2.0）、`anyspeech/zipa-small-crctc-500k`（CC-BY-4.0, `67.4 MiB` INT8）、`mispeech/speechocean762`（CC-BY-4.0 / Apache-2.0）。
- **永久除外済み**：`OpenPronounce/wav2vec2-base-phones-en`（AGPL-3.0）および ZIPA の `-ns-` 派生チェックポイント（`CC-BY-NC-SA-4.0` 商用不可）。

---

## Open-Core 境界と WinkLingo

WinkLang は映画・実用文脈から英語を学ぶプラットフォーム **[WinkLingo](https://winklingo.com)** のオンデバイス文脈判定基盤をオープンコア化したプロジェクトです。

- **公開（本リポジトリ, Apache-2.0）**：`WinkDOM`（`34.20 KB`）、`WinkSense`（`212.59 KB`）、`Ettin-17M INT4 v6.0`（`10.46 MiB`, `0.9455` F1, `30/31`）、`ZIPA GOP` 較正（`Spearman 0.6827`, `22.3 ms`）、高速トークナイザ、ローカル CPU デモ、200 文ブラインド評価、商用ライセンス監査。
- **非公開（[WinkLingo](https://winklingo.com)）**：189 万映画クリップ、3.33 億 YouTube 二言語字幕コーパス、映像語義アライメントモデル、個人向け FSRS 復習エンジン。

映画クリップと実用文脈でイディオム・スラングをすぐ学びたい方は **[WinkLingo](https://winklingo.com)** をご覧ください。

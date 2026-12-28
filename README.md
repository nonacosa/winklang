# WinkLang

> **v6.0 Wave 1 Update (Dec 28, 2026):** `ettin_17m_int4.onnx` upgraded on **9,700 deduped zero-leak gold rows** (`Macro-F1: 0.9277 → 0.9455`, `30/31` representative hard cases, `hard_literal 25/26`, `code 16/16`, `French 14/14`, `CPU p50 = 1.097ms`, `10.46 MiB` INT4). Also added `models/zipa_gop_calibration_v1.json` (CC-BY-4.0 `zipa-small-crctc-500k` + `speechocean762`, **Spearman `0.6827`** vs human total score, `22.3ms` CPU).

> **Live Interactive Playground (Zero-Install, Offline HTML):** [Try all 31 failure-vs-fix cases & launch cards →](https://nonacosa.github.io/winklang/) · Built by [WinkLingo](https://winklingo.com) ([1,574-Movie Speaking Speed Study](https://winklingo.com/en/data/movie-speaking-speed-study))


**How a 10.46 MiB 17M-parameter encoder beat a 30B FP8 zero-shot teacher by +9.79 F1 on contextual idiom disambiguation, and why blind LLM distillation caused a -15.6pt collapse.**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Size](https://img.shields.io/badge/Ettin--17M_INT4_v6-10.46_MiB-047857.svg)](models/ettin_17m_int4.onnx)
[![Latency](https://img.shields.io/badge/CPU_p50-1.097_ms-D97706.svg)](demo/run_demo.py)
[![Compliance](https://img.shields.io/badge/AGPL_%2F_NC-0_Hits-047857.svg)](COMPLIANCE.md)

English | [简体中文](README.zh-CN.md) | [日本語](README.ja.md) | [Compliance & License Audit](COMPLIANCE.md) | [NOTICE](NOTICE)

![WinkLang Open-Core Architecture](assets/winklang-architecture.svg)

---

## The Discovery: Small Contrastive Gold Beats Blind 30B Distillation

When building browser-native English reading assistants, most teams assume the winning recipe is simple: run a large 30B+ open model to auto-label sentences, then distill those labels into a small encoder.

We tested that assumption on a real A100 GPU canary (`1.08 CU`, `Qwen/Qwen3-30B-A3B-Instruct-2507-FP8` running at **`40,831 tok/s`**, labeling 1,000 sentences in `15.28s`) against an identical `200`-sentence strict blind holdout (`0` sentence overlap with training, `31` hard minimal-pair representatives, `16` source-code negatives, and `14` French negatives).

**The result inverted conventional wisdom:**

1. **Zero-shot 30B FP8 capped out at `Macro-F1 = 0.8476`**: `Qwen3-30B-FP8` nailed literal English twins (`26/26`), yet misfired badly on source-code identifiers like `const lgtm = ...` (**`7/16`**) and French sentences like `pour de bon` (**`10/14`**).
2. **Blind hard-label distillation collapsed `-15.6pt`**: Distilling those noisy 30B labels directly into `Ettin-17M` dragged the student down to **`0.8185`** (INT8, `53.64 MiB`) and **`0.7901`** (INT4, `10.25 MiB`, **`25/31`** reps, source code rejection collapsing to **`1/16`**).
3. **Curated contrastive gold flipped the leaderboard (+9.79 F1 over 30B)**: Training the exact same **17M encoder (`jhu-clsp/ettin-encoder-17m`, MIT)** on 9,700 deduped zero-leak contrastive gold rows with code and non-English negatives hit **`0.9465`** on the A100 FP32 gold reference (**`+9.89 F1`** vs. 30B), and ships here as the bundled **`v6.0` Block-32 INT4 + FP32 head** checkpoint (`models/ettin_17m_int4.onnx`, **`10.46 MiB`**) at **`0.9455` Macro-F1** (**`+9.79 F1`** vs. 30B, **`+15.54 F1`** vs. blind distillation, **`30/31`** hard reps, **`25/26`** hard literal, **`16/16`** code silent, **`14/14`** French silent, **`1.097 ms`** single-thread CPU).

**Takeaway**: For ultra-compact edge NLP, data calibration beats parameter count. Never feed raw zero-shot LLM hard labels straight into a small student without negative anchors and agreement filtering.

---

## Verified Benchmark Table (200-Sentence Strict Holdout)

All rows below are evaluated on the exact same `200`-sentence holdout (`demo/holdout_200.jsonl`, `0` overlap with training). Rows marked **Bundled** can be reproduced locally in seconds with `python3 demo/run_demo.py --benchmark` (zero API keys, zero PyTorch).

| Model / Experiment | Training Supervision | Format & Size | 200-Blind Macro-F1 | Delta vs. 30B | 31 Hard Reps | Hard Literal (`26`) | Code (`16`) / FR (`14`) | CPU p50 (1t) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `Qwen3-30B-A3B-FP8` (Wave 0 A100) | Zero-shot (`40,831 tok/s`, `15.28s`, `1.08 CU`) | `31.20 GB` FP8 | `0.8476` | baseline | `28 / 31` | `26 / 26` | `7/16` · `10/14` | Cloud A100 |
| `Ettin-17M` INT4 (Blind 30B Distill) | 30B hard labels (800 rows) | `10.25 MiB` INT4 | **`0.7901`** | **`-5.75` (`-15.6pt` vs gold ref)** | `25 / 31` | `18 / 26` | **`1/16`** · `12/14` | `1.15 ms` |
| `Ettin-17M` INT8 (Blind 30B Distill) | 30B hard labels (800 rows) | `53.64 MiB` INT8 | `0.8185` | `-2.91` | `28 / 31` | `23 / 26` | `3/16` · `14/14` | `0.82 ms` (VM) |
| `Ettin-17M` FP32 (A100 Gold Ref) | 800 curated gold rows | PyTorch FP32 | **`0.9465`** | **`+9.89 F1`** | `27 / 31` | `17 / 26` | `16/16` · `14/14` | A100 ref |
| `Ettin-17M` INT4 (`v5.2` Peak) | 8,000 balanced contrastive gold | `10.25 MiB` INT4 | **`0.9375`** | **`+8.99 (+9.0) F1`** | **`30 / 31`** | — | — | `1.13 ms` |
| **`Ettin-17M` INT4 (`v6.0`, Bundled ★)** | 9,700 zero-leak contrastive gold + FP32 head | **`10.46 MiB` ONNX** | **`0.9455`** | **`+9.79 F1` (+15.5 vs distill)** | **`30 / 31`** | **`25 / 26`** | **`16/16` · `14/14`** | **`1.097 ms`** |
| `Ettin-17M` INT4 (`v5.3`, prior) | 9,700 contrastive gold rows | `10.25 MiB` ONNX | `0.9277` | `+8.01 F1` (+13.8 vs distill) | `29 / 31` | `23 / 26` | `16/16` · `14/14` | `1.13 ms` |
| **`WinkSense` Gatekeeper (Bundled ★)** | 8,000 balanced contrastive gold | **`212.59 KB` JSON** | `0.8326` | Stage-1 fast filter | `29 / 31` | `21 / 26` | `14/16` · `14/14` | **`0.063 ms`** |
| **`WinkDOM` Filter (Bundled ★)** | 1,536 HTML DOM snippets | **`34.20 KB` JSON** | `0.8880` (`384` test) | Stage-0 DOM filter | — | — | — | **`0.035 ms`** |
| **`Head D · ZIPA GOP` Calibration (Bundled ★)** | 2,500 SpeechOcean762 utterances | **`4.15 KB` JSON** (+ 67.4 MiB ZIPA) | **`0.6827` Spearman ρ** | vs human total (`MAE 0.88`) | — | — | `CC-BY-4.0` clean | **`22.3 ms`** |

> **Why Block-32 INT4 + FP32 Head (`10.46 MiB`)?** In ModernBERT `ettin-encoder-17m`, the `50,368 x 256` token embedding table accounts for 76% of all weights (`51.5 MiB` in FP32). Naive per-tensor `QUInt8` on `Gather` dropped Macro-F1 to `0.8685` (`16.38 MiB`). Applying symmetric Block-32 4-bit quantization to both `MatMul` and `Gather` (`MatMulNBits` + `GatherBlockQuantized`) while keeping `/inner/head/dense/MatMul` in FP32 shrinks the full ONNX graph **6.2x** (`64.51 MiB -> 10.46 MiB`) while holding `0.9455` Macro-F1 (`3e-6` pre-quant parity).

---

## Real Examples: When to Trigger a Card vs. Stay Silent

| Highlighted Span | Contextual Meaning (Popup Card) | Literal / Code / Non-EN Trap (Stay Silent) |
| --- | --- | --- |
| `for good` | *"Maya moved to Lisbon **for good**."* (`IDIOM_PHRASE`) | *"Raised $40k **for good** causes."* (`LITERAL_OR_NEGATIVE`) |
| `slapped` | *"The live brass arrangement absolutely **slapped**."* (`SLANG_COLLOQUIAL`) | *"Owen **slapped** a mosquito on his arm."* (`LITERAL_OR_NEGATIVE`) |
| `touch grass` | *"Six hours arguing on Reddit; go **touch grass**."* (`SLANG_COLLOQUIAL`) | *"The toddler crouched to **touch grass**."* (`LITERAL_OR_NEGATIVE`) |
| `LGTM` | *"Left two nits, otherwise **LGTM**."* (`TECH_ABBREV`) | `const lgtm = reviews.every(r => r.state === 'APPROVED');` (`LITERAL_OR_NEGATIVE`) |
| `no cap` | *"Richest ramen broth I have ever tasted, **no cap**."* (`SLANG_COLLOQUIAL`) | *"The reusable flask had **no cap** in my backpack."* (`LITERAL_OR_NEGATIVE`) |
| `pour de bon` | *(Non-English — never interrupt)* | *"Claire a ferme son atelier **pour de bon**."* (`LITERAL_OR_NEGATIVE`) |

---

## Zero-Key Quick Start (Runs 100% Locally on CPU)

Only three lightweight packages are required (`onnxruntime`, `tokenizers`, `numpy`) — **no PyTorch, no transformers, no scikit-learn, and no API keys**.

```bash
pip install -r requirements.txt

# 1. Run the 3-stage showcase (WinkDOM 34KB -> WinkSense 213KB -> Ettin-17M INT4 v6.0 10.46MiB)
python3 demo/run_demo.py

# 2. Reproduce the exact 200-sentence blind holdout benchmark & CPU latency locally
python3 demo/run_demo.py --benchmark

# 3. Classify any custom phrase & sentence in ~1.1 ms
python3 demo/run_demo.py \
  --span "take it with a grain of salt" \
  --sentence "I would take that benchmark leak with a grain of salt until the code drops."
```

---

## Commercial-Safe Compliance (Zero AGPL, Zero CC-BY-NC)

Everything in this repository is licensed under **Apache-2.0** (`LICENSE`, `NOTICE`), with a full dependency and upstream model audit in [COMPLIANCE.md](COMPLIANCE.md):

- **Approved stack**: `Ettin-17M` (`MIT`), `onnxruntime` (`MIT`), `defuddle` (`MIT`), `@mozilla/readability` (`Apache-2.0`), `k2-fsa/sherpa-onnx` (`Apache-2.0`), `anyspeech/zipa-small-crctc-500k` (`CC-BY-4.0`, `67.4 MiB` INT8), `mispeech/speechocean762` (`CC-BY-4.0` / `Apache-2.0`).
- **Explicitly excluded traps**: `OpenPronounce/wav2vec2-base-phones-en` (`AGPL-3.0`) and ZIPA noisy-student `-ns-` checkpoints (`CC-BY-NC-SA-4.0`, non-commercial).

---

## Open-Core Boundary & WinkLingo

WinkLang is the open-core local NLP engine extracted from **[WinkLingo](https://winklingo.com)**, a context-first English learning platform built around real cinema and web reading:

- **Open-Core (this repo, Apache-2.0)**: `WinkDOM` (`34.20 KB`), `WinkSense` (`212.59 KB`), `Ettin-17M INT4 v6.0` (`10.46 MiB`, `0.9455` F1, `30/31` reps), `ZIPA GOP Calibration` (`Spearman 0.6827`, `22.3 ms`), fast tokenizer, zero-PyTorch Python inference demo, 200-sentence blind holdout benchmark, and commercial license audit.
- **Private ([WinkLingo](https://winklingo.com))**: 1.89M curated movie/TV dialogue clips, 333M YouTube bilingual subtitle index, cinematic sense-alignment heads, and personalized FSRS spaced-repetition workflows.

If you want to experience contextual idiom, slang, and movie-clip learning end-to-end without building your own extension, try **[WinkLingo](https://winklingo.com)**.

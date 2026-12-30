# WinkLang v2.0.0

Apache-2.0 · 34 KB to 113 MiB local CPU models · 0.02 ms JS / 0.89 to 12.1 ms ONNX · Zero cloud APIs · Zero PyTorch

English | [简体中文](README.zh-CN.md) | [日本語](README.ja.md) | [Live Playground](https://nonacosa.github.io/winklang/) | [Release v2.0.0 Weights](https://github.com/nonacosa/winklang/releases/tag/v2.0.0) | [License Audit](COMPLIANCE.md)

WinkLang is a family of small, local language models built for English learning apps, subtitle tools, and browser extensions. Everything runs directly on a laptop CPU, inside a browser extension, or on a modest x86_64 server with no GPU, no PyTorch, and no paid cloud calls.

![WinkLang v2.0.0 Overview and Real CPU Benchmarks](assets/winklang-overview.png)

## What Each Model Does (With Real Examples)

WinkLang v2.0.0 ships five model families covering webpage cleanup, contextual idiom detection, multilingual spoken-intent search, and pronunciation scoring.

### 1. WinkDOM (`34.2 KB` JSON, bundled in git)
Strips navigation bars, cookie dialogs, sidebars, and `<pre>`/`<code>` blocks before your reading tool scans a page.
- **Example**: Keeps `<article><p>Maya moved to Lisbon for good.</p></article>` (`main_content`) and drops `<div class="cookie-banner"><button>Accept All</button></div>` (`noise`).
- **Measured accuracy**: `0.8880` Macro-F1 across 384 real HTML blocks.

### 2. WinkSense-v4 (`220.7 KB` JSON, bundled in git)
A pure-JS / NumPy TF-IDF + INT8 linear gatekeeper that checks phrases in 20 microseconds inside a browser tab before waking an ONNX transformer.
- **Example**: Sees `"LGTM"` in `"Left two tiny nits, otherwise LGTM"` -> flags `TECH_ABBREV`; sees `"for good"` in `"raised $40k for good causes"` -> flags `LITERAL_OR_NEGATIVE` so the UI stays quiet.
- **Measured accuracy**: `0.8410` Macro-F1 on the 200-sentence blind test (`30/31` tough minimal pairs; its one tough-pair miss is literal `"slapped a mosquito"`, which Stage 2 resolves cleanly).

### 3. Ettin-17M / 32M / 68M v8 INT4 (`10.5` / `19.9` / `43.2 MiB` ONNX)
Reads the whole sentence to tell idioms, slang, and developer shorthand apart from literal English, source code, and non-English text. All three tiers score **`31/31`** on the tough minimal-pair suite, with `16/16` source code silent and `14/14` French silent.

| Phrase | Show a Popup Card | Stay Quiet (No Popup) |
| --- | --- | --- |
| `for good` | *"Maya moved to Lisbon **for good**."* (idiom: permanently) | *"Raised $40k **for good** causes."* (literal English) |
| `slapped` | *"The live brass arrangement absolutely **slapped**."* (slang: sounded great) | *"Owen **slapped** a mosquito on his arm."* (literal English) |
| `LGTM` | *"Left two tiny nits, otherwise **LGTM**."* (code review shorthand) | `const lgtm = reviews.every(r => r.state === 'APPROVED');` (source code) |
| `pour de bon` | *(Non-English text never triggers English popups)* | *"Claire a ferme son atelier **pour de bon**."* (French) |

Pick the size that matches your target hardware:
- **Ettin-17M v8 INT4 (`10.46 MiB`, bundled in git)**: `0.9471` Macro-F1, `31/31` tough pairs. Built for browser extensions and fast laptops.
- **Ettin-32M v8 INT4 (`19.86 MiB`, Release `v2.0.0`)**: `0.9520` Macro-F1, `31/31` tough pairs, `26/26` tricky literal sentences. Balanced desktop/edge option.
- **Ettin-68M v8 INT4 (`43.21 MiB`, Release `v2.0.0`)**: `0.9703` Macro-F1, `31/31` tough pairs, `26/26` tricky literals, `44/44` tech shorthand, `16/16` code, `14/14` French. Built for CPU backend APIs.

### 4. WinkIntent v5 (`112.9 MiB` INT8 ONNX, Release `v2.0.0`)
A 5-locale spoken-intent search encoder (`zh`, `zh-TW`, `ja`, `es`, `en`) distilled from `BAAI/bge-m3` into `intfloat/multilingual-e5-small`. It outputs 384-dim L2-normalized vectors so learners can describe what they want to say in their native language and find the right natural English expression.
- **Example**: Typing `"query: 别太当真，听听就好"` (Chinese), `"query: あまり真に受けないで"` (Japanese), or `"query: tómatelo con calma"` (Spanish) retrieves `"take it with a grain of salt"`.
- **Measured blind retrieval**:
  - 128-query masked dictionary pack (`zh` + `ja`): **MRR `0.7901`** (Top-1 `72.7%`, Top-5 `86.7%`; `zh`: `0.8234`, `ja`: `0.7080` vs `0.5764` zero-shot E5-small).
  - 200-query Spanish-to-English pure cross-lingual set: **MRR `0.5415`** (Top-5 `66.0%` vs `0.2327` zero-shot E5-small).

### 5. WinkPronounce v3 (`511.4 KB` ONNX scoring head, bundled in git)
A lightweight neural scoring head (`float32[1, 96]` input -> 5 scores on a 0 to 10 scale: `accuracy`, `fluency`, `prosody`, `completeness`, `total`) trained on top of commercial-safe base ZIPA phoneme features (`anyspeech/zipa-small-crctc-500k`, `CC-BY-4.0`).
- **Example**: A learner reads *"I would take it with a grain of salt"* into the mic; ZIPA extracts phoneme posteriors and timing features (`22.3 ms` p50 on Apple M6 4T CPU in INT8), and `head_d_pronunciation_v3.onnx` produces all five pronunciation scores in `0.014 ms`.
- **Measured on SpeechOcean762 test (`n = 2,500` utterances)**:
  - **Total**: Pearson `r = 0.7637`, Spearman `rho = 0.7321`, MAE `0.74` (up from `rho = 0.6827`, MAE `0.88` in v1).
  - **Accuracy**: `r = 0.7442`, `rho = 0.7046` · **Fluency**: `r = 0.7904`, `rho = 0.7747` · **Prosody**: `r = 0.7794`, `rho = 0.7628`.

## Real Performance & CPU Guide

Every latency number below was measured directly with **`batch = 1`** on two real CPUs (raw logs in [benchmarks/cpu_benchmarks.json](benchmarks/cpu_benchmarks.json)):
- **Laptop CPU**: `Apple M6` (12-core: 2 Super + 4 Performance + 6 Efficiency, ARM64), ONNX Runtime `1.32.0` (`CPUExecutionProvider`), Node.js `v26.13.0`, Python `3.12.14`.
- **Server CPU**: `Intel Xeon E3-1270 v6 @ 3.80GHz` (4 cores / 8 threads, x86_64 Kaby Lake, no AVX-512), ONNX Runtime `1.21.0` (`CPUExecutionProvider`), Node.js `v20.19.5`, Python `3.11.18`.

| Model | Size | Verified Accuracy | Input Shape / Length (`batch=1`) | Apple M6 `1T` p50 / p95 | Apple M6 `4T` p50 / p95 | Xeon E3-1270 v6 `1T` p50 / p95 | Xeon E3-1270 v6 `4T` p50 / p95 | Best Fit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **WinkDOM** (`winkdom_45kb.json`) | `34.2 KB` | `0.8880` F1 (384 HTML) | 4 HTML blocks (mean 196 chars) | `0.0045 / 0.0072 ms` (JS)<br>`0.014 / 0.019 ms` (Py) | - | `0.019 / 0.037 ms` (JS)<br>`0.062 / 0.089 ms` (Py) | - | Browser content script |
| **WinkSense-v4** (`winksense_230kb.json`) | `220.7 KB` | `0.8410` F1 · `30/31` | 200 blind sentences (mean 18.6 words) | `0.020 / 0.026 ms` (JS)<br>`0.043 / 0.052 ms` (Py) | - | `0.043 / 0.068 ms` (JS)<br>`0.161 / 0.202 ms` (Py) | - | Browser instant filter |
| **Ettin-17M v8 INT4** (`ettin_17m_int4.onnx`) | `10.46 MiB` | `0.9471` F1 · `31/31` | 200 sentences (21 to 42 tok, p50 `27`) | `1.11 / 1.31 ms` | `0.89 / 1.13 ms` | `4.28 / 6.09 ms` | `2.22 / 3.33 ms` | Extension WASM / Laptop |
| **Ettin-32M v8 INT4** (Release `v2.0.0`) | `19.86 MiB` | `0.9520` F1 · `31/31` | 200 sentences (21 to 42 tok, p50 `27`) | `2.39 / 2.99 ms` | `1.92 / 2.49 ms` | `11.60 / 15.40 ms` | `4.70 / 7.37 ms` | Desktop app / Edge API |
| **Ettin-68M v8 INT4** (Release `v2.0.0`) | `43.21 MiB` | `0.9703` F1 · `31/31` | 200 sentences (21 to 42 tok, p50 `27`) | `10.49 / 13.34 ms` | `9.61 / 12.02 ms` | `31.69 / 42.84 ms` | `12.10 / 15.10 ms` | CPU backend flagship |
| **WinkIntent v5 INT8** (Release `v2.0.0`) | `112.89 MiB` | `0.7901` MRR (`ja 0.708`, `es 0.542`) | 5-locale queries (p50 `13` tok)<br>Fixed `24` tok / `32` tok | `1.53 / 2.06 ms`<br>`2.57 ms` / `3.21 ms` | `1.04 / 1.31 ms`<br>`1.58 ms` / `1.94 ms` | `6.01 / 7.56 ms`<br>`9.49 ms` / `12.17 ms` | `3.12 / 4.36 ms`<br>`4.37 ms` / `5.56 ms` | Search API / Local index |
| **WinkPronounce v3** (`head_d_pronunciation_v3.onnx`) | `511.4 KB` | Total `r=0.7637`, `rho=0.7321` | `float32[1, 96]` feature vector (head only) | `0.014 / 0.014 ms` | `0.011 / 0.014 ms` | `0.033 / 0.047 ms` | `0.043 / 0.057 ms` | On-device / CPU API (`1T`) |

Honest engineering notes:
1. **End-to-end speech timing**: `WinkPronounce v3` takes `0.014 ms` (M6) or `0.033 ms` (Xeon) for the scoring head itself. Pair it with `anyspeech/zipa-small-crctc-500k` (`CC-BY-4.0`), whose INT8 ONNX acoustic encoder runs at **`22.3 ms` p50** (`mean_rtf = 0.0067`) on Apple M6 4T CPU. Keep `WinkPronounce v3` on `1T` because thread wakeups cost more than a 511 KB MLP.
2. **Tokenization overhead**: The ONNX latencies above measure `session.run`. Including Hugging Face `tokenizers` in Python adds about `0.025 to 0.035 ms` on Apple M6 (`1.13 ms` p50 end-to-end for `Ettin-17M` at `1T`).
3. **ARM64 vs x86_64 precision**: On `Ettin-17M v8 INT4`, x86_64 ORT 1.21.0 reproduces `0.9471` Macro-F1 (`31/31`), while Apple M6 ARM64 ORT 1.32.0 scores `0.9469` (`31/31`, same `0.9450` accuracy, 1 borderline sentence difference in INT4 kernel rounding).
4. **Why curated contrastive data beats blind 30B distillation**: On the exact same 200-sentence blind test (`demo/holdout_200.jsonl`), zero-shot `Qwen3-30B-A3B-FP8` (`31.2 GB`) scored `0.8476` Macro-F1 (misfiring on code `7/16` and French `10/14`), and blindly distilling 30B labels into a 17M student dropped to `0.7901` (code collapsed to `1/16`). Training directly on curated contrastive pairs lifted `Ettin-17M` to `0.9471` (`+9.95` over 30B) and `Ettin-68M` to `0.9703` (`+12.27` over 30B).

### Practical CPU Selection Guide
- **Chrome MV3 / Safari extension (zero cold-start lag)**: Ship `WinkDOM` (`34 KB`) + `WinkSense-v4` (`221 KB`) in plain JS (`~0.025 ms` total on laptop). Cache `Ettin-17M v8 INT4` (`10.5 MiB`) in OPFS via `onnxruntime-web` only for sentences where `WinkSense-v4` confidence is low.
- **Desktop app / Electron / mobile CPU**: Bundle `Ettin-17M` (`0.89 ms` M6 4T) or `Ettin-32M` (`1.92 ms` M6 4T, `26/26` literal precision).
- **Budget 4-core VPS (e.g. Xeon E3-1270 v6, no GPU)**: Run `Ettin-68M` at `4T` (`12.1 ms` p50, ~81 req/s) for flagship accuracy, and `WinkIntent v5` at `4T` (`3.1 to 4.4 ms` p50, 215 to 304 queries/s) for 5-locale search.

## Quickstart Usage

### 1. Run Bundled Models in Python (Zero PyTorch)

```bash
pip install -r requirements.txt

# Run the built-in 3-stage local cascade (WinkDOM -> WinkSense-v4 -> Ettin-17M v8)
python3 demo/run_demo.py

# Reproduce the 200-sentence blind holdout benchmark locally
python3 demo/run_demo.py --benchmark

# Test any English phrase and sentence (~1.1 ms on Apple M6)
python3 demo/run_demo.py \
  --span "take it with a grain of salt" \
  --sentence "I would take that hardware leak with a grain of salt until real benchmarks drop."
```

### 2. Run `WinkSense-v4` in Pure Browser / Node.js JavaScript

`models/winkdom_45kb.json` and `models/winksense_230kb.json` are plain JSON (`word_vocab`, `word_idf`, `char_vocab`, `char_idf`, `weights_int8`, `scales`, `bias`). No WASM or ML framework is required:

```js
// Minimal pure-JS scoring loop for WinkSense-v4 (220.7 KB JSON)
const model = await fetch('models/winksense_230kb.json').then(r => r.json());
const nWord = model.word_idf.length;
const labels = model.labels; // ['IDIOM_PHRASE','SLANG_COLLOQUIAL','TECH_ABBREV','LITERAL_OR_NEGATIVE']
// Dequantize once on startup: w[c][i] = model.weights_int8[c][i] * model.scales[c]
// Extract sublinear L2-normalized word (1..2) + char_wb (3..5) TF-IDF for
// `Span: ${span} | Context: ${sentence}`, dot with w[c], add model.bias[c], argmax.
```

### 3. Download Heavy Champion Weights from Release `v2.0.0`

Large weights (`Ettin-32M`, `Ettin-68M`, `WinkIntent v5`) live on [GitHub Release `v2.0.0`](https://github.com/nonacosa/winklang/releases/tag/v2.0.0) to keep git clones fast and small.

```bash
RELEASE="https://github.com/nonacosa/winklang/releases/download/v2.0.0"

# Download Ettin-68M v8 INT4 (43.2 MiB) and benchmark it with the bundled runner
curl -LO "$RELEASE/ettin_68m_v8_int4.onnx"
python3 demo/run_demo.py --benchmark --model ettin_68m_v8_int4.onnx --threads 4

# Download WinkIntent v5 INT8 (112.9 MiB) + tokenizer (3.8 MiB)
curl -LO "$RELEASE/winkintent_v5_small_int8.onnx"
curl -LO "$RELEASE/winkintent_v5_tokenizer.tar.gz"
mkdir -p winkintent_tokenizer && tar -xzf winkintent_v5_tokenizer.tar.gz -C winkintent_tokenizer

# Verify checksums against benchmarks/SHA256SUMS.txt
shasum -a 256 -c benchmarks/SHA256SUMS.txt --ignore-missing
```

Minimal Python snippet for **WinkIntent v5** (`384`-dim L2-normalized query embedding):

```python
import numpy as np, onnxruntime as ort
from tokenizers import Tokenizer

tok = Tokenizer.from_file("winkintent_tokenizer/tokenizer.json")
sess = ort.InferenceSession("winkintent_v5_small_int8.onnx", providers=["CPUExecutionProvider"])
enc = tok.encode("query: 别太当真，听听就好")
emb = sess.run(None, {
    "input_ids": np.asarray([enc.ids], dtype=np.int64),
    "attention_mask": np.asarray([enc.attention_mask], dtype=np.int64),
})[0][0]  # shape (384,), L2 norm ~= 1.0
```

Minimal Python snippet for **WinkPronounce v3** (`511.4 KB` bundled ONNX head):

```python
import numpy as np, onnxruntime as ort

sess = ort.InferenceSession("models/head_d_pronunciation_v3.onnx", providers=["CPUExecutionProvider"])
features = np.zeros((1, 96), dtype=np.float32)  # replace with 96 standardized ZIPA acoustic features
scores = sess.run(None, {"features": features})[0][0]  # [accuracy, fluency, prosody, completeness, total]
```

## Model License Compliance

This repository and all WinkLang weights are released under **Apache-2.0** ([LICENSE](LICENSE), [NOTICE](NOTICE)). Every upstream base model and runtime dependency uses a permissive, commercial-safe license:
- **Apache-2.0**: WinkLang runtime, `WinkDOM`, `WinkSense-v4`, `WinkPronounce v3`, `tokenizers`, `sherpa-onnx`.
- **MIT**: `jhu-clsp/ettin-encoder-{17m,32m,68m}`, `intfloat/multilingual-e5-small`, `BAAI/bge-m3` (offline teacher only), `onnxruntime` / `onnxruntime-web`.
- **BSD-3-Clause**: `numpy`.
- **CC-BY-4.0 (attribution required)**: optional companion acoustic encoder `anyspeech/zipa-small-crctc-500k` and `mispeech/speechocean762` benchmark corpus.
- **Explicitly excluded**: zero `AGPL-3.0` (`OpenPronounce/wav2vec2-base-phones-en`) and zero `CC-BY-NC-SA-4.0` (ZIPA `-ns-` noisy-student checkpoints). Full audit in [COMPLIANCE.md](COMPLIANCE.md).

WinkLang is the open-core local NLP engine built by **[WinkLingo](https://winklingo.com)** (see also our [1,574-Movie Speaking Speed Study](https://winklingo.com/en/data/movie-speaking-speed-study)).

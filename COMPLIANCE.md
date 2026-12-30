# WinkLang Open-Core License & Commercial Compliance Audit

> **Release License**: Apache-2.0 (`LICENSE`)
> **Compliance Policy**: 100% permissive & commercial-safe (`Apache-2.0`, `MIT`, `BSD-3-Clause`, `CC-BY-4.0` with attribution).
> **Hard Exclusions**: **Zero `AGPL-*`**, **zero `GPL-*`**, **zero `CC-BY-NC*`** artifacts permitted in code, weights, benchmarks, or companion recipes.

---

## 1. Approved Commercial-Safe Component Inventory (v2.0.0)

Every bundled file, GitHub Release v2.0.0 artifact, and recommended companion component has been audited directly against upstream GitHub / Hugging Face / OpenSLR license metadata:

| Component | Source / Upstream | Verified SPDX License | Artifact / Footprint | Commercial Safe | Distribution |
| --- | --- | --- | --- | --- | --- |
| **WinkLang Runtime, Demo & Docs** | `nonacosa/winklang` | `Apache-2.0` | Python / ONNX demo + benchmarks | Yes | Git repo |
| **WinkDOM Classifier** | Compact HTML structural + INT8 linear classifier | `Apache-2.0` | `34.20 KB` (`models/winkdom_45kb.json`) | Yes | Git repo + Release `v2.0.0` |
| **WinkSense-v4 Gatekeeper** | Compact TF-IDF + INT8 linear classifier | `Apache-2.0` | `220.72 KB` (`models/winksense_230kb.json` / `winksense_v4_240kb.json`) | Yes | Git repo + Release `v2.0.0` |
| **Ettin-17M v8 INT4 ONNX** | Fine-tuned from `jhu-clsp/ettin-encoder-17m` (`gated=False`) | `MIT` (base) / `Apache-2.0` (release) | `10.46 MiB` (`models/ettin_17m_int4.onnx` / `ettin_17m_v8_int4.onnx`) | Yes | Git repo + Release `v2.0.0` |
| **Ettin-32M v8 INT4 ONNX** | Fine-tuned from `jhu-clsp/ettin-encoder-32m` (`gated=False`) | `MIT` (base) / `Apache-2.0` (release) | `19.86 MiB` (`ettin_32m_v8_int4.onnx`) | Yes | Release `v2.0.0` |
| **Ettin-68M v8 INT4 ONNX** | Fine-tuned from `jhu-clsp/ettin-encoder-68m` (`gated=False`) | `MIT` (base) / `Apache-2.0` (release) | `43.21 MiB` (`ettin_68m_v8_int4.onnx`) | Yes | Release `v2.0.0` |
| **Ettin Fast Tokenizer** | `jhu-clsp/ettin-encoder-17m` | `MIT` | `3.42 MiB` (`models/ettin_tokenizer/`) | Yes | Git repo |
| **WinkIntent v5 (Head B) INT8 ONNX** | Distilled into `intfloat/multilingual-e5-small` (`MIT`) from `BAAI/bge-m3` (`MIT`) | `MIT` (base) / `Apache-2.0` (release) | `112.89 MiB` (`winkintent_v5_small_int8.onnx`) + `3.8 MiB` tokenizer archive | Yes | Release `v2.0.0` |
| **WinkPronounce v3 (Head D) ONNX** | 96-feature neural scoring head trained on SpeechOcean762 + base ZIPA | `Apache-2.0` | `511.39 KB` (`models/head_d_pronunciation_v3.onnx`) | Yes | Git repo + Release `v2.0.0` |
| **ZIPA GOP Calibration v1** | Legacy ridge calibration on SpeechOcean762 + base ZIPA | `Apache-2.0` | `4.15 KB` (`models/zipa_gop_calibration_v1.json`) | Yes | Git repo |
| **ONNX Runtime** | `microsoft/onnxruntime` / `onnxruntime-web` | `MIT` | Runtime dependency | Yes | Pip / npm dep |
| **HF Tokenizers** | `huggingface/tokenizers` | `Apache-2.0` | Runtime dependency | Yes | Pip dep |
| **NumPy** | `numpy/numpy` | `BSD-3-Clause` | Runtime dependency | Yes | Pip dep |
| **Webpage Denoiser (Primary)** | `defuddle` (npm) + `<pre>/<code>` strip | `MIT` | `92.4 KB` gzip (browser) | Yes | Companion recipe |
| **Webpage Denoiser (Fallback)** | `@mozilla/readability` (npm) | `Apache-2.0` | `24.3 KB` gzip (browser) | Yes | Companion recipe |
| **Offline HTML ETL** | `trafilatura` (PyPI) | `Apache-2.0` | Offline ETL only | Yes | Companion recipe |
| **Offline Teacher References** | `Qwen/Qwen3-30B-A3B-Instruct-2507-FP8` (`Apache-2.0`), `BAAI/bge-m3` (`MIT`) | `Apache-2.0` / `MIT` | Offline distillation & eval only | Yes | Not bundled |
| **Local Speech Engine** | `k2-fsa/sherpa-onnx` | `Apache-2.0` | Native / WASM | Yes | Companion recipe |
| **ZIPA Phoneme Model (Base)** | `anyspeech/zipa-small-crctc-500k` (also `300k`, `large-500k`, `noncausal-500k`) | `CC-BY-4.0` | `67.4 MiB` (`model.int8.onnx`) | Yes (with attribution) | Companion recipe |
| **Pronunciation Eval Corpus** | `mispeech/speechocean762` / OpenSLR SLR101 | `CC-BY-4.0` / `Apache-2.0` | 5,000 non-native EN clips | Yes (with citation) | Companion recipe |

---

## 2. Permanently Excluded / Blocklisted Artifacts

During automated pre-release license verification, the following upstream models were explicitly caught and **permanently excluded** from WinkLang and all derivative pipelines:

| Excluded Upstream Artifact | Verified License | Risk Category | Disposition |
| --- | --- | --- | --- |
| `OpenPronounce/wav2vec2-base-phones-en` | **`AGPL-3.0`** | Strong network copyleft; incompatible with Apache-2.0 / MIT open-core and commercial SaaS/extension shipping | **Permanently blocklisted (0 references in code/weights)** |
| `anyspeech/zipa-small-crctc-ns-no-diacritics-700k` | **`CC-BY-NC-SA-4.0`** | **Non-Commercial (`NC`) + ShareAlike (`SA`)**. Unlike base ZIPA (`CC-BY-4.0`), noisy-student (`-ns-`) checkpoints switch to a non-commercial license. | **Permanently blocklisted (0 downloads, 0 weights)** |
| `anyspeech/zipa-large-crctc-ns-no-diacritics-780k` | **`CC-BY-NC-SA-4.0`** | **Non-Commercial (`NC`) + ShareAlike (`SA`)**. Same noisy-student (`-ns-`) license trap as above. | **Permanently blocklisted (0 downloads, 0 weights)** |

> **Engineering Warning for Downstream Developers**: Do **not** blindly swap `anyspeech/zipa-small-crctc-500k` (`CC-BY-4.0`) for any `-ns-` (Noisy Student) ZIPA checkpoint (`700k` / `780k`) in commercial products. Always verify `license` in the Hugging Face model card API before downloading.

---

## 3. Attribution Obligations (`CC-BY-4.0` Companion Assets)

If you enable the optional local speech pronunciation lane alongside WinkLang:
1. **ZIPA Base Checkpoints (`anyspeech/zipa-small-crctc-500k`)**: Provide credit to the ZIPA authors (`anyspeech`), link to [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), and note any quantization or pruning changes.
2. **SpeechOcean762 (`OpenSLR SLR101` / `mispeech/speechocean762`)**: Cite Junbo Zhang et al., *Proc. Interspeech 2021*, *"speechocean762: An Open-Source Non-native English Speech Corpus For Pronunciation Assessment"*.

---

## 4. Open-Core Boundary (Public vs. Private)

| Layer | Public Open-Core (`Apache-2.0`) | Private Commercial Moat (`WinkLingo`) |
| --- | --- | --- |
| **Local Runtime & Models** | `WinkDOM` (`34.20 KB`), `WinkSense-v4` (`220.72 KB`), `Ettin-17M / 32M / 68M v8 INT4` (`10.5 / 19.9 / 43.2 MiB`), `WinkIntent v5 INT8` (`112.9 MiB`), `WinkPronounce v3` (`511.4 KB`), tokenizers, zero-PyTorch Python demo | Production serving indexes, multi-sense cinematic alignment, continuous user-feedback tuning |
| **Evaluation & Benchmarks** | 200-sentence strict holdout benchmark (`demo/holdout_200.jsonl`), 31 hard representative cases, multi-CPU benchmark JSON (`benchmarks/cpu_benchmarks.json`) | 1.89M curated movie/TV dialogue clips, bilingual subtitle corpus, personal FSRS memory graphs |
| **Operations & Security** | Clean, zero-secret, self-contained repository and SHA-256 verified GitHub Release `v2.0.0` | Production backend APIs, user accounts, billing, WAF rules, cloud infrastructure |

---

## 5. Automated Pre-Release Security & License Scan

Before publishing `v2.0.0`, automated checks verified:
- **Upstream HF model license audit**: `jhu-clsp/ettin-encoder-17m` (`mit`), `jhu-clsp/ettin-encoder-32m` (`mit`), `jhu-clsp/ettin-encoder-68m` (`mit`), `BAAI/bge-m3` (`mit`), `intfloat/multilingual-e5-small` (`mit`), `anyspeech/zipa-small-crctc-500k` (`cc-by-4.0`), `mispeech/speechocean762` (`apache-2.0`) -> **`0` violations**.
- **Repository security scan**:
  - Private keys, API tokens, emails, cookies, or PII: **`0 hits`**
  - Internal hostnames, internal IPs, or local filesystem paths: **`0 hits`**
  - Unapproved AGPL or ZIPA `-ns-` weight references or downloads: **`0 hits`** (listed only as excluded in `NOTICE` and `COMPLIANCE.md`).

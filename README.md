# WinkLang

Apache-2.0 · 10.5 MB local ONNX model · ~1.1 ms single-core CPU · Zero cloud APIs · Zero PyTorch

English | [简体中文](README.zh-CN.md) | [日本語](README.ja.md) | [Live Playground](https://nonacosa.github.io/winklang/) | [License Audit](COMPLIANCE.md)

WinkLang is a 10.5 MB local classifier that runs in about 1 millisecond on your laptop CPU or inside a browser extension. It answers one practical question for English reading and subtitle tools: **is the phrase in front of the user an idiom, slang, or shorthand that deserves a popup card, or is it ordinary literal English, source code, or another language where the tool should stay quiet?**

![WinkLang 3-Step Local Pipeline and Benchmark Overview](assets/winklang-overview.png)

## Four Examples You Can Judge in Two Seconds

Same words, opposite UI behavior:

| Phrase | Show a Popup Card | Stay Quiet (No Popup) |
| --- | --- | --- |
| `for good` | *"Maya moved to Lisbon **for good**."* (idiom: permanently) | *"Raised $40k **for good** causes."* (literal English) |
| `slapped` | *"The live brass arrangement absolutely **slapped**."* (slang: sounded amazing) | *"Owen **slapped** a mosquito on his arm."* (literal English) |
| `LGTM` | *"Left two tiny nits, otherwise **LGTM**."* (code review shorthand) | `const lgtm = reviews.every(r => r.state === 'APPROVED');` (source code) |
| `pour de bon` | *(Non-English text should never trigger English popups)* | *"Claire a ferme son atelier **pour de bon**."* (French) |

## How the 3-Step Local Pipeline Works

Everything runs locally with no network round-trip:

1. **WinkDOM (`34 KB`, `0.035 ms`)** strips menus, sidebars, cookie banners, and `<pre>`/`<code>` blocks before scanning text.
2. **WinkSense (`213 KB`, `0.06 ms`)** runs a fast linear check to clear straightforward cases right away.
3. **Ettin-17M (`10.5 MB`, `1.1 ms`)** reads the full sentence to tell idioms, slang, and tech abbreviations apart from literal English, source code, and non-English text.

## Try It Locally in 30 Seconds

Want to browse all 31 hard test pairs in your browser first? Open the [offline HTML playground](https://nonacosa.github.io/winklang/).

To run the real weights on your own CPU, install three lightweight packages (`onnxruntime`, `tokenizers`, `numpy`). No PyTorch, no GPU, and no API keys required:

```bash
pip install -r requirements.txt

# 1. Run the built-in 3-step demo (DOM filter -> fast gate -> 10.5 MB context model)
python3 demo/run_demo.py

# 2. Reproduce the 200-sentence blind test and CPU speed locally
python3 demo/run_demo.py --benchmark

# 3. Test any phrase and sentence of your own (~1.1 ms)
python3 demo/run_demo.py \
  --span "take it with a grain of salt" \
  --sentence "I would take that benchmark leak with a grain of salt until the code drops."
```

## Real Benchmark Numbers (200-Sentence Blind Test)

Most teams assume the quickest way to build a tiny local classifier is to label text with a 30B open model and distill those labels into a small encoder. We tested that exact workflow on a 200-sentence blind holdout (`demo/holdout_200.jsonl`, zero overlap with training data, including 31 tough minimal pairs, 26 tricky literal sentences, 16 source-code snippets, and 14 French sentences).

Blindly copying 30B labels made the small model much worse:

- **30B zero-shot (`Qwen3-30B-A3B-FP8`, `31.2 GB`)** scored `0.8476` Macro-F1. It got literal English twins right (`26/26`), but misfired on code identifiers (`7/16`) and French sentences (`10/14`).
- **Blindly distilling 30B labels into the 17M student (`10.3 MB`)** dropped Macro-F1 to `0.7901` (`25/31` tough pairs), and source-code silence fell apart to `1/16`.
- **Training the same 17M model on curated contrastive pairs (`10.5 MB`, bundled here)** reached `0.9455` Macro-F1 in `1.1 ms` on a single CPU thread (`+9.79` F1 over 30B, `+15.54` F1 over blind distillation), with `30/31` tough pairs, `25/26` tricky literals, `16/16` code silent, and `14/14` French silent.

| Model | Size | 200-Sentence Macro-F1 | 31 Tough Pairs | Literal (`26`) | Code (`16`) / French (`14`) | CPU Speed (1 thread) |
| --- | --- | --- | --- | --- | --- | --- |
| **Ettin-17M 4-bit ONNX (Bundled)** | **10.5 MB** | **0.9455** | **30 / 31** | **25 / 26** | **16/16 · 14/14** | **1.1 ms** |
| Qwen3-30B-A3B-FP8 (Zero-shot) | 31.2 GB | 0.8476 | 28 / 31 | 26 / 26 | 7/16 · 10/14 | Cloud A100 |
| Blind 30B Distillation into 17M | 10.3 MB | 0.7901 | 25 / 31 | 18 / 26 | 1/16 · 12/14 | 1.15 ms |
| **WinkSense Fast Filter (Bundled)** | **213 KB** | 0.8326 | 29 / 31 | 21 / 26 | 14/16 · 14/14 | **0.06 ms** |
| **WinkDOM Page Filter (Bundled)** | **34 KB** | 0.8880 (384 HTML) | — | — | — | **0.035 ms** |

Two practical notes worth sharing honestly:

1. **The one remaining miss (`30/31`)**: on *"the richest broth I have ever tasted, no cap"*, the bundled model tags `no cap` as an idiom instead of slang. It still triggers a helpful popup card, just under the neighboring label, and the case stays visible in the playground.
2. **How the model stays at 10.5 MB**: 76% of the base `ettin-encoder-17m` weights sit inside the token embedding table (`51.5 MB` in FP32). Block-wise 4-bit quantization compresses the full ONNX file 6.2x (from `64.5 MB` to `10.5 MB`) without the accuracy drop you get from naive per-tensor 8-bit quantization (`0.8685` F1).

### Optional Local Pronunciation Calibration

The repo also bundles `models/zipa_gop_calibration_v1.json` (`4.2 KB`). Paired with the commercial-safe `anyspeech/zipa-small-crctc-500k` phoneme model (`CC-BY-4.0`, `67.4 MB`) on SpeechOcean762, it reaches **Spearman `0.6827`** against human total pronunciation scores (`MAE 0.88`) in **`22.3 ms`** on CPU.

## What Is in This Repository

- `models/`: Bundled ONNX weights (`ettin_17m_int4.onnx`, `10.5 MB`), fast tokenizer, `winkdom_45kb.json`, `winksense_230kb.json`, and `zipa_gop_calibration_v1.json`.
- `demo/run_demo.py`: Zero-PyTorch local CPU runner and benchmark script.
- `demo/holdout_200.jsonl`: The 200-sentence blind test set used for every number above.
- `docs/index.html`: Self-contained interactive playground hosted on GitHub Pages.
- `COMPLIANCE.md` & `NOTICE`: Commercial license audit for every dependency and upstream weight.

## License and Who Built It

This repository is released under **Apache-2.0** (`LICENSE`, `NOTICE`). Every bundled weight and recommended companion tool uses permissive, commercial-safe licenses (`Apache-2.0`, `MIT`, `BSD-3-Clause`, or `CC-BY-4.0`). Copyleft and non-commercial checkpoints (`AGPL-3.0` wav2vec2 and `CC-BY-NC-SA-4.0` ZIPA `-ns-` weights) are explicitly excluded. See [COMPLIANCE.md](COMPLIANCE.md) for the full table.

WinkLang is the open-core local language engine built by **[WinkLingo](https://winklingo.com)** (also see our [1,574-Movie Speaking Speed Study](https://winklingo.com/en/data/movie-speaking-speed-study)). This repository gives you the complete local models, demo, and benchmark; WinkLingo pairs this engine with 1.89M movie dialogue clips, bilingual subtitle search, and spaced-repetition review.

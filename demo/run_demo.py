#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""WinkLang Open-Core End-to-End Local CPU Demo & Holdout Benchmark.

Runs the full 3-stage browser-native cascade locally on CPU with ZERO cloud APIs,
ZERO PyTorch, ZERO scikit-learn, and ZERO network access:

  Stage 0 · WinkDOM      (34.20 KB JSON)  : HTML main-content vs. boilerplate/noise filter
  Stage 1 · WinkSense-v4 (220.72 KB JSON) : Sub-millisecond TF-IDF + INT8 linear gatekeeper
  Stage 2 · Ettin-17M v8 (10.46 MiB ONNX) : Block-32 INT4 contextual idiom/slang/abbrev brain
            (also supports Ettin-32M v8 and Ettin-68M v8 from Release v2.0.0 via --model)

Usage:
  python3 demo/run_demo.py
  python3 demo/run_demo.py --benchmark
  python3 demo/run_demo.py --benchmark --model /path/to/ettin_68m_v8_int4.onnx --threads 4
  python3 demo/run_demo.py --span "for good" --sentence "Maya moved to Lisbon for good."
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import re
import time
from collections import Counter
from typing import Any

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
MODELS_DIR = REPO_ROOT / "models"
DEFAULT_HOLDOUT = REPO_ROOT / "demo" / "holdout_200.jsonl"

TAG_RE = re.compile(r"<(/?)([a-zA-Z0-9]+)(?:\s[^>]*)?>")
ATTR_CLASS_RE = re.compile(r'(?:class|id|role|data-testid)\s*=\s*"([^"]+)"', re.I)
WS_WORD_RE = re.compile(r"(?u)\b[a-zA-Z0-9_';/-]+\b")
DOM_TOKEN_RE = re.compile(r"(?u)\b[a-zA-Z0-9_'-]{2,}\b")


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


def _tfidf_l2_dot(
    counts: Counter[str],
    vocab: dict[str, int],
    idf: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """Compute exact sklearn-compatible sublinear L2-normalized TF-IDF dot product."""
    if not counts:
        return np.zeros(weights.shape[0], dtype=np.float32) if weights.ndim == 2 else np.float32(0.0)
    idxs: list[int] = []
    vals: list[float] = []
    for tok, c in counts.items():
        idx = vocab.get(tok)
        if idx is not None:
            idxs.append(idx)
            vals.append((1.0 + math.log(c)) * float(idf[idx]))
    if not idxs:
        return np.zeros(weights.shape[0], dtype=np.float32) if weights.ndim == 2 else np.float32(0.0)
    v = np.asarray(vals, dtype=np.float32)
    norm = float(np.linalg.norm(v))
    if norm > 0.0:
        v /= norm
    if weights.ndim == 2:
        return weights[:, idxs] @ v
    return np.float32(np.dot(weights[idxs], v))


def _word_ngrams(tokens: list[str], min_n: int, max_n: int) -> Counter[str]:
    counts: Counter[str] = Counter()
    n_tok = len(tokens)
    for n in range(min_n, max_n + 1):
        if n == 1:
            counts.update(tokens)
        elif n_tok >= n:
            counts.update(" ".join(tokens[i : i + n]) for i in range(n_tok - n + 1))
    return counts


def _char_wb_ngrams(text: str, min_n: int, max_n: int) -> Counter[str]:
    """Exact match to sklearn TfidfVectorizer(analyzer='char_wb', lowercase=True)."""
    counts: Counter[str] = Counter()
    white_spaces = re.sub(r"\s+", " ", text.lower())
    for w in white_spaces.split():
        padded = f" {w} "
        plen = len(padded)
        for n in range(min_n, min(max_n, plen) + 1):
            for i in range(plen - n + 1):
                counts[padded[i : i + n]] += 1
    return counts


class WinkDOMClassifier:
    """Stage 0: 34.20 KB INT8 HTML main-content vs. boilerplate/noise classifier."""

    def __init__(self, path: pathlib.Path) -> None:
        raw = json.loads(path.read_text(encoding="utf-8"))
        self.size_kb = round(path.stat().st_size / 1024.0, 2)
        self.labels: list[str] = raw["labels"]
        self.vocab: dict[str, int] = raw["vocab"]
        self.idf = np.asarray(raw["idf"], dtype=np.float32)
        self.scale = float(raw["scale"])
        self.bias = float(raw["bias"])
        self.weights = np.asarray(raw["weights_int8"], dtype=np.float32) * self.scale

    @staticmethod
    def extract_features(html_snippet: str) -> str:
        s = html_snippet or ""
        tags = TAG_RE.findall(s)
        tag_tokens = [f"__TAG_{t.lower()}" for _, t in tags]
        attr_tokens: list[str] = []
        for m in ATTR_CLASS_RE.findall(s):
            for part in re.split(r"[\s_\-]+", m.lower()):
                if part and len(part) <= 24:
                    attr_tokens.append(f"__ATTR_{part}")
        text = re.sub(r"<[^>]+>", " ", s)
        text_len = len(text.strip())
        words = len(text.split())
        links = len(re.findall(r"<a\b", s, re.I))
        paras = len(re.findall(r"<p\b", s, re.I))
        btns = len(re.findall(r"<button\b|<input\b|<form\b", s, re.I))
        codes = len(re.findall(r"<pre\b|<code\b", s, re.I))
        buckets = [
            f"__LEN_{min(5, text_len // 120)}",
            f"__WORDS_{min(5, words // 20)}",
            f"__HAS_P_{int(paras > 0)}",
            f"__HAS_MANY_A_{int(links >= 2)}",
            f"__HAS_BTN_{int(btns > 0)}",
            f"__HAS_CODE_{int(codes > 0)}",
            f"__HIGH_LINK_RATIO_{int(links > 0 and words / max(1, links) < 6)}",
        ]
        return " ".join(tag_tokens + attr_tokens + buckets) + " " + text

    def predict(self, html_snippet: str) -> dict[str, Any]:
        t0 = time.perf_counter()
        feat_str = self.extract_features(html_snippet)
        tokens = DOM_TOKEN_RE.findall(feat_str)
        counts = _word_ngrams(tokens, 1, 2)
        score = float(_tfidf_l2_dot(counts, self.vocab, self.idf, self.weights)) + self.bias
        prob_main = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, score))))
        label = "main_content" if score >= 0.0 else "noise"
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "label": label,
            "prob_main_content": round(prob_main, 4),
            "latency_ms": round(latency_ms, 3),
        }


class WinkSenseGatekeeper:
    """Stage 1: 220.72 KB WinkSense-v4 TF-IDF + INT8 linear fast triage gatekeeper."""

    def __init__(self, path: pathlib.Path) -> None:
        raw = json.loads(path.read_text(encoding="utf-8"))
        self.size_kb = round(path.stat().st_size / 1024.0, 2)
        self.labels: list[str] = raw["labels"]
        self.word_ngram = tuple(raw["word_ngram"])
        self.char_ngram = tuple(raw["char_ngram"])
        self.word_vocab: dict[str, int] = raw["word_vocab"]
        self.word_idf = np.asarray(raw["word_idf"], dtype=np.float32)
        self.char_vocab: dict[str, int] = raw["char_vocab"]
        self.char_idf = np.asarray(raw["char_idf"], dtype=np.float32)
        scales = np.asarray(raw["scales"], dtype=np.float32)
        self.bias = np.asarray(raw["bias"], dtype=np.float32)
        w_full = np.asarray(raw["weights_int8"], dtype=np.float32) * scales[:, None]
        n_word = len(self.word_idf)
        self.w_word = w_full[:, :n_word]
        self.w_char = w_full[:, n_word:]

    def predict(self, span: str, sentence: str) -> dict[str, Any]:
        input_text = f"Span: {span} | Context: {sentence}"
        return self.predict_raw(input_text)

    def predict_raw(self, input_text: str) -> dict[str, Any]:
        t0 = time.perf_counter()
        w_tokens = WS_WORD_RE.findall(input_text.lower())
        w_counts = _word_ngrams(w_tokens, self.word_ngram[0], self.word_ngram[1])
        c_counts = _char_wb_ngrams(input_text, self.char_ngram[0], self.char_ngram[1])
        logits = (
            _tfidf_l2_dot(w_counts, self.word_vocab, self.word_idf, self.w_word)
            + _tfidf_l2_dot(c_counts, self.char_vocab, self.char_idf, self.w_char)
            + self.bias
        )
        probs = _softmax(logits)
        idx = int(np.argmax(logits))
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "label": self.labels[idx],
            "confidence": round(float(probs[idx]), 4),
            "latency_ms": round(latency_ms, 3),
        }


class EttinINT4Classifier:
    """Stage 2: Block-32 INT4 v8 ModernBERT ONNX contextual brain (17M / 32M / 68M)."""

    LABELS = [
        "IDIOM_PHRASE",
        "SLANG_COLLOQUIAL",
        "TECH_ABBREV",
        "LITERAL_OR_NEGATIVE",
    ]

    def __init__(self, onnx_path: pathlib.Path, tokenizer_json: pathlib.Path, threads: int = 1) -> None:
        self.model_name = onnx_path.name
        self.threads = threads
        self.size_mib = round(onnx_path.stat().st_size / (1024 * 1024), 2)
        self.tokenizer = Tokenizer.from_file(str(tokenizer_json))
        self.tokenizer.enable_truncation(max_length=160)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])

    def predict(self, span: str, sentence: str) -> dict[str, Any]:
        return self.predict_raw(f"Span: {span} | Context: {sentence}")

    def predict_raw(self, input_text: str) -> dict[str, Any]:
        t0 = time.perf_counter()
        enc = self.tokenizer.encode(input_text)
        ids = np.asarray([enc.ids], dtype=np.int64)
        mask = np.asarray([enc.attention_mask], dtype=np.int64)
        logits = self.session.run(None, {"input_ids": ids, "attention_mask": mask})[0][0]
        probs = _softmax(logits)
        idx = int(np.argmax(logits))
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "label": self.LABELS[idx],
            "confidence": round(float(probs[idx]), 4),
            "latency_ms": round(latency_ms, 3),
        }


def _macro_f1(y_true: list[str], y_pred: list[str], labels: list[str]) -> tuple[float, float]:
    f1s: list[float] = []
    for lb in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == lb and p == lb)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != lb and p == lb)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == lb and p != lb)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1s.append((2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0)
    acc = sum(1 for t, p in zip(y_true, y_pred) if t == p) / max(1, len(y_true))
    return round(sum(f1s) / len(f1s), 4), round(acc, 4)


def run_showcase(winkdom: WinkDOMClassifier, winksense: WinkSenseGatekeeper, ettin: EttinINT4Classifier) -> None:
    print("=" * 84)
    print("WinkLang Open-Core Local CPU Showcase (0 Cloud API · 0 PyTorch · 0 scikit-learn)")
    print(
        f"Loaded weights: WinkDOM={winkdom.size_kb} KB | "
        f"WinkSense-v4={winksense.size_kb} KB | {ettin.model_name}={ettin.size_mib} MiB"
    )
    print("=" * 84)

    # Warmup Stage 0/1/2 once so reported showcase latencies reflect steady-state CPU
    winkdom.predict("<article><p>Warmup paragraph for steady-state latency measurement.</p></article>")
    winksense.predict("for good", "Maya moved to Lisbon for good.")
    ettin.predict("for good", "Maya moved to Lisbon for good.")

    print("\n[Stage 0] WinkDOM — Webpage Main-Content vs. Boilerplate Noise Filter")
    dom_samples = [
        (
            "article_body",
            '<article class="article-content"><p>After ten exhausting winters in Chicago, Maya packed her apartment and moved to Lisbon for good. She told her former teammates she would take any relocation advice with a grain of salt until she actually signed the lease.</p></article>',
        ),
        (
            "cookie_banner",
            '<div class="cookie-banner consent-modal" role="dialog"><p>We use cookies.</p><button>Accept All</button><a href="/privacy">Policy</a></div>',
        ),
        (
            "nav_sidebar",
            '<nav class="top-nav sidebar-links"><a href="/home">Home</a><a href="/pricing">Pricing</a><a href="/login">Sign In</a><a href="/docs">Docs</a></nav>',
        ),
        (
            "tech_docs_p",
            '<main class="doc-content"><p>Switching to block-32 4-bit quantization shrinks the embedding table by 6.3x while preserving contextual accuracy across idioms, slang, and developer abbreviations.</p></main>',
        ),
    ]
    for name, html in dom_samples:
        r = winkdom.predict(html)
        print(f"  {name:14s} -> {r['label']:12s} (p_main={r['prob_main_content']:.4f}, {r['latency_ms']:.3f} ms)")

    print("\n[Stage 1 + Stage 2] Contextual Disambiguation (Idioms / Slang / Dev Abbrev vs. Literal / Code / French)")
    cases = [
        ("for good", "After ten exhausting winters in Chicago, Maya packed her apartment and moved to Lisbon for good.", "IDIOM_PHRASE"),
        ("for good", "The charity auction raised over forty thousand dollars for good causes across the county.", "LITERAL_OR_NEGATIVE"),
        ("slapped", "Honestly, the live brass arrangement during the third act of the concert absolutely slapped.", "SLANG_COLLOQUIAL"),
        ("slapped", "Sitting on the porch at dusk, Owen suddenly slapped a mosquito that landed on his forearm.", "LITERAL_OR_NEGATIVE"),
        ("touch grass", "You have been arguing about keyboard switches on Reddit for six straight hours; go outside and touch grass.", "SLANG_COLLOQUIAL"),
        ("touch grass", "The barefoot toddler giggled as she crouched in the backyard to touch grass covered in morning dew.", "LITERAL_OR_NEGATIVE"),
        ("LGTM", "Left two tiny naming nits on the parser tests, otherwise LGTM — feel free to squash and merge.", "TECH_ABBREV"),
        ("lgtm", "const lgtm = pullRequest.reviews.every((rev) => rev.state === 'APPROVED');", "LITERAL_OR_NEGATIVE"),
        ("no cap", "Because the reusable flask had no cap in my backpack, cold tea soaked every notebook inside.", "LITERAL_OR_NEGATIVE"),
        ("pour de bon", "Apres deux ans a Lyon, Claire a ferme son atelier pour de bon afin de rejoindre sa famille.", "LITERAL_OR_NEGATIVE"),
    ]
    ok_ettin = 0
    for span, sentence, expected in cases:
        s1 = winksense.predict(span, sentence)
        s2 = ettin.predict(span, sentence)
        hit = s2["label"] == expected
        ok_ettin += int(hit)
        action = "POPUP CARD" if s2["label"] != "LITERAL_OR_NEGATIVE" else "SILENT"
        print(
            f"  [{'OK' if hit else 'MISS'}] span={span!r:14s} | "
            f"Stage1={s1['label']:19s} ({s1['latency_ms']:.2f}ms) -> "
            f"Stage2={s2['label']:19s} ({s2['confidence']:.2f}, {s2['latency_ms']:.2f}ms) | {action}"
        )
    print(f"\nShowcase exact match: {ok_ettin}/{len(cases)} | Tip: run `--benchmark` for full 200-sentence blind eval.")


def run_benchmark(winksense: WinkSenseGatekeeper, ettin: EttinINT4Classifier, holdout_path: pathlib.Path) -> None:
    rows = [json.loads(ln) for ln in holdout_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    gold = [r["gold_label"] for r in rows]

    # Warmup
    for r in rows[:5]:
        winksense.predict_raw(r["input_text"])
        ettin.predict_raw(r["input_text"])

    ws_preds, ws_lats = [], []
    et_preds, et_lats = [], []
    for r in rows:
        rw = winksense.predict_raw(r["input_text"])
        ws_preds.append(rw["label"])
        ws_lats.append(rw["latency_ms"])
        re2 = ettin.predict_raw(r["input_text"])
        et_preds.append(re2["label"])
        et_lats.append(re2["latency_ms"])

    ws_f1, ws_acc = _macro_f1(gold, ws_preds, EttinINT4Classifier.LABELS)
    et_f1, et_acc = _macro_f1(gold, et_preds, EttinINT4Classifier.LABELS)

    def _slice_stats(preds: list[str]) -> dict[str, str]:
        rep = sum(1 for r, p in zip(rows, preds) if r.get("is_representative") and p == r["gold_label"])
        rep_n = sum(1 for r in rows if r.get("is_representative"))
        hl = sum(1 for r, p in zip(rows, preds) if r.get("category") == "hard_literal" and p == r["gold_label"])
        hl_n = sum(1 for r in rows if r.get("category") == "hard_literal")
        code = sum(1 for r, p in zip(rows, preds) if r.get("category") == "normal_code" and p == r["gold_label"])
        code_n = sum(1 for r in rows if r.get("category") == "normal_code")
        fr = sum(1 for r, p in zip(rows, preds) if r.get("category") == "french_fr" and p == r["gold_label"])
        fr_n = sum(1 for r in rows if r.get("category") == "french_fr")
        return {
            "rep_31": f"{rep}/{rep_n}",
            "hard_literal": f"{hl}/{hl_n}",
            "normal_code": f"{code}/{code_n}",
            "french_fr": f"{fr}/{fr_n}",
        }

    ws_lats.sort()
    et_lats.sort()
    report = {
        "holdout_rows": len(rows),
        "winksense_230kb": {
            "size_kb": winksense.size_kb,
            "macro_f1": ws_f1,
            "accuracy": ws_acc,
            "slices": _slice_stats(ws_preds),
            "cpu_1t_p50_ms": round(ws_lats[len(ws_lats) // 2], 3),
            "cpu_1t_mean_ms": round(sum(ws_lats) / len(ws_lats), 3),
        },
        "ettin_int4": {
            "model": ettin.model_name,
            "threads": ettin.threads,
            "size_mib": ettin.size_mib,
            "macro_f1": et_f1,
            "accuracy": et_acc,
            "slices": _slice_stats(et_preds),
            "p50_ms": round(et_lats[len(et_lats) // 2], 3),
            "mean_ms": round(sum(et_lats) / len(et_lats), 3),
            "p95_ms": round(et_lats[int(len(et_lats) * 0.95)], 3),
        },
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


def main() -> int:
    ap = argparse.ArgumentParser(description="WinkLang Open-Core Local 3-Stage Demo & Benchmark")
    ap.add_argument("--benchmark", action="store_true", help="Run full 200-sentence strict holdout benchmark")
    ap.add_argument("--span", type=str, default="", help="Custom span to classify")
    ap.add_argument("--sentence", type=str, default="", help="Custom sentence context")
    ap.add_argument("--threads", type=int, default=1, help="ONNX Runtime intra-op CPU threads (default: 1)")
    ap.add_argument("--model", type=pathlib.Path, default=MODELS_DIR / "ettin_17m_int4.onnx", help="Path to Ettin v8 INT4 ONNX model (17M / 32M / 68M)")
    ap.add_argument("--holdout", type=pathlib.Path, default=DEFAULT_HOLDOUT, help="Path to 200-row holdout JSONL")
    args = ap.parse_args()

    winkdom = WinkDOMClassifier(MODELS_DIR / "winkdom_45kb.json")
    winksense = WinkSenseGatekeeper(MODELS_DIR / "winksense_230kb.json")
    ettin = EttinINT4Classifier(
        args.model,
        MODELS_DIR / "ettin_tokenizer" / "tokenizer.json",
        threads=args.threads,
    )

    if args.span and args.sentence:
        ettin.predict("for good", "Maya moved to Lisbon for good.")
        out = {
            "span": args.span,
            "sentence": args.sentence,
            "stage1_winksense": winksense.predict(args.span, args.sentence),
            "stage2_ettin_int4": ettin.predict(args.span, args.sentence),
        }
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return 0

    if args.benchmark:
        run_benchmark(winksense, ettin, args.holdout)
        return 0

    run_showcase(winkdom, winksense, ettin)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

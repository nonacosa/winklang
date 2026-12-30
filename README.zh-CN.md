# WinkLang v2.0.0

Apache-2.0 协议 · 34 KB 至 113 MiB 本地 CPU 模型 · JS 0.02 ms / ONNX 0.89–12.1 ms · 无需云端 API · 无需 PyTorch

[English](README.md) | 简体中文 | [日本語](README.ja.md) | [在线试玩（免安装）](https://nonacosa.github.io/winklang/) | [Release v2.0.0 完整权重](https://github.com/nonacosa/winklang/releases/tag/v2.0.0) | [商用协议审计](COMPLIANCE.md)

WinkLang 是一套跑在本地 CPU 或浏览器里的轻量语言模型，专门解决英语阅读、字幕助手、多语种表达检索和口语发音评分里的实际问题。不需要显卡，不需要 PyTorch，也不发任何收费 API 请求。

![WinkLang v2.0.0 架构与双 CPU 实测总览](assets/winklang-overview.png)

## 每个模型做什么（配真实使用场景）

v2.0.0 一共包含 5 组模型，各自负责一个明确环节。

### 1. WinkDOM（`34.2 KB` JSON，已随仓附带）
在扫描网页英文前，先把导航栏、Cookie 弹窗、侧边栏和 `<pre>`/`<code>` 代码块过滤掉，只保留正文。
- **真实例子**：留下 `<article><p>Maya moved to Lisbon for good.</p></article>`（正文），直接丢掉 `<div class="cookie-banner"><button>Accept All</button></div>`（噪音）。
- **实测效果**：384 段真实网页 HTML 片段上 Macro-F1 `0.8880`。

### 2. WinkSense-v4（`220.7 KB` JSON，已随仓附带）
用纯 JavaScript 或 NumPy 跑的 TF-IDF + INT8 线性初筛模型。在浏览器里 20 微秒就能筛掉一眼看穿的普通句子，省得每次都唤醒神经网络。
- **真实例子**：看到代码评审里的 `"Left two tiny nits, otherwise LGTM"` 直接判 `TECH_ABBREV`；看到 `"raised $40k for good causes"` 直接放行字面意思，不乱弹窗。
- **实测效果**：200 句盲测 Macro-F1 `0.8410`，31 组高难双义对通过 `30/31`（唯一错的那条是字面“拍蚊子” `slapped a mosquito`，交给下一级 Ettin 就能纠回来）。

### 3. Ettin-17M / 32M / 68M v8 INT4（`10.5` / `19.9` / `43.2 MiB` ONNX）
读完整句语境，把真正需要解释的英语习语、俚语、开发者缩写，和普通字面意思、程序代码、外语彻底分开。3 个尺寸在 31 组高难对上全部拿到 **`31/31` 满分**，代码 `16/16` 零误弹，法语 `14/14` 零误弹。

| 词组 | 该弹窗解释 | 应该安静闭嘴 |
| --- | --- | --- |
| `for good` | *"Maya moved to Lisbon **for good**."*（习语：永久搬走） | *"Raised $40k **for good** causes."*（普通字面意思：公益事业） |
| `slapped` | *"The live brass arrangement absolutely **slapped**."*（俚语：太好听了） | *"Owen **slapped** a mosquito on his arm."*（字面意思：拍蚊子） |
| `LGTM` | *"Left two tiny nits, otherwise **LGTM**."*（代码评审缩写） | `const lgtm = reviews.every(r => r.state === 'APPROVED');`（程序变量） |
| `pour de bon` | *(非英语句子，不弹英语卡片)* | *"Claire a ferme son atelier **pour de bon**."*（法语句子） |

按硬件预算挑尺寸即可：
- **Ettin-17M v8 INT4（`10.46 MiB`，随仓附带）**：Macro-F1 `0.9471`，`31/31`。适合浏览器插件和轻量客户端。
- **Ettin-32M v8 INT4（`19.86 MiB`，Release `v2.0.0`）**：Macro-F1 `0.9520`，`31/31`，26 句易混字面句全对（`26/26`）。适合桌面端和边缘节点。
- **Ettin-68M v8 INT4（`43.21 MiB`，Release `v2.0.0`）**：Macro-F1 `0.9703`，`31/31`，字面 `26/26`、技术缩写 `44/44`、代码 `16/16`、法语 `14/14`。适合后端纯 CPU 服务。

### 4. WinkIntent v5（`112.9 MiB` INT8 ONNX，Release `v2.0.0`）
支持 5 种语言（简中、繁中、日语、西班牙语、英语）的口语意图检索引擎。用 `BAAI/bge-m3` 蒸馏到 `intfloat/multilingual-e5-small`，输出 384 维单位向量。
- **真实例子**：用户用母语输入 `"query: 别太当真，听听就好"`、`"query: あまり真に受けないで"` 或 `"query: tómatelo con calma"`，直接搜出地道英文表达 `"take it with a grain of salt"`。
- **盲测实测**：
  - 128 条中/日隐藏词面检索集：**MRR `0.7901`**（Top-1 `72.7%`，Top-5 `86.7%`；中文 `0.8234`，日语 `0.7080`，相比原始 E5-small 零样本的 `0.5764` 提升明显）。
  - 200 条西班牙语搜纯英文表达盲测集：**MRR `0.5415`**（Top-5 `66.0%`，原始 E5-small 零样本仅 `0.2327`）。

### 5. WinkPronounce v3（`511.4 KB` ONNX 评分头，已随仓附带）
基于可商用音素模型 `anyspeech/zipa-small-crctc-500k`（`CC-BY-4.0`）提取的 96 维声学/韵律特征，一次输出 5 个 0 到 10 分的口语维度：准确度、流利度、韵律、完整度、总分。
- **真实例子**：学习者跟读一句英文，ZIPA 编码器先算音素概率与时长特征（Apple M6 4 线程 INT8 CPU 中位数 `22.3 ms`），接着 `head_d_pronunciation_v3.onnx` 用 `0.014 ms` 给出 5 项评分。
- **SpeechOcean762 测试集实测（2,500 条非母语录音）**：
  - **总分**：Pearson `r = 0.7637`，Spearman `rho = 0.7321`，MAE `0.74`（对比 v1 的 `rho = 0.6827` / MAE `0.88`）。
  - **准确度**：`r = 0.7442` / `rho = 0.7046` · **流利度**：`r = 0.7904` / `rho = 0.7747` · **韵律**：`r = 0.7794` / `rho = 0.7628`。

## 双平台真实 CPU 性能表与选型建议

下表全部数字均为 **`batch = 1`** 的实机测量结果（完整原始日志见 [benchmarks/cpu_benchmarks.json](benchmarks/cpu_benchmarks.json)）：
- **笔记本 CPU**：`Apple M6`（12 核：2 超大核 + 4 性能核 + 6 能效核，ARM64），ONNX Runtime `1.32.0`（`CPUExecutionProvider`），Node.js `v26.13.0`，Python `3.12.14`。
- **服务器 CPU**：`Intel Xeon E3-1270 v6 @ 3.80GHz`（4 核 8 线程，x86_64 Kaby Lake，无 AVX-512），ONNX Runtime `1.21.0`（`CPUExecutionProvider`），Node.js `v20.19.5`，Python `3.11.18`。

| 模型 | 体积 | 实测指标 | 输入长度（`batch=1`） | Apple M6 `1T` p50 / p95 | Apple M6 `4T` p50 / p95 | Xeon E3-1270 v6 `1T` p50 / p95 | Xeon E3-1270 v6 `4T` p50 / p95 | 推荐部署场景 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **WinkDOM** (`winkdom_45kb.json`) | `34.2 KB` | `0.8880` F1（384 网页片段） | 4 段 HTML（均长 196 字符） | `0.0045 / 0.0072 ms` (JS)<br>`0.014 / 0.019 ms` (Py) | - | `0.019 / 0.037 ms` (JS)<br>`0.062 / 0.089 ms` (Py) | - | 浏览器内容脚本 |
| **WinkSense-v4** (`winksense_230kb.json`) | `220.7 KB` | `0.8410` F1 · `30/31` | 200 句盲测（均长 18.6 词） | `0.020 / 0.026 ms` (JS)<br>`0.043 / 0.052 ms` (Py) | - | `0.043 / 0.068 ms` (JS)<br>`0.161 / 0.202 ms` (Py) | - | 浏览器毫秒前筛 |
| **Ettin-17M v8 INT4** (`ettin_17m_int4.onnx`) | `10.46 MiB` | `0.9471` F1 · `31/31` | 200 句（21–42 tok，p50 `27`） | `1.11 / 1.31 ms` | `0.89 / 1.13 ms` | `4.28 / 6.09 ms` | `2.22 / 3.33 ms` | 插件 WASM / 笔记本 |
| **Ettin-32M v8 INT4** (Release `v2.0.0`) | `19.86 MiB` | `0.9520` F1 · `31/31` | 200 句（21–42 tok，p50 `27`） | `2.39 / 2.99 ms` | `1.92 / 2.49 ms` | `11.60 / 15.40 ms` | `4.70 / 7.37 ms` | 桌面端 / 边缘节点 |
| **Ettin-68M v8 INT4** (Release `v2.0.0`) | `43.21 MiB` | `0.9703` F1 · `31/31` | 200 句（21–42 tok，p50 `27`） | `10.49 / 13.34 ms` | `9.61 / 12.02 ms` | `31.69 / 42.84 ms` | `12.10 / 15.10 ms` | 纯 CPU 后端主力 |
| **WinkIntent v5 INT8** (Release `v2.0.0`) | `112.89 MiB` | `0.7901` MRR（`ja 0.708`, `es 0.542`） | 5 语查询（p50 `13` tok）<br>定长 `24` tok / `32` tok | `1.53 / 2.06 ms`<br>`2.57 ms` / `3.21 ms` | `1.04 / 1.31 ms`<br>`1.58 ms` / `1.94 ms` | `6.01 / 7.56 ms`<br>`9.49 ms` / `12.17 ms` | `3.12 / 4.36 ms`<br>`4.37 ms` / `5.56 ms` | 检索服务 / 本地索引 |
| **WinkPronounce v3** (`head_d_pronunciation_v3.onnx`) | `511.4 KB` | 总分 `r=0.7637`, `rho=0.7321` | `float32[1, 96]` 特征（仅评分头） | `0.014 / 0.014 ms` | `0.011 / 0.014 ms` | `0.033 / 0.047 ms` | `0.043 / 0.057 ms` | 端侧 / CPU 接口（`1T`） |

几点如实说明：
1. **口语评分完整耗时**：`WinkPronounce v3` 本身只要 `0.014 ms`（M6）或 `0.033 ms`（Xeon）。算上上游 `anyspeech/zipa-small-crctc-500k` INT8 声学编码器（Apple M6 4 线程 CPU 中位数 **`22.3 ms`**，`mean_rtf = 0.0067`），整条链路依然远快于实时语音。这个 511 KB 的小头直接用 `1T` 跑最快，在 Xeon 上开 `4T` 反而会多出线程唤醒开销。
2. **分词耗时**：上表 ONNX 耗时为纯 `session.run`；Python 里加上 `tokenizers` 分词只多约 `0.025–0.035 ms`（Apple M6 上 `Ettin-17M` 单线程端到端 p50 为 `1.13 ms`）。
3. **ARM64 与 x86_64 浮点细微差异**：`Ettin-17M v8 INT4` 在 x86_64 ORT 1.21.0 上为 `0.9471` Macro-F1（`31/31`），在 Apple M6 ARM64 ORT 1.32.0 上因 1 个边界句子的 INT4 舍入差异为 `0.9469`（准确率同为 `0.9450`，高难对同为 `31/31`）。
4. **为什么不直接拿 30B 标签蒸馏**：在同一份 200 句盲测集（`demo/holdout_200.jsonl`）上，`Qwen3-30B-A3B-FP8`（`31.2 GB`）零样本得分 `0.8476`（代码防误弹 `7/16`、法语 `10/14`）；把 30B 标签直接盲目蒸馏给 17M 小模型反而跌到 `0.7901`（代码掉到 `1/16`）。用精校对比样本训练后，`Ettin-17M` 达到 `0.9471`（比 30B 高 `+9.95`），`Ettin-68M` 达到 `0.9703`（比 30B 高 `+12.27`）。

### 怎么按机器选模型
- **Chrome MV3 / Safari 浏览器插件**：默认内置 `WinkDOM`（`34 KB`）+ `WinkSense-v4`（`221 KB`）纯 JS 跑前两关（加起来约 `0.025 ms`）；遇到低置信度句子再走 OPFS 缓存的 `Ettin-17M v8 INT4`（`10.5 MiB`，`onnxruntime-web`）。
- **桌面客户端 / 笔记本本地运行**：`Ettin-17M`（M6 4T `0.89 ms`）或 `Ettin-32M`（M6 4T `1.92 ms`，易混字面 `26/26` 全对）。
- **普通 4 核纯 CPU 服务器（如老款 Xeon E3-1270 v6）**：语境判定上 `Ettin-68M` 4 线程（`12.1 ms` p50，约 81 QPS），多语种检索上 `WinkIntent v5` 4 线程（`3.1–4.4 ms` p50，215–304 QPS），完全不需要 GPU。

## 30 秒上手

### 1. Python 本地跑随仓模型（零 PyTorch）

```bash
pip install -r requirements.txt

# 跑内置三步级联演示（WinkDOM -> WinkSense-v4 -> Ettin-17M v8）
python3 demo/run_demo.py

# 本地复现 200 句盲测分数与耗时
python3 demo/run_demo.py --benchmark

# 随便测一个英文词组和句子（Apple M6 约 1.1 ms）
python3 demo/run_demo.py \
  --span "take it with a grain of salt" \
  --sentence "I would take that hardware leak with a grain of salt until real benchmarks drop."
```

### 2. 浏览器 / Node.js 纯 JS 跑 `WinkSense-v4`

`models/winkdom_45kb.json` 和 `models/winksense_230kb.json` 是纯 JSON（含词表、IDF、INT8 权重与缩放系数），不依赖任何 WASM 或机器学习库：

```js
const model = await fetch('models/winksense_230kb.json').then(r => r.json());
// 启动时一次性反量化：w[c][i] = model.weights_int8[c][i] * model.scales[c]
// 对 `Span: ${span} | Context: ${sentence}` 算 word(1..2) 和 char_wb(3..5) 的 L2 归一化 TF-IDF，
// 与 w[c] 点积加 model.bias[c] 取最大值即可得到分类。
```

### 3. 从 Release `v2.0.0` 下载大尺寸模型并校验 SHA-256

大体积模型（`Ettin-32M`、`Ettin-68M`、`WinkIntent v5`）放在 [GitHub Release `v2.0.0`](https://github.com/nonacosa/winklang/releases/tag/v2.0.0)，保证 git clone 足够轻快：

```bash
RELEASE="https://github.com/nonacosa/winklang/releases/download/v2.0.0"

# 下载旗舰 Ettin-68M v8 INT4（43.2 MiB）并直接用 demo 脚本跑盲测
curl -LO "$RELEASE/ettin_68m_v8_int4.onnx"
python3 demo/run_demo.py --benchmark --model ettin_68m_v8_int4.onnx --threads 4

# 下载 5 语种检索模型 WinkIntent v5 INT8（112.9 MiB）与分词器（3.8 MiB）
curl -LO "$RELEASE/winkintent_v5_small_int8.onnx"
curl -LO "$RELEASE/winkintent_v5_tokenizer.tar.gz"
mkdir -p winkintent_tokenizer && tar -xzf winkintent_v5_tokenizer.tar.gz -C winkintent_tokenizer

# 用仓库自带清单核对 SHA-256
shasum -a 256 -c benchmarks/SHA256SUMS.txt --ignore-missing
```

调用 **WinkIntent v5**（输出 384 维单位向量）与 **WinkPronounce v3**（输出 5 项评分）：

```python
import numpy as np, onnxruntime as ort
from tokenizers import Tokenizer

# 1) WinkIntent v5 多语种口语意图向量
tok = Tokenizer.from_file("winkintent_tokenizer/tokenizer.json")
sess_b = ort.InferenceSession("winkintent_v5_small_int8.onnx", providers=["CPUExecutionProvider"])
enc = tok.encode("query: 别太当真，听听就好")
emb = sess_b.run(None, {
    "input_ids": np.asarray([enc.ids], dtype=np.int64),
    "attention_mask": np.asarray([enc.attention_mask], dtype=np.int64),
})[0][0]  # shape (384,)

# 2) WinkPronounce v3 语音评分头（511.4 KB 随仓文件）
sess_d = ort.InferenceSession("models/head_d_pronunciation_v3.onnx", providers=["CPUExecutionProvider"])
scores = sess_d.run(None, {"features": np.zeros((1, 96), dtype=np.float32)})[0][0]
# [accuracy, fluency, prosody, completeness, total]
```

## 开源协议与商用合规

本仓库和全部 WinkLang 权重采用 **Apache-2.0** 协议（见 [LICENSE](LICENSE)、[NOTICE](NOTICE)），全部上游基础模型和依赖均为可商用协议：
- **Apache-2.0**：WinkLang 运行脚本、`WinkDOM`、`WinkSense-v4`、`WinkPronounce v3`、`tokenizers`、`sherpa-onnx`。
- **MIT**：`jhu-clsp/ettin-encoder-{17m,32m,68m}`、`intfloat/multilingual-e5-small`、`BAAI/bge-m3`（仅离线蒸馏教师）、`onnxruntime` / `onnxruntime-web`。
- **BSD-3-Clause**：`numpy`。
- **CC-BY-4.0（需署名）**：可选语音编码器 `anyspeech/zipa-small-crctc-500k` 与 `mispeech/speechocean762` 评测集。
- **已明确排除**：零 `AGPL-3.0`（`OpenPronounce/wav2vec2-base-phones-en`），零禁止商用的 `CC-BY-NC-SA-4.0`（ZIPA `-ns-` 派生权重）。完整审计见 [COMPLIANCE.md](COMPLIANCE.md)。

WinkLang 是从英语学习平台 **[WinkLingo（眨眼英语）](https://winklingo.com)** 抽出来开源的本地语言引擎（另见我们的 [1,574 部电影语速研究](https://winklingo.com/en/data/movie-speaking-speed-study)）。

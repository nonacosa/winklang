# WinkLang

> **v6.0 Wave 1 更新（2026-12-28）：** 随包 `ettin_17m_int4.onnx` 升级为 **9,700 条零泄露对比金标 + FP32 分类头**（`Macro-F1: 0.9277 → 0.9455`，反超 30B **`+9.79 F1`**，`30/31` 代表难例，`hard_literal 25/26`，`代码 16/16`，`法语 14/14`，`CPU p50 = 1.097ms`，`10.46 MiB` INT4）。同步新增 `models/zipa_gop_calibration_v1.json`（CC-BY-4.0 `zipa-small-crctc-500k` + `speechocean762`，人类总分 **Spearman `0.6827`**，`22.3ms` CPU）。

> **在线交互式 Playground（零安装纯离线 HTML）：** [逐条对比 31 个难例 + 导出 6 张 16:9 宣传卡 →](https://nonacosa.github.io/winklang/)

**10.46 MiB 的 17M 小模型如何靠黄金对比集反超 30B FP8 零样本教师 +9.79 F1，并实锤揭穿「盲目大模型蒸馏」掉点 -15.6pt 的真相。**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Size](https://img.shields.io/badge/Ettin--17M_INT4_v6-10.46_MiB-047857.svg)](models/ettin_17m_int4.onnx)
[![Latency](https://img.shields.io/badge/CPU_p50-1.097_ms-D97706.svg)](demo/run_demo.py)
[![Compliance](https://img.shields.io/badge/AGPL_%2F_NC-0_Hits-047857.svg)](COMPLIANCE.md)

[English](README.md) | 简体中文 | [日本語](README.ja.md) | [商用合规与协议审计](COMPLIANCE.md) | [NOTICE](NOTICE)

![WinkLang Open-Core 架构与 Wave 0 反转实测](assets/winklang-architecture.svg)

---

## 核心反转发现：黄金对比集小模型反杀 30B 零样本，盲目蒸馏反掉 15.6 分

做浏览器本地英语阅读助手时，行业里最常见的直觉是：先拿一个 30B 级开源大模型自动打标，再直接硬蒸馏给 17M 小模型。

我们在真实 NVIDIA A100 上跑了一次极低成本的 Wave 0 金丝雀对照实验（仅耗 **`1.08 CU`**，`Qwen/Qwen3-30B-A3B-Instruct-2507-FP8` 跑出 **`40,831 tok/s`**，15.28 秒标完 1,000 句），并在同一份 **200 句严格留出盲测集**（训练集 0 重叠，含 31 条双义难例、16 条代码负例、14 条法语负例）上正面交锋。

**真实数据彻底反转了直觉：**

1. **30B FP8 零样本教师仅 `Macro-F1 = 0.8476`**：虽然它在字面英文双义题上拿到 `26/26`，但遇到 `const lgtm = ...` 这种正常代码变量误判严重（代码负例仅 **`7/16`**），法语 `pour de bon` 也频繁误触发（**`10/14`**）。
2. **盲信 30B 硬蒸馏暴跌 `-15.6pt`**：把 30B 的带噪硬标签直接灌给 `Ettin-17M` 后，小模型反而把教师的系统偏差放大了。INT8 (`53.64 MiB`) 跌到 **`0.8185`**，INT4 (`10.25 MiB`) 更是跌穿至 **`0.7901`**（31 代表例掉到 **`25/31`**，代码防误弹直接崩到 **`1/16`**），比同条件黄金集直训参考（`0.9465`）足足暴跌 **`-15.6pt`**。
3. **黄金对比集直训 17M 小模型全线反杀（反超 30B 最高 `+9.0 ~ +9.9 F1`）**：同样是 17M 参数的 `jhu-clsp/ettin-encoder-17m`（MIT），改用「习语 vs 字面最小对比对 + 代码/非英语负锚点」直接训练后：
   - A100 同源 800 条黄金参考（FP32）高达 **`0.9465`**（反超 30B **`+9.9 F1`**）；
   - 本地 8,000 条均衡对比集峰值（`v5.2` Block-32 INT4，`10.25 MiB`）达 **`0.9375`**（反超 30B **`+9.0 F1`**，`30/31` 代表例，`1.13 ms`）；
   - 本仓库随包附带的 **`v6.0` Block-32 INT4 + FP32 头版本**（`models/ettin_17m_int4.onnx`，`10.46 MiB`）实测 **`0.9455`**（反超 30B **`+9.79 F1`**，反超盲目蒸馏 **`+15.54 F1`**，**`30/31` 代表难例、`25/26` 极难字面、代码 `16/16` 零误弹、法语 `14/14` 零误弹**，单核 CPU **`1.097 ms`**）。

**工程结论**：端侧小模型胜负不在教师参数量，而在对比数据校准。跳过负样本锚定与一致性过滤，盲目把大模型硬标签喂给小模型只会放大偏见。

---

## 实测对比总表（同一 200 句严格留出盲测）

标有 **随包实测** 的权重已全部打包在 `models/` 中，clone 后运行 `python3 demo/run_demo.py --benchmark` 即可在 2 秒内零密钥复现精确数字。

| 模型 / 实验方案 | 监督来源 | 格式与体积 | 200 盲测 Macro-F1 | 相对 30B 差值 | 31 难例代表表 | 极难字面 (`26`) | 代码 (`16`) / 法语 (`14`) | 单核 CPU p50 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `Qwen3-30B-A3B-FP8`（Wave 0 A100） | 零样本教师（`40,831 tok/s`, `15.28s`, `1.08 CU`） | `31.20 GB` FP8 | `0.8476` | 基线 | `28 / 31` | `26 / 26` | `7/16` · `10/14` | 云端 A100 |
| `Ettin-17M` INT4（盲目 30B 蒸馏） | 30B 硬标签（800 句） | `10.25 MiB` INT4 | **`0.7901`** | **`-5.75`（较金标参考 `-15.6pt`）** | `25 / 31` | `18 / 26` | **`1/16`** · `12/14` | `1.15 ms` |
| `Ettin-17M` INT8（盲目 30B 蒸馏） | 30B 硬标签（800 句） | `53.64 MiB` INT8 | `0.8185` | `-2.91` | `28 / 31` | `23 / 26` | `3/16` · `14/14` | `0.82 ms` (VM) |
| `Ettin-17M` FP32（A100 金标参考） | 800 条人工金标 | PyTorch FP32 | **`0.9465`** | **`+9.89 F1`** | `27 / 31` | `17 / 26` | `16/16` · `14/14` | A100 参考 |
| `Ettin-17M` INT4（`v5.2` 峰值） | 8,000 条均衡对比金标 | `10.25 MiB` INT4 | **`0.9375`** | **`+8.99 (+9.0) F1`** | **`30 / 31`** | — | — | `1.13 ms` |
| **`Ettin-17M` INT4（`v6.0` 随包实测 ★）** | 9,700 条零泄露对比金标 + FP32 头 | **`10.46 MiB` ONNX** | **`0.9455`** | **`+9.79 F1`（较蒸馏 `+15.5`）** | **`30 / 31`** | **`25 / 26`** | **`16/16` · `14/14`** | **`1.097 ms`** |
| `Ettin-17M` INT4（`v5.3` 旧版） | 9,700 条对比金标 | `10.25 MiB` ONNX | `0.9277` | `+8.01 F1`（较蒸馏 `+13.8`） | `29 / 31` | `23 / 26` | `16/16` · `14/14` | `1.13 ms` |
| **`WinkSense` 门控（随包实测 ★）** | 8,000 条均衡对比金标 | **`212.59 KB` JSON** | `0.8326` | Stage-1 毫秒拦截器 | `29 / 31` | `21 / 26` | `14/16` · `14/14` | **`0.063 ms`** |
| **`WinkDOM` 过滤（随包实测 ★）** | 1,536 条 HTML DOM 片段 | **`34.20 KB` JSON** | `0.8880` (`384` 测) | Stage-0 网页去噪 | — | — | — | **`0.035 ms`** |
| **`Head D · ZIPA GOP` 校准（随包 ★）** | 2,500 条 SpeechOcean762 评测 | **`4.15 KB` JSON** | **`0.6827` Spearman ρ** | 人类口语总分（`MAE 0.88`） | — | — | `CC-BY-4.0` 合规 | **`22.3 ms`** |

> **为什么 Block-32 INT4 + FP32 分类头能把体积压到 `10.46 MiB` 且不掉点？** `ettin-encoder-17m` 有 76% 的参数都在 `50,368 x 256` 词向量 `Gather` 表中（FP32 占 51.5 MiB）。常规全局 `QUInt8` 量化词表会让 F1 暴跌至 `0.8685`（`16.38 MiB`）；而对 `MatMul` 和 `Gather` 同时启用对称 Block-32 4-bit 量化（`MatMulNBits` + `GatherBlockQuantized`）并保留 `/inner/head/dense/MatMul` 为 FP32，把整图压缩 **6.2 倍**至 **`10.46 MiB`**，Macro-F1 稳住 **`0.9455`**。

---

## 零密钥本地复现（无需 PyTorch、无需 scikit-learn、无需联网）

仅依赖 3 个轻量库（`onnxruntime`、`tokenizers`、`numpy`），所有权重与 200 句盲测集已内置于仓库中：

```bash
pip install -r requirements.txt

# 1. 运行端到端三级级联演示（WinkDOM 34KB -> WinkSense 213KB -> Ettin-17M INT4 v6.0 10.46MiB）
python3 demo/run_demo.py

# 2. 一键复现 200 句严格盲测 Macro-F1、31 难例与单核 CPU 延迟
python3 demo/run_demo.py --benchmark

# 3. 在命令行测试任意自定义短语与句子（~1.1 ms）
python3 demo/run_demo.py \
  --span "take it with a grain of salt" \
  --sentence "I would take that benchmark leak with a grain of salt until the code drops."
```

---

## 商用零踩坑开源合规（0 AGPL / 0 CC-BY-NC）

本仓库采用 **Apache-2.0** 许可（详见 [LICENSE](LICENSE)、[NOTICE](NOTICE) 与逐项审计表 [COMPLIANCE.md](COMPLIANCE.md)）：

- **商用绿灯全链**：`Ettin-17M` (`MIT`)、`onnxruntime` (`MIT`)、`defuddle` (`MIT`)、`@mozilla/readability` (`Apache-2.0`)、`k2-fsa/sherpa-onnx` (`Apache-2.0`)、`anyspeech/zipa-small-crctc-500k` (`CC-BY-4.0`, `67.4 MiB` INT8)、`mispeech/speechocean762` (`CC-BY-4.0` / `Apache-2.0`)。
- **永久剔除高危雷区**：`OpenPronounce/wav2vec2-base-phones-en`（**`AGPL-3.0`** 强传染协议）与 ZIPA 带 `-ns-` 的 Noisy Student 变体（**`CC-BY-NC-SA-4.0`** 禁止商用）。

---

## Open-Core 边界与 WinkLingo

WinkLang 是从真实影视与网页语境英语学习平台 **[WinkLingo](https://winklingo.com)** 抽离出的开源端侧语言小脑：

- **开源部分（本仓库，Apache-2.0）**：`WinkDOM` (`34.20 KB`)、`WinkSense` (`212.59 KB`)、`Ettin-17M INT4 v6.0` (`10.46 MiB`, `0.9455` F1, `30/31`)、`ZIPA GOP` 校准 (`Spearman 0.6827`, `22.3 ms`)、快分词器、零 PyTorch 本地推理 Demo、200 句盲测基准及完整商用合规清单。
- **商业闭源部分（[WinkLingo](https://winklingo.com)）**：189 万精选电影/美剧对白切片库、3.33 亿 YouTube 双语字幕检索库、影视多义项对齐头与个人 FSRS 记忆复习飞轮。

如果你想直接用上「网页划词不误弹 + 电影原声语境精学」完整体验，欢迎访问 **[WinkLingo](https://winklingo.com)**。

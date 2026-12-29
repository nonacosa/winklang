# WinkLang

Apache-2.0 协议 · 10.5 MB 本地模型 · 单核 CPU ~1.1 ms · 无需联网与 API Key

[English](README.md) | 简体中文 | [日本語](README.ja.md) | [在线试玩（免安装）](https://nonacosa.github.io/winklang/) | [商用协议审计](COMPLIANCE.md)

WinkLang 是一个约 10.5 MB 的本地小模型，单核 CPU 跑一次只要 1.1 毫秒，可以直接放进浏览器插件或桌面软件里。它只解决一个具体问题：帮英语阅读和字幕工具判断，**眼前这个英文词组到底是该弹窗解释的习语、俚语或缩写，还是普通的字面意思、程序代码或别的语言（如果是后者，就安静闭嘴，别打断人看东西）**。

![WinkLang 工作流程与实测总览](assets/winklang-overview.png)

## 4 组一眼看懂的例子

同一个词，换个句子就该做完全相反的动作：

| 词组 | 该弹窗解释 | 应该安静闭嘴 |
| --- | --- | --- |
| `for good` | *"Maya moved to Lisbon **for good**."*（习语：永久移居） | *"Raised $40k **for good** causes."*（普通字面意思：公益事业） |
| `slapped` | *"The live brass arrangement absolutely **slapped**."*（俚语：好听爆了） | *"Owen **slapped** a mosquito on his arm."*（字面意思：拍蚊子） |
| `LGTM` | *"Left two tiny nits, otherwise **LGTM**."*（代码评审常用缩写） | `const lgtm = reviews.every(r => r.state === 'APPROVED');`（程序代码里的变量） |
| `pour de bon` | *(非英语句子，不该弹英语卡片)* | *"Claire a ferme son atelier **pour de bon**."*（法语句子） |

## 本地三步流水线怎么跑

整个流程都在本机 CPU 或浏览器里完成，不发云端请求：

1. **WinkDOM（34 KB，0.035 ms）**：先过滤掉网页菜单、侧边栏、Cookie 弹窗和代码块，只留正文。
2. **WinkSense（213 KB，0.06 ms）**：轻量快速初筛，把一眼就能确定的普通句子先放过去。
3. **Ettin-17M（10.5 MB，1.1 ms）**：读完整句语境，把真正的习语、俚语、技术缩写和字面意思、代码、外语彻底分开。

## 30 秒本地跑起来

想先看效果的话，可以直接点开[在线交互试玩页](https://nonacosa.github.io/winklang/)（纯静态 HTML，无需安装），里面列了全部 31 组高难度对比句。

要在自己电脑上跑真实模型，只需要装 3 个轻量库（`onnxruntime`、`tokenizers`、`numpy`），不需要 PyTorch、不需要显卡、也不需要任何 API Key：

```bash
pip install -r requirements.txt

# 1. 跑一遍完整的三步级联演示（网页去噪 -> 快速初筛 -> 10.5 MB 语境判断）
python3 demo/run_demo.py

# 2. 在本地复现 200 句盲测分数和单核 CPU 耗时
python3 demo/run_demo.py --benchmark

# 3. 随便输一个英文词组和句子试试（约 1.1 ms）
python3 demo/run_demo.py \
  --span "take it with a grain of salt" \
  --sentence "I would take that benchmark leak with a grain of salt until the code drops."
```

## 实测对比（同一份 200 句盲测集）

做端侧小模型时，大家通常习惯拿一个 30B 大模型自动打标，再把标签直接蒸馏给小模型。我们在同一份 200 句盲测集（`demo/holdout_200.jsonl`，和训练集 0 重叠，含 31 组高难双义对、26 句易混字面句、16 段代码、14 句法语）上实测了这条路，结果很反直觉：

- **30B 零样本（`Qwen3-30B-A3B-FP8`，31.2 GB）** 只拿到 `0.8476` Macro-F1。它字面双义题做得很好（`26/26`），但遇到代码里的 `const lgtm = ...` 经常误判（代码防误弹只有 `7/16`），法语句子也频频误弹（`10/14`）。
- **把 30B 的标签盲目蒸馏给 17M 小模型（10.3 MB）**，分数反而跌到 `0.7901`（31 组难例跌到 `25/31`），代码防误弹直接掉到 `1/16`。小模型把大模型的毛病学得更死。
- **改用精校对比样本直接训练同一个 17M 模型（本仓库随包的 10.5 MB 模型）**，Macro-F1 涨到 `0.9455`，比 30B 零样本高出 `+9.79`，比盲目蒸馏高出 `+15.54`。31 组难例对了 `30/31`，易混字面句 `25/26`，代码 `16/16` 零误弹，法语 `14/14` 零误弹，单核 CPU 只要 `1.1 ms`。

| 模型方案 | 体积 | 200 句盲测 Macro-F1 | 31 组难例 | 易混字面（26） | 代码（16）/ 法语（14） | 单核 CPU 耗时 |
| --- | --- | --- | --- | --- | --- | --- |
| **Ettin-17M 4-bit ONNX（随包）** | **10.5 MB** | **0.9455** | **30 / 31** | **25 / 26** | **16/16 · 14/14** | **1.1 ms** |
| Qwen3-30B-A3B-FP8（零样本） | 31.2 GB | 0.8476 | 28 / 31 | 26 / 26 | 7/16 · 10/14 | 云端 A100 |
| 盲目拿 30B 标签蒸馏的 17M | 10.3 MB | 0.7901 | 25 / 31 | 18 / 26 | 1/16 · 12/14 | 1.15 ms |
| **WinkSense 快速初筛（随包）** | **213 KB** | 0.8326 | 29 / 31 | 21 / 26 | 14/16 · 14/14 | **0.06 ms** |
| **WinkDOM 网页去噪（随包）** | **34 KB** | 0.8880（384 网页片段） | — | — | — | **0.035 ms** |

顺便如实交代两个细节：

1. **唯一没对的那 1 条（30/31）**：在夸拉面汤底好喝的句子里，模型把 `no cap` 分进了「习语」大类，没分进「俚语」。实际用起来依然会正常弹窗解释，不算误杀，这条也在在线试玩页里原样放着没藏。
2. **为什么能压到 10.5 MB**：原版 17M 模型里 76% 的体积都在词表向量上（FP32 占 `51.5 MB`）。粗暴做整张 8-bit 量化会让 F1 掉到 `0.8685`；改用分块 4-bit 量化后，整个 ONNX 文件从 `64.5 MB` 缩了 6.2 倍到 `10.5 MB`，精度基本没损。

### 附带的本地发音评分校准

仓库还附带了一份 `models/zipa_gop_calibration_v1.json`（`4.2 KB`）。配合可商用的 `anyspeech/zipa-small-crctc-500k` 音素模型（`CC-BY-4.0`，`67.4 MB`）在 SpeechOcean762 上实测，和人类口语总分的 **Spearman 相关系数达到 `0.6827`**（`MAE 0.88`），CPU 单次耗时 **`22.3 ms`**。

## 仓库里有什么

- `models/`：随包权重文件（`ettin_17m_int4.onnx` 10.5 MB、分词器、`winkdom_45kb.json`、`winksense_230kb.json`、`zipa_gop_calibration_v1.json`）。
- `demo/run_demo.py`：本地 CPU 推理演示与 200 句基准复现脚本。
- `demo/holdout_200.jsonl`：上面所有数字对应的 200 句盲测集。
- `docs/index.html`：托管在 GitHub Pages 的纯离线交互试玩页。
- `COMPLIANCE.md` 与 `NOTICE`：每个依赖和上游权重的商用协议核查记录。

## 开源协议与作者

本仓库采用 **Apache-2.0** 协议（见 [LICENSE](LICENSE)、[NOTICE](NOTICE)），全部随包权重和推荐配套组件均为可商用宽松协议（`Apache-2.0`、`MIT`、`BSD-3-Clause`、`CC-BY-4.0`），已明确排除 `AGPL-3.0`（wav2vec2）和禁止商用的 `CC-BY-NC-SA-4.0`（ZIPA `-ns-` 版本）。完整清单见 [COMPLIANCE.md](COMPLIANCE.md)。

WinkLang 是从英语学习平台 **[WinkLingo（眨眼英语）](https://winklingo.com)** 抽出来开源的端侧语言引擎（另可参考我们的 [1,574 部电影语速研究](https://winklingo.com/en/data/movie-speaking-speed-study)）。本仓库完整开源本地模型、演示脚本与盲测基准；WinkLingo 产品里则在此基础上接入了 189 万电影对白切片、双语字幕检索和个人间隔复习。

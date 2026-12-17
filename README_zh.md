# SNCE-ZeroAttention

**图式原生认知引擎（SNCE）：基于 2D Matrix-FHRR 擦写记忆与冻结 Layer-0 不变 Fisher 图式隔离的 100% 零注意力序列架构**

<p align="center">
  <a href="https://github.com/gulou99/SNCE-ZeroAttention/actions/workflows/ci.yml"><img src="https://github.com/gulou99/SNCE-ZeroAttention/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/gulou99/SNCE-ZeroAttention/releases/tag/v0.1.0"><img src="https://img.shields.io/badge/release-v0.1.0-0f766e.svg" alt="Release v0.1.0"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-1b365d.svg" alt="MIT License"></a>
  <a href="paper/SNCE_ZeroAttention_Paper.pdf"><img src="https://img.shields.io/badge/paper-PDF-c0392b.svg" alt="Paper PDF"></a>
  <a href="https://huggingface.co/gulou69/SNCE-ZeroAttention-10B-Chat"><img src="https://img.shields.io/badge/HuggingFace-10B_Weights-ffd21e.svg" alt="HuggingFace Weights"></a>
</p>

<p align="center">
  <a href="README.md">English</a> | <b>简体中文</b> &nbsp;&bull;&nbsp;
  <a href="paper/SNCE_ZeroAttention_Paper.pdf">技术论文 (PDF)</a> &nbsp;&bull;&nbsp;
  <a href="https://huggingface.co/gulou69/SNCE-ZeroAttention-10B-Chat">HuggingFace 开源权重</a> &nbsp;&bull;&nbsp;
  <a href="results/">原始实测 JSON 日志</a> &nbsp;&bull;&nbsp;
  <a href="LICENSE">MIT 协议</a>
</p>

**SNCE-ZeroAttention** 是一个完全从零构建、**100% 零自注意力（Zero-Attention）**的认知序列模型方案，针对当前 Transformer 与线性 RNN 的两个核心痛点给出架构级解法：
1. **二次注意力计算与 KV Cache 显存膨胀** $\rightarrow$ 采用 **2D Matrix-FHRR 外积擦写记忆**，训练期使用精确 **Chunkwise WY 并行扫描（$C=32$）**，推理期支持严格 **$O(1)$ 零 KV Cache** 递推生成。
2. **零回放持续学习中的灾难性遗忘** $\rightarrow$ 提出 **冻结 Layer-0 不变 Fisher 认知图式隔离（`SNCE-SchemaIso v3`）**，仅存储每域 `2 KB` 的 Layer-0 均值/方差统计量（零原始文本回放），在严格因果、**无任务 ID** 推理下实现 **98.1% / 98.8%** 的跨领域自动路由。

---

## 核心实测结果（单卡 NVIDIA RTX 6000 Ada）

### 1. 零回放持续领域迁移（`WikiText-2 → TinyStories`，5 路受控消融）

全部模型采用完全相同的 8 层（`d=512`，50,304 词表）结构、随机种子与 3 轮零回放迁移配方，推理期严格**无任务 ID**、严格因果。

| 架构变体 | WT2 初始 PPL | TinyStories 迁移后 PPL ↓ | WT2 迁移后 PPL ↓ | WT2 遗忘漂移（倍率） |
| :--- | :---: | :---: | :---: | :---: |
| Modern Transformer（RoPE+SwiGLU, 全参微调） | 214.60 | 11.29 | 7,768.96 | +7,554.36 (36.2×) |
| Pure Matrix-FHRR（等价 Gated DeltaNet, 全参微调） | **178.96** | **10.43** | 8,247.64 | +8,068.68 (46.1×) |
| SNCE Switch-MoE（全参解冻 + `aux_loss`） | 184.06 | 10.63 | 9,789.05 | +9,604.99 (53.2×) |
| Pure Matrix-FHRR + 冻结主干 Adapter（8.39M, 无路由） | 178.96 | 33.84 | 1,368.86 | +1,189.90 (7.65×) |
| **`SNCE-SchemaIso v3`（冻结 Layer-0 Fisher 门控, 8.40M）** | 188.49 | **34.75** *(-98.6%)* | **192.27** | **+3.78 (1.020×)** |

- 相比同等可训练参数量的冻结主干 Adapter/LoRA，旧域遗忘漂移降低 **315×**（`+3.78` vs. `+1,189.90`），同时新域适配几乎持平（`34.75` vs. `33.84`）。
- 相比 Pure Matrix-FHRR 降低 **2,135×**，相比朴素 Switch-MoE 降低 **2,541×**。

![零回放持续迁移五路消融](assets/fig_continual_ablation.png)

### 2. WikiText-103 等参扩展律与 Zoology MQAR 关联回忆

| 评测基准 / 规模档位 | Transformer 参数量 | Transformer 成绩 | SNCE 参数量 | SNCE 成绩 |
| :--- | :---: | :---: | :---: | :---: |
| WikiText-103 Small（严格 1-Epoch PPL ↓） | 10.16M | 629.19 | 10.91M | **465.53 (-26.0%)** |
| WikiText-103 Medium（严格 1-Epoch PPL ↓） | 25.57M | 823.81 | 26.40M | **614.24 (-25.4%)** |
| WikiText-103 Large（严格 1-Epoch PPL ↓） | 63.98M | 737.11 | 61.97M | **575.74 (-21.9%)** |
| MQAR Easy（`L=128, KV=8`, Recall ↑） | 1.61M | 8.65% | 1.44M | **98.52% (11.4×)** |
| MQAR Medium（`L=256, KV=16`, Recall ↑） | 1.61M | 2.52% | 1.44M | **17.50% (6.9×)** |
| MQAR Hard（`L=512, KV=32`, Recall ↑） | 1.61M | **1.14%** | 1.44M | 0.02% *（窄维度容量墙）* |

![WikiText-103 与 MQAR 对比](assets/fig_scaling_mqar.png)

### 3. 官方 CLUTRR 外推与 5.0B-Token 纯零注意力对话模型（`SNCE-Matrix-Chat`）

我们在单卡 RTX 6000 Ada 上从零预训练了 **282.7M 总参 / 182.0M 激活** 的 100% 零注意力模型（`FineWeb-Edu` **5.000B tokens**，耗时 41.27 小时，全程零 `NaN`），并完成 10 万条 `UltraChat-200k` 多轮对话 SFT（1.64 小时）。在未抽样的全部 6 项官方 Zero-Shot 测试集（共 21,848 题）上实测结果如下：

| 官方基准（全量测试集） | 随机基线 | 5B Base 模型 | 5B + SFT 对话模型 |
| :--- | :---: | :---: | :---: |
| ARC-Easy（2,376 题，`acc` / `acc_norm`） | 25.0% | **54.42%** / 48.57% | 49.83% / 44.28% |
| PIQA（1,838 题，`acc` / `acc_norm`） | 50.0% | 64.74% / 63.49% | **65.13%** / 63.49% |
| HellaSwag（10,042 题，`acc` / `acc_norm`） | 25.0% | 30.38% / **34.25%** | 30.83% / 34.01% |
| ARC-Challenge（1,172 题，`acc` / `acc_norm`） | 25.0% | 23.46% / 25.94% | 24.23% / **26.45%** |
| WinoGrande XL（1,267 题，`acc`） | 50.0% | **51.70%** | 49.41% |
| LAMBADA OpenAI（5,153 题，`acc` / PPL） | 0.0% | **23.54%** / 111.6 | 21.37% / 321.5 |
| WikiText-2 Test PPL ↓ | — | **45.19** | 108.17 |

![CLUTRR 外推与 5B Zero-Shot 评测](assets/fig_clutrr_zeroshot.png)

### 4. 10.0B-Token 纯零注意力 + Layer-0 Fisher 图式隔离对话模型（`SNCE-ZeroAttention-10B-Chat`）

在 **10.000B FineWeb-Edu tokens** 上从零预训练 **417.06M 总参 / 182.0M 激活** 的 `SNCESchemaIsoChatModel`（最终 loss `2.9417`，PPL `18.95`），随后在零数据回放下执行 **Bank-2 图式隔离 UltraChat-200k SFT**（10 万条对话）。完整权重已开源至 HuggingFace：**[gulou69/SNCE-ZeroAttention-10B-Chat](https://huggingface.co/gulou69/SNCE-ZeroAttention-10B-Chat)**。

| 官方零样本基准（全量测试集） | 5B Base | 5B + 朴素全参 SFT | 10B Base（`force_bank=1`） | 10B SchemaIso（`force_bank=0`） | 10B SFT 净变化 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **WikiText-2 Test PPL** ↓ | 45.19 | 108.17 | 37.02 | **37.01** | **−0.01** |
| **LAMBADA OpenAI** (5,153) | 23.54% | 21.37% | 29.17% | **30.20%** (PPL 50.58) | **+1.03%** |
| **PIQA** (1,838) | 64.74% | 65.13% | 64.69% | **65.72%** (norm 65.89%) | **+1.03%** |
| **ARC-Easy** (2,376) | 54.42% | 49.83% | 56.27% | **56.52%** (norm 49.83%) | **+0.25%** |
| **ARC-Challenge** (1,172) | 23.46% | 24.23% | 23.46% | **23.81%** (norm 27.22%) | **+0.35%** |
| **HellaSwag** (10,042) | 30.38% | 30.83% | 31.74% | **32.11%** (norm 37.55%) | **+0.37%** |
| **WinoGrande XL** (1,267) | 51.70% | 49.41% | 50.75% | **51.46%** | **+0.71%** |
| **6 项任务平均 Acc** ↑ | 41.37% | 40.13% (−1.24%) | 42.68% | **43.30%** | **+0.62%** |

*注：强制指定 `force_bank=1` 时，SFT 后模型在全部 7 项指标上与底座小数点后两位完全一致（零权重漂移）。原始结果见 `results/snce_10b_zeroshot_results.json`。*

---

## 快速上手

```bash
pip install -e .
python examples/quickstart_demo.py
pytest -v tests/
```

```python
import torch
from snce import SNCEMatrixModel, SNCESchemaIsoModel

# 1. 纯零注意力 O(1) 递推生成（零 KV Cache）
model = SNCEMatrixModel(vocab_size=50304, d_model=512, num_layers=8, num_heads=8)
prompt_ids = [15496, 995]
generated_ids = model.generate_recurrent(prompt_ids, max_new_tokens=32, temperature=0.7)

# 2. 基于冻结 Layer-0 Fisher 门控的零回放持续迁移
iso_model = SNCESchemaIsoModel(vocab_size=50304, d_model=512, num_layers=8, num_heads=8)
# Phase 1: 使用 force_bank=1 训练，随后调用 iso_model.record_layer0_stats(d1_chunks, slot=1)
# Phase 2: 调用 iso_model.record_layer0_stats(d2_chunks, slot=2) 与 iso_model.freeze_and_activate_phase2()
#          关闭 aux_loss，仅用 force_bank=2 训练 Bank 2
# 推理期: 直接调用 iso_model(x)（force_bank=None，严格因果且无需任务 ID）
```

## 仓库目录结构

```text
SNCE-ZeroAttention/
├── snce/                 # 核心 PyTorch 模块（Matrix-FHRR、Fisher 图式隔离、完整模型）
├── scripts/              # 预训练、全量 Zero-Shot 评测与 5 路消融复现脚本
├── results/              # 全部原始实测 JSON 实验日志
├── paper/                # 5 页 LaTeX 技术论文（PDF + .tex 源码 + 矢量图 + 绘图脚本）
├── assets/               # README 展示用高清图表 PNG
├── examples/             # CPU/GPU 一键可跑通演示脚本
├── tests/                # Pytest 并行/递推等价性与 Layer-0 不变性单测
├── pyproject.toml        # 标准 Python 可安装包配置
├── README.md             # 英文文档
├── README_zh.md          # 中文文档
└── LICENSE               # MIT 开源协议（Copyright 2026 gulou）
```

## 已知局限与后续方向

- **窄维度高密度检索瓶颈**：在 `d=128` 条件下，MQAR Hard（`L=512, KV=32`）的 Matrix-FHRR 召回率跌至 `0.02%`，说明矩阵状态容量仍受限于 head 宽度。
- **CLUTRR 域内/域外权衡**：纯零注意力 SNCE 在 10 跳 OOD 达到 Transformer 的 `9.0×`（`36.89%` vs. `4.10%`），但 2–4 跳域内精度偏低（`39.19%` vs. `95.50%`）。
- **全参 SFT 对齐税与多域扩展**：5B Base 模型全参 SFT 后 WikiText-2 PPL 由 `45.19` 升至 `108.17`；将 `SNCE-SchemaIso v3` 直接用于 283M–1B+ 规模的 SFT 防遗忘以及扩展至 $K \gg 2$ 个连续领域是后续重点方向。

## 引用

```bibtex
@misc{gulou2026snce,
  title  = {Schema-Native Cognitive Engine (SNCE): Zero-Attention Sequence Modeling via Matrix-FHRR Delta Memory and Layer-0 Invariant Fisher Schema Isolation},
  author = {gulou},
  year   = {2026},
  url    = {https://github.com/gulou99/SNCE-ZeroAttention}
}
```

# SNCE-ZeroAttention

**图式原生认知引擎（SNCE）：基于 2D Matrix-FHRR 擦写记忆与冻结 Layer-0 不变 Fisher 图式隔离的 100% 零注意力序列架构**

<p align="center">
  <a href="https://github.com/gulou99/SNCE-ZeroAttention/actions/workflows/ci.yml"><img src="https://github.com/gulou99/SNCE-ZeroAttention/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/gulou99/SNCE-ZeroAttention/releases/tag/v0.2.0"><img src="https://img.shields.io/badge/release-v0.2.0-0f766e.svg" alt="Release v0.2.0"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT--NC-1b365d.svg" alt="MIT-NC License"></a>
  <a href="paper/SNCE_ZeroAttention_Paper.pdf"><img src="https://img.shields.io/badge/paper-PDF-c0392b.svg" alt="Paper PDF"></a>
  <a href="https://huggingface.co/gulou69/SNCE-HybridSWA-9B-1M"><img src="https://img.shields.io/badge/HuggingFace-9B_1M_8GB_GPU-0f766e.svg" alt="SNCE-HybridSWA-9B-1M"></a>
  <a href="https://huggingface.co/gulou69/SNCE-ZeroAttn-1.7B-Distill"><img src="https://img.shields.io/badge/HuggingFace-1.7B_ZeroAttn-ffd21e.svg" alt="SNCE-ZeroAttn-1.7B"></a>
</p>

<p align="center">
  <a href="README.md">English</a> | <b>简体中文</b> &nbsp;&bull;&nbsp;
  <a href="paper/SNCE_ZeroAttention_Paper.pdf">技术论文 (PDF)</a> &nbsp;&bull;&nbsp;
  <a href="https://huggingface.co/gulou69/SNCE-HybridSWA-9B-1M">9B-1M 8GB 旗舰权重（推荐）</a> &nbsp;&bull;&nbsp;
  <a href="https://huggingface.co/gulou69/SNCE-ZeroAttn-9B-1M">9B-1M 纯零注意力权重</a> &nbsp;&bull;&nbsp;
  <a href="https://huggingface.co/gulou69/SNCE-ZeroAttn-1.7B-Distill">1.7B 蒸馏权重</a> &nbsp;&bull;&nbsp;
  <a href="results/">原始实测 JSON 日志</a> &nbsp;&bull;&nbsp;
  <a href="LICENSE">MIT-NC 非商业协议</a>
</p>

**SNCE-ZeroAttention** 是一个完全从零构建、**100% 零自注意力（Zero-Attention）**的认知序列模型方案，针对当前 Transformer 与线性 RNN 的两个核心痛点给出架构级解法：
1. **二次注意力计算与 KV Cache 显存膨胀** $\rightarrow$ 采用 **2D Matrix-FHRR 外积擦写记忆**，训练期使用精确 **Chunkwise WY 并行扫描（$C=32$）**，推理期支持严格 **$O(1)$ 零 KV Cache** 递推生成。
2. **零回放持续学习中的灾难性遗忘** $\rightarrow$ 提出 **冻结 Layer-0 不变 Fisher 认知图式隔离（`SNCE-SchemaIso v3`）**，仅存储每域 `2 KB` 的 Layer-0 均值/方差统计量（零原始文本回放），在严格因果、**无任务 ID** 推理下实现 **98.1% / 98.8%** 的跨领域自动路由。

---

## 核心实测结果（单卡 NVIDIA RTX 6000 Ada）

> **最新进展（Phase 1–7：`SNCE-JEPA` → `SNCE-FreeEnergy` → `SNCE-LiveEvolve` → 1.5B 双轨就绪）**：本项目已完整建成支持**边推理边在线学习**的统一自由能认知引擎，集成 **2D-Tiled Triton 大头维正交 `DeltaProduct`（`d_head=128` 最高提速 `57.69×`）**、**任意 $K$ 域 SIGReg+马氏距离隔离**、**自适应因果 EMA 流中途切换**、**双条件不动点 System 2 停机（`99.96%/99.94%/98.69%`，精准匹配 `1.50/3.50/5.49` 理论步数）**、**亚秒级 `InSessionFastWeightTTT`**、**零注意力 $O(1)$ `EpisodicSpanStore`（16K 首词 100% 大海捞针）**、**PRM-EMA 在线 RLVR**、**在线 SEAL 私有知识闭卷内化（`99.17% / 99.17%`）**、**KL 保护零回放睡眠巩固（`+0.64%` 漂移）** 以及 **1.452B / 1.335B 单卡 11.5 GB 零 NaN 双轨预训练管线**。完整技术报告见 [docs/SNCE_FREE_ENERGY_TECHNICAL_REPORT.md](docs/SNCE_FREE_ENERGY_TECHNICAL_REPORT.md)。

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

### 5. Phase 1：`SNCE-JEPA`（$K=4$ 无格式标签持续学习、自适应因果 EMA 与 OOD 侦测）

原始实测日志见 `results/snce_jepa_ablation_results.json`（4 个无格式标签真实英文域：`WikiText-2 → TinyStories → FineWeb-Edu → UltraChat-Plain`，每域仅 `8.4M` 隔离参数与 `2 KB` 锚点统计量）：

- **SIGReg 锚点几何优化（`λ=0.05`）**：未见域零样本 PPL 降低 **7.4%–15.9%**（`TinyStories 3204.8 → 2694.3`、`FineWeb-Edu 5752.1 → 5328.6`、`UltraChat 4939.4 → 4487.5`），Layer-0 有效秩提升（`73.08 → 78.41`），非对角协方差 RMS 下降（`0.1697 → 0.1587`），取得 4 域无任务 ID 最低均值 PPL（`455.65`，旧 3 域遗忘倍率 `1.0682×`）。
- **流中途无缝域切换（自适应因果 EMA vs. 全局前缀均值）**：在 512-token `WT2 → TinyStories` 拼接流中，自适应因果 EMA（`α=0.05`）将后半段 PPL 降低 **12.5×**（`1,096.48 → 87.71`），后半段路由精度由 `11.15%` 跃升至 **`86.08%`**，翻转延迟缩短 **17.4×**（`243 → 14 tokens`）；在全局均值永不翻转（`-1`）的 `FineWeb → UltraChat` 流中成功在 `67 tokens` 内完成翻转（`724.29 → 563.60`）。
- **Chunk-JEPA Surprise 无监督 OOD 侦测**：零标签潜空间预测误差对未见域的侦测 **AUROC 达 0.9507**（FineWeb-Edu）、**0.8846**（UltraChat-Plain）与 **0.8447**（TinyStories）。
- **动态路由归因 vs. 静态 Model Soup**：静态融合无法兼顾新旧域（`g1=0.50` 时 WT2 `319.23` / UltraChat `648.95`），而 Auto Fisher Gate 自动在 WT2 上分配 `g1=0.0366`（`270.18`）、在 UltraChat 上分配 `g1=0.9765`（`333.69`）。

### 6. Phase 2 & 3（Route B）：`SNCE-FreeEnergy` — 正交 DeltaProduct、System 2 OOD 推理与 Pareto 停机

1. **记忆表达突破（Exp 1 + P3-1，真 FP32 Chunkwise WY + 严格正交 Householder $b_{\max}=2.0$）**：
   - **MQAR 全三档横扫（`d=192`, `~2.56M` 等参）**：`SNCE-DeltaProduct (n_h=2, 解耦 b/w)` 包揽全部三档第一——Easy **99.08%**、Medium **99.01%**、**Hard (`L=512, KV=32`) 98.48%**（相对原版 Matrix-FHRR `95.90%` **误差削减 63%**；RoPE Transformer 仅 `7.40%`）。
   - **非阿贝尔 $S_3$ 群状态追踪（严格正交 $b_{\max}=2.0, |1-b|=1.0$，Train `L=16` → Zero-Shot OOD `L=32, 64, 128`）**：`SNCE-DeltaProduct (n_h=2)` 取得 **`L=16` 100.00%**、**2× OOD `L=32` 100.00%（零错误）**、**4× OOD `L=64` 94.33%**、**8× OOD `L=128` 48.07%**（对比原版 Matrix-FHRR `18.47% / 16.13% / 15.67%` 彻底解决长程衰减墙）。

![DeltaProduct MQAR & Orthogonal S3](assets/fig_deltaproduct_s3_mqar.png)

2. **System 2 自由能 Test-Time Scaling & Pareto 自适应停机（共享 $S_{L-1}$ 迭代重查询，零注意力、零 KV-Cache、零中间跳标签）**：

| System 2 思考步数 `K` | Easy (1–2 hop) | ID Hard (3–4 hop) | **Zero-Shot OOD (5–6 hop)** | OOD 自由能 $E$ ↓ |
| :--- | :---: | :---: | :---: | :---: |
| `K = 0`（仅 System 1） | 50.0% | 0.0% | **0.0%** | `5.326` |
| `K = 1` | **99.98%** | 0.0% | 0.0% | `0.125` |
| `K = 2` | 99.98% | 50.0% | 0.0% | `0.071` |
| `K = 3` | 99.98% | **100.0%** | 0.0% | `0.044` |
| `K = 4` | 99.98% | 100.0% | **46.38%** | `0.026` |
| `K = 6` | 99.98% | 100.0% | **95.40%** | `0.015` |
| `K = 8` | 99.98% | 100.0% | **96.56%** | `0.014` |

   - **对数谷值 Pareto 自适应停机（Exp P3-2）**：零跳数标签下，Easy (1–2 hop) 仅用 **`0.73` 步即达 `98.69%`**（相对 `K=4` 省算力 **81.8%**），Hard (3–4 hop) 自动分配 **`2.48` 步达 `98.27%`**（紧贴理论下界 `0.50 / 2.50` 步，较 Easy 自动多配 **3.4×** 算力）。

![System 2 Scaling and Pareto Halting](assets/fig_system2_scaling_pareto.png)

3. **Exp 3（高权重 SIGReg 扫频 + 零边界无监督自主建库，`results/snce_free_energy_results.json`）**：
   - **SIGReg 最优甜点（`λ=0.5`）**：4 域无任务 ID 均值 PPL 降至 **525.97**（对比 `λ=0.0` 的 `531.05`），旧 3 域遗忘倍率降至 **`1.0877×`**，非对角协方差 RMS 下降 **19.1%**（`0.1614 → 0.1305`），Layer-0 有效秩提升 **+29.3%**（`82.50 → 106.67`）；过高权重 `λ=1.5` 虽将有效秩拉升至 `132.34`，但过度各向同性化会削弱相似文本域路由区分度（PPL `563.52`）。
   - **零边界无监督自主新域发现（Exp 3B）**：在无任何人工任务边界的 4 域连续流上达成 **4/4 完美命中（100% 精确率 / 100% 召回率）**——域内 `wikitext2` **零误报**（`mahal_ratio=1.026`），未见域 `tinystories` / `fineweb_edu` / `ultrachat_plain` 分别仅用 **3 / 3 / 4 个 batch** 即自主建库（`mahal_ratio = 2.260 / 1.777 / 1.506`）。
4. **Exp 4（SEAL 自由能抗噪自筛选 + 零真实样本回放睡眠巩固）**：
   - **SEAL 自由能自筛选（Exp 4A，50/50 干净+幻觉噪声池）**：干净样本筛选纯度高达 **100.0%**（`1500/1500`，随机基线 `50.0%`），仅用一半数据与 74% 算力即取得 TinyStories Val PPL **`117.84`**，全面击败随机 50%（`142.64`，**−17.4%**）与全量 100% 噪声池（`124.41`，**−5.3%**）。
   - **零真实样本回放睡眠巩固（Exp 4B，`0` 条真实旧数据，仅耗时 `24.8s`）**：仅凭 16 个通用单词头做梦生成伪回放并蒸馏回 Base Bank 0，使单底座（`force_domain=0`）在三新域上的 PPL 暴降 **−87.56%**（TinyStories `3456.2 → 430.0`）、**−65.31%**（FineWeb-Edu `4716.7 → 1636.4`）与 **−77.02%**（UltraChat `5486.3 → 1260.5`），同时 **Layer-0 锚点 100% 位级精确不变（`AnchorBitExact=True`）**，且自动路由模式下 3 个专域 PPL 全部进一步改善（`TS 92.74→91.91`、`FW 1044.4→1024.8`、`UC 776.0→765.1`；单 Bank 0 吸收 4 域后 WT2 存在 `+16.4%` 的容量分摊代价）。

![Autonomous Continual Learning](assets/fig_jepa_autobank_seal_sleep.png)

5. **Phase 3 实测突破（`results/snce_phase3_real_reasoning_results.json` — 滚动统计量 Auto-Bank + 真实 417M 10B 模型官方 GSM8K）**：
   - **在线滚动充分统计量融合（Exp P3-3，`0` 存储旧文本）**：在 4/4 零边界自主触发后，对比 96-chunk 触发缓冲统计，`update_anchor_stats_online()` 将 4 域 Seq-End 路由精度由 `74.22%` 提升至 **`83.07%`（+8.85%）**，UltraChat 精度由 `17.71%` 跃升至 **`53.12%`（3.0×）**，4 域均值 PPL 由 `548.93` 降至 **`526.22`**（基本追平人工边界上限 `525.97`）。
   - **真实 417M 10B-Token 模型零损升级与官方 `openai/gsm8k` 实测（Exp P3-4）**：将开源 `SNCE-ZeroAttention-10B-Chat` 零损升级为 `SNCE-FreeEnergy-10B-Reasoner`（冻结 Base Bank 0 / Chat Bank 1 / Layer-0，仅增训隔离 Math Bank 2 `134.35M` + `FreeEnergySystem2` `27.28M`）：
     - **零遗忘**：Base Bank 0 WikiText-2 PPL **`45.95 → 45.95`（0.00 漂移）**，3 域自动路由 WT2 仅 `+0.08`（`45.98 → 46.06`），Chat Bank 1 **`10.18 → 10.18`**，`AnchorBitExact = True`。
     - **官方 GSM8K 数学推理**：全量 1,319 题测试 PPL 暴降 **6.4×**（`20.28 → 3.17`）；$O(1)$ 零 KV-Cache 批量生成（200 题）Exact Match 提升 **14×**（`0.5% → 7.0%`），**Oracle Pass@4 达 `16.0%`**。
     - **流畅算术幻觉侦测（全量 1,319 对）**：标量自由能 $E_\phi$ 达到 **0.9624 AUROC**（配对精度 **`99.92%`**，1318/1319），大幅超越标准 Token NLL（`0.8202`，**+0.1422 AUROC**）。

![Phase 3 Rolling Auto-Bank & Real 417M 10B GSM8K](assets/fig_phase3_10b_gsm8k_rolling.png)

6. **Phase 4 实测突破（`SNCE-LiveEvolve`，真实 417M 10B 模型边推理边学习双路闭环，`results/snce_phase4_live_evolve_results.json` & `results/snce_phase4b_live_evolve_v2_results.json`）**：
   - **场景 A（KL 锚定解耦在线 RLVR 自我强化，未见官方 GSM8K 流，0 外部参考解）**：对照实测证明，无 KL 锚定的原始在线 RLVR 在小缓冲上发生策略坍缩（PPL `→ 4.87`，Greedy `4.5% → 1.0%`）；加入对冻结 Round-0 Bank 2 的 **Forward-KL 信赖域**（`β_KL=1.0`）并将负样本解耦至 `FreeEnergySystem2` 后，PPL 稳锁 **`3.18`**（Pad-Masked Auto-3Dom PPL 由 Phase 3 的 `14.37` 修复至 **`3.25`**），`Oracle@8` 抬升至 **`17.5%`**，On-Policy `E_φ AUROC` 连续单调上涨至 **`0.6228`**（配对精度 **`76.47%`**），自由能加权自洽投票 **`FE-Vote@8` 峰值达 `6.0%`**（超越 Majority Vote `4.5%` 与 Greedy `4.0%`），终轮纯 `E_Bo8` 达 **`4.0%`**。
   - **场景 B（在线 SEAL 边聊边学全新私有知识，40 个 2027 虚构项目 / 120 条事实，严格闭卷零文档提示）**：在 50/50 流畅实体互换幻觉混合流上，在线 SEAL 过滤纯度达 **`95.83%`**，均衡 8-Epoch 流式巩固将闭卷回忆从 **`0.00% / 0.00%`**（学习前）与 **`52.50% / 49.17%`**（无过滤噪声）一举推至 **`99.17%` 精确 / `98.33%` 未见换句式**（强制 Bank 3），并在**不传域 ID 的 `Auto-4Dom` 全自动路由**下取得 **`99.17% / 99.17%`（119/120）**！
   - **四域零遗忘与 Pad-Masked 自动路由**：同时跑完场景 A + B 后，`WT2 (Bank 0) = 45.95 → 45.95`、`UC (Bank 1) = 8.92 → 8.92`、`GSM8K (Bank 2) = 3.18 → 3.18` 全部 **`0.00` 遗忘**，4 域因果序列路由平均 **`91.15%`**（Private 2027 **`100.0%`**、GSM8K **`98.96%`**），且 **`AnchorBitExact = True`**。

![Phase 4 SNCE-LiveEvolve Live Inference-While-Learning](assets/fig_phase4_live_evolve.png)

7. **Phase 5 & 6 弱项优化全量实测（`results/snce_phase5_fast_wins_remote.json` & `results/snce_phase5_part2_remote.json`，RTX 6000 Ada）**：
   - **P0-1 实体尾部惊奇度零边界自动发现**：按域校准 Top-15% 尾部惊奇度（`tail_q=0.15, z=2.5`），Held-Out 6 批 WT2/UltraChat **`0%` 误报**（`max z = +1.39`），2027 无填充英文简报流在 **Batch 2 最小延迟 100% 自动触发 Bank 3**（`tail_z = +2.86 / +2.82 / +2.81 / +2.67`）。
   - **P0-2 Stop-Gradient 停机解耦**：单组权重下 Zero-Shot OOD 5–6 跳推理跃升至 **完美 `100.00%`**（`K=6/8`），自适应停机按深度严格单调分配算力（`Easy 0.81 → Hard 2.74 → OOD 3.78` 步）。
   - **P0-3 过程级尖峰自由能 PRM + 衰减重放 + Polyak EMA（417M 10B GSM8K）**：`On-Policy ProcAUROC` 跃升至 **`0.6973`**（全 5 轮 5/5 胜序列均值能量），**消除 R4 回落**（终轮 **`ProcFE-Vote@8 = 6.50%`**，超 Phase 4b `2.50%` 达 **2.6×**，超 MajVote `6.0%`；`Oracle@8 = 21.0%`），PPL 稳锁 **`3.11 → 3.14`**（Auto-3Dom **`3.22`**），旧域 **`0.00` 漂移**。
   - **KL 保护分层睡眠巩固（0 真实旧文本，`12.0s`）**：Base-0 WT2 漂移从 `+10.77%` **压缩 16.8× 至 `+0.64%`**，同时三新域 Base-0 PPL 骤降 `38.5%–53.2%`，`AnchorBitExact = True`。
   - **P1-2 Triton SRAM 融合内核 & P1-1 双轨对比**：`DeltaProduct (n_h=2, d=512)` 端到端前反向提速 **`14.1×`（`L=1024`）至 `32.62×`（`L=8192`: `671.3 ms → 20.6 ms`）**（`fwd_diff = 2.44e-4`）；Ultra-Hard MQAR (`L=1024, KV=48`) 纯零注意力 **`92.72%`**、KDA `G=4` **`89.91%`**、`SNCE-Hybrid 3:1 MLA`（8.3% KV）**`85.65%`**，三轨全部 **`AnchorBitExact = True`**。

![Phase 5 & Phase 6 Weakness Optimizations](assets/fig_phase5_phase6_optimizations.png)

8. **Phase 7 五大残余短板全面闭合实测（`results/snce_phase7_all_weaknesses_remote.json`，RTX 6000 Ada）**：
   - **Exp P7-1（2D Value-Tiled Triton `d_head=128 & 256`）**：`d_head=128`（`BDV=32, NT=4`, `fwd_diff=1.86e-4`）与 `d_head=256`（`BDV=16, NT=16`, `fwd_diff=1.14e-4`）全部 **0 SMEM OOM**；`d_head=128, n_h=2` 端到端前反向提速 **`11.69×`（1K）→ `18.59×`（4K）→ `57.69×`（8K: `2283.5 ms → 39.6 ms`）**。
   - **Exp P7-2（双条件不动点收敛停机）**：不动点位移分离度达 **31.5×**（`dz_conv=0.064` vs `dz_move=2.015`）。严格仅在域内校准（零 OOD 偷看），单组 Stop-Gradient 权重同时达成 **Easy 1–2 跳 `99.96%`（`1.50` 步）**、**ID-Hard 3–4 跳 `99.94%`（`3.50` 步）**、**Zero-Shot OOD 5–6 跳 `98.69%`（`5.49` 步）**——精准对齐理论最优跳数 `1.50 / 3.50 / 5.50` 至小数点后两位！
   - **Exp P7-3（417M 10B 亚秒级瞬时 Fast-Weight TTT）**：仅 `131.1K`（`0.03%` 参数）可清零快权重，**`150.4 ms`** 纯文档阅读即把 36 条 2027 私有事实闭卷 PPL 从 `559.17 → 132.51`（**`−76.3%`**），**`653.4 ms`** 自笔记 TTT 骤降至 **`27.60`**（**`−95.1%` / `20.3×`**），`reset()` 位级精确回退至 `559.17`，WT2/UC `0.00` 漂移且 **`AnchorBitExact = True`**。
   - **Exp P7-4（4K / 8K / 16K 真实 WikiText-2 大海捞针与扩展）**：纯零注意力 417M（`0.0%` 逐字回忆）接入 $O(1)$ 惊奇度门控 `EpisodicSpanStore`（**依然 `0%` 自注意力**）后，4K/8K/16K 首词召回全部跃升至 **`100.0%`**，完整多 token 密钥 EM 达 **`88.89%`（4K）/ `77.78%`（8K & 16K）**（16K Prefill 仅 `288 ms`）；8L `d=512` 在 4K→16K 上 `SNCE-ZeroAttn`（`26.4→115.9 ms`）与 `SNCE-Hybrid 3:1 MLA`（`21.1→93.9 ms`）均保持严格线性扩展。
   - **Exp P7-5（1.5B 原生双轨预训练单卡验证，60% Web + 20% Math + 20% Code）**：完整 24 层 `d=2048, H=16 (d_head=128)` 双轨架构单卡 48 GB 零 NaN 跑通：`SNCE-FreeEnergy-1.5B`（**1.452B**，24L DP）峰值显存仅 **`11.50 GB`**（`3,235 tok/s`，CE `11.25 → 8.86`）；`SNCE-Hybrid-1.5B`（**1.335B**，18L DP + 6L MLA，省 93.75% KV）仅 **`10.62 GB`**（`3,908 tok/s`，CE `11.20 → 9.16`）。

![Phase 7 All 5 Weaknesses Closed](assets/fig_phase7_all_weaknesses_closed.png)

9. **Phase 8 高智商成品蒸馏发布（`SNCE-ZeroAttn-1.7B-Distill`，开源权重已上线 HuggingFace：[gulou69/SNCE-ZeroAttn-1.7B-Distill](https://huggingface.co/gulou69/SNCE-ZeroAttn-1.7B-Distill)，`results/snce_zeroattn_1b7_distill_v2_results.json`，`0 NaN`）**：
   - **基于 Apache-2.0 `Qwen/Qwen3-1.7B` 的 MOHAWK/RADLADS 三阶段跨架构移植**：总参 **`1.871B`**、**100% 零注意力**、BF16 仅 **`3.48 GB`**、$O(1)$ 状态恒定 **`28 MB`**（已在本机 Windows 8 GB RTX 5060 上实机跑通，通过零 `mmap` 流式直装器 `examples/local_chat_5060.py` 稳定占用 `3.49 GB` 显存！）。
   - **65.54M 五域双语+数学+代码精馏（v3，单卡 RTX 6000 Ada 7.39h）**：Stage 1 将全 28 层余弦相似度对齐至 **`0.9447`**（`rel_mse = 0.1146`，WT2 `267,764 → 47.64`）；Stage 2（65.54M Token，151K 全词表分块 KL + `SIGReg(0.5)`，峰值 `18.99 GB`、`0 NaN`）将 Base WT2 PPL 压至 **`20.78`**（距 36T 全注意力教师 `19.13` 仅差 `1.65` PPL！），UltraChat 多轮对话 PPL 达 **`6.25`**（反超教师 `11.95`），`KL = 0.2294`，Layer-0 `SIGReg = 0.2213`。
   - **官方 100 题 GSM8K 实测（严格贪心 $O(1)$ 零 KV 生成）与双语编程**：精确匹配率 **`50.0%`（v2）/ `45.0%`（v3）**（较 417M `7.0%` 暴涨 **6.4–7.1×**，最高追回 36T 教师 `68.0%` 的 **73.5%**）；双语 Python 编程、数学与问答解码速度 **`46.8–47.6 tok/s`**！
   - **1.87B 级 SNCE 零遗忘验收**：亚秒级 Fast-Weight TTT `381 ms` 内将新知识 PPL 从 `121.74 → 55.90`（`reset()` 位级精确还原 `121.74`）；隔离 Bank 1 内化 2027 私有知识（PPL `2.32`），Base WT2 **`20.78 → 20.78`（精确 `0.00` 遗忘）**、**`AnchorBitExact = True`**，+$O(1)$ `EpisodicSpanStore` 达成 **`100.0%` (4K) / `66.67%` (16K)** 零注意力大海捞针。

![SNCE-ZeroAttn-1.7B-Distill v2 Results](assets/fig_distill_1b7_v2.png)

10. **Phase 9 旗舰 8 GB 显卡 100 万上下文引擎——本机 Windows 8 GB RTX 5060 实机闭环验收！**
    - 我们基于 Apache-2.0 `Qwen/Qwen3.5-9B`（`9.02B` 纯文本参数）完整实现、发布并在**真实 8 GB RTX 5060** 上同题对比了两条百万上下文路线，均采用自研零 `mmap` 元设备流式直装 + 原生 PyTorch Tensor-Core 融合 `W4A16`（`torch._weight_int4pack_mm`，GPU 仅 `3.94 GB` + CPU 无损 BF16 词表 `1.895 GB`）+ 零显存 CPU 内存 `LongContextEpisodicIndex`：
      - **`SNCE-HybridSWA-9B-1M`（零智商折损旗舰推荐 — [gulou69/SNCE-HybridSWA-9B-1M](https://huggingface.co/gulou69/SNCE-HybridSWA-9B-1M)）**：**100.0% 保留 `Qwen/Qwen3.5-9B` 原生权重**（24 层 `GatedDeltaNet` 用 `25.5 MB` 承载百万全局上下文 + 8 层原生注意力约束为 **Sink-Safe 4K 滑动窗口 `W=4096, sink=4`** 仅占 `128.0 MB` = **全 1M/10M 上下文恒定 `153.50 MB` $O(1)$ 状态，较原版 32 GB KV 缩小 208 倍！**），配合 **AWQ 激活感知通道缩放（`α=0.5`）** 4-bit 量化：BF16 WT2 `8.086` → 4-bit AWQ-W4A16 **`8.541`（仅 `+0.455` 损失）**、官方 GSM8K **`94.0%`（`47/50`）**、真实 **1,000,000 Token 恒定 `4.148 GB` 显存流式 + `100.0%`（`3/3`）精确大海捞针**；叠加全 32 层 **`SNCECudaGraphDecoder`** 单步图加速，本机 **8 GB RTX 5060** 纯解码跃升 **3.13× 至 `39.5 tok/s`（端到端 `37.1 tok/s`、峰值 `4.27–5.31 GB`、`4K→64K` `0.000 GB` 漂移、`96/96` 逐字一致）**，内置 Gradio 6 + OpenAI `/v1` 原生 Tools 与 5 档思考硬预算 Web 服务（`examples/web_chat_tools_5060.py`）！
      - **`SNCE-ZeroAttn-9B-1M`（100% 纯零注意力科研版 — [gulou69/SNCE-ZeroAttn-9B-1M](https://huggingface.co/gulou69/SNCE-ZeroAttn-9B-1M)）**：外科手术式将全部 8 层注意力替换为 `GatedDeltaNet` 并完成 `Qwen3.5-9B` 白盒 KL + `Qwen4-35B-A3B` SeqKD 蒸馏（RTX 6000 Ada 9.1h，WT2 `10.407`、UC `3.903`，状态仅 **`34.0 MB` 缩小 941 倍**）。本机 8 GB RTX 5060 诚实实测暴露出彻底移除 8 层局部归纳头后存在心算偏差与 `2/3` 数字串换位错（`33.3%` NIAH），由此直接催生并验证了零短板的 `SNCE-HybridSWA-9B-1M`！

| 9B 百万上下文引擎（真实硬件同题对比） | 1M 状态显存 (BF16) | WT2 PPL ↓ | GSM8K (`N=50`) ↑ | **1M 逐字 NIAH** ↑ | **RTX 5060 64K NIAH** ↑ | **RTX 5060 峰值显存** | **RTX 5060 解码速度** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 原版 `Qwen/Qwen3.5-9B`（1M 全量 KV） | 32,000 MB *(爆显存)* | 8.086 *(BF16)* | — | 8 GB OOM | 8 GB OOM | **OOM (>36 GB)** | OOM |
| `SNCE-ZeroAttn-9B-1M`（100% 零注意力 W4A16） | **34.0 MB** *(941×↓)* | 10.407 *(BF16)* | 32.0% | 0.0% *(0/3)* | 33.3% *(1/3)* | **4.505 GB** *(漂移 0.000)* | 10.7 tok/s |
| **`SNCE-HybridSWA-9B-1M`（AWQ W4A16 + CUDA Graph）** | **153.5 MB** *(208×↓)* | **8.541** *(4-bit!)* | **94.0% (47/50)** | **100.0% (3/3)** | **100.0% (3/3)** | **4.27–5.31 GB** *(漂移 0.000)* | **39.5 tok/s** *(3.13×↑)* |

*完整原始日志：`results/snce_hybrid_swa_9b_1m_results.json`、`results/local_5060_hybrid_swa_9b_1m_bench.json`、`results/snce_zeroattn_9b_1m_results.json`、`results/local_5060_9b_1m_bench.json`。8 GB 显卡一键启动带 Tools 与 5 档思考强度的 Web 界面 + OpenAI `/v1` 接口：`python examples/web_chat_tools_5060.py --ckpt checkpoints/snce_hybrid_swa_9b_1m`（或命令行：`python examples/local_chat_9b_1m_5060.py --repo-id gulou69/SNCE-HybridSWA-9B-1M --ckpt checkpoints/snce_hybrid_swa_9b_1m`）。*

![9B 1M 上下文 8 GB RTX 5060 实机对比](assets/fig_9b_1m_rtx5060_comparison.png)

11. **Phase 10a + 10b 核心独门突破 — `SNCE-9B-Continual v2`：在本机 8 GB RTX 5060 上实证 9B 级零回放、无任务 ID、严格 0.00 遗忘 + 91.7% 未见改写闭卷持续学习！（`snce/continual_9b.py`，`results/local_5060_9b_continual_bench.json`、`results/local_5060_9b_continual_seal_v2_bench.json`）**：
    - **首次在 8 GB 消费级显卡（`5.47 GB` 峰值显存）上本地训练 9B 隔离图式库**：永久 100% 冻结 `Layers 0..15`（`AnchorBitExact = True`，`L0 / L15 max_diff = 0.000000`），通过 CPU 流式按需反量化反传算子（`_W4A16FrozenLinearFn`）仅微调 **MEMIT 对齐中高层事实皮层（`Layers 16..31`）**的隔离 `Bank_k`（`rank=48`，每域 `9.44M` 参数，双域合计落盘仅 `36.28 MB`，`0` 原始文本存储）。
    - **冻结深层语义锚点层位消融（`Layer 0` vs `Layer 11` vs `Layer 23`）**：全部达成 **`100.0%`** 三域无标签自动路由，冻结深层语义前缀将域间安全裕度较浅层 `Layer 0` 拓宽 **`1.7×–1.8×`**（`+0.806 / +0.764` vs `+0.440`）。
    - **9B SEAL 幻觉过滤与自主多视角闪卡生成**：在 50/50 实体毒化流上取得 **`100.00%`（30/30）**完美纯净度（`2.521` vs `5.025`）；且由冻结 9B 底座自身仅阅读原始 2 句简报（**零偷看测试改写**），自主生成并自校验 **`64 / 64`** 条多视角 Q&A 闪卡（`Orion` 40 + `Helios` 24，`0` 拒绝，`mean SEAL = 1.94–2.15`）。
    - **四步受控零回放闭卷消融（`Base → Orion-2027 → Helios-2028`，零 RAG）**：朴素单 LoRA 顺序覆盖（`D1 → D2`）使 Base 散文漂移 `+0.690` 且把 `Orion-2027` 惨洗掉 **`63.3%`**（`100% → 36.67%`）；将隔离库从顶层 `L24..31` 扩展至 MEMIT 事实层 `L16..31` 直接破除 `Kestrel/Valkyrie` 撞名强先验冲突，将 `Orion-2027` 改写闭卷暴提 **`+70.0%`（`23.33% → 93.33%`）**；再叠加自主 9B SEAL 闪卡后，**`Orion-2027` 精确/未见改写双冲顶 `100.0% / 100.0%`（30/30，`+76.67%`！）**、**`Helios-2028` 精确 `94.44%` / 未见改写 `83.33%`（`+38.89%`，双域改写均值 `91.67%`！）**——全程 **`100.0%` 三域自动路由**、Base 散文 **`15.876 → 15.876`（`0.000` 漂移）**、Base GSM8K **`83.33% → 83.33%`（`0.00%` 掉点）**！

![SNCE-9B-Continual v2 8 GB RTX 5060 零遗忘实证](assets/fig_9b_continual_zero_forgetting.png)

12. **Phase 11 自由能思考引擎突破 — `SNCE-9B-FreeEnergyThink`：过程级自由能验证器驱动 9B 自适应 `<think>` 早停与 `<1 ms` $O(1)$ 状态回滚回溯！（`snce/free_energy_think_9b.py`，`results/snce_9b_free_energy_think_bench.json`）**：
    - **亚毫秒级 $O(1)$ 脑状态无损回滚（仅 `4.43 GB` 峰值显存，完美适配 8 GB 显卡）**：利用 `SNCE-HybridSWA-9B-1M` 的 `52 MB` 递推态 + 零拷贝 SWA 指针回退，整座 9B 模型检查点快照/还原在 RTX 6000 Ada 上仅需 **`0.232 / 0.265 ms`**（本机 8 GB RTX 5060 上仅 **`0.50 / 0.69 ms`**），**`0.000000` 位级零误差**！
    - **75 道完全未见真题判别 AUROC 狂超 Token NLL `+0.400`**：严格仅在 `gsm8k train` 上训练 `0.142M`（`0.546 MB`）低秩残差 PRM（零接触测试集），在 `45` 道分层 `MATH-500` + `30` 道 `GSM8K test` 上达到 **`0.9355` 轨迹正误 AUROC**（零参数 `F_commit` 与 PRM 均达 **`0.9045`**），全面碾压传统 Token NLL 基线（`0.5360`）！
    - **帕累托前沿全面反超（诚实计入全部探针 Token 与真实墙钟耗时）**：
      - `Static-256` 暴跌至 `48.0%`；单条件消融 `FP-Only`（无自由能）崩至 `46.7%`（`-36%`）、`F-Only`（无不动点）掉至 `74.7%`（`-8%`）；
      - **`SNCE-FE-Halt`（双条件不动点 + 自由能 + PRM）**：各难度档位全部保持 **精确 `0.0%` 零掉点（`82.7% = 62/75`）**，同时砍掉 **`-43.6%` 思考 / `-36.4%` 总 Token（`1,022 → 650`），实测端到端提速 `1.59×`（`13.20s → 8.32s`）**！
      - **`SNCE-FE-Backtrack`（早停 + `<1 ms` 选择性回滚与 `FE-Vote`）**：无难度标签下对 `GSM8K` 实现 **`100%` 早停 / `0.0%` 误重试（`1.84×` 加速）**，自动将 **`3.0×`** 算力集中投向 `MATH Hard L4–5`（`40.0% → 46.7%`），总精度 **`84.0%` 反超无约束全预算 `82.7%`**（`75%` 回溯命中真错题、`0` 回退），且总 Token 仍少 **`15.0%`（`869` vs `1,022`，实测 `1.18×` 更快 `11.18s`）**！

![SNCE-9B-FreeEnergyThink Phase 11 帕累托前沿](assets/fig_9b_free_energy_think_pareto.png)

13. **Phase 12 JEPA 低参数低延时高理解模型实证 — 12a 潜空间算术边界 vs 12b `SNCE-JEPA-Understand-0.3B`（`snce/jepa_understand.py`，`results/snce_jepa_understand_0b3_results.json`，`results/snce_latent_jepa_0b6_results.json`）**：
    - **Phase 12a 诚实科学边界（`SNCE-LatentJEPA-0.6B`, 7.4K `GSM8K`）**：把多步精确十进制算术强压进 `K=8` 个连续潜向量（`0` 思考字、`463.7 ms` = 比 `<think>` 快 `20.6×`）会在 7.4K 训练集严重记忆过拟合（训练 `88.0%` → 测试 `18.5%`，vs 显式 CoT `51.0%`），实证精确符号进位演算仍需离散草稿纸，而非小数据连续向量。
    - **Phase 12b 纯非生成 12 层候选能量打分（`SNCE-JEPA-Understand-0.3B`）**：截断 `Qwen3-0.6B` 至 **12 层（核心层 `197.4M` / 总参 `356.2M`，`0.663 GB` BF16 / 估算 `0.182 GB` INT4）并跳过 `151K` `lm_head`**，在 `MNLI + BoolQ + SciQ` 上训练、于 **5 个官方未见划分（`2,500` 题）** 上实测：
      - **亚 12 ms 低开销候选决策**：单题均耗时 **`11.69 ms`**（同 2,500 题下较 28L 单次前向零样本 `14.90 ms` 快 **`1.27×`**；相对 80 题 `<think>` 生成样本 `3,527.7 ms` 延时比 `301.8×`，属不同输出形式），5 划分均值由 **`45.92%` 提升至 `72.84%`（`+26.92%`）**。
      - **诚实归因边界**：`+26.60%`（`72.52%`）主体增益来自 12 层监督候选打分本身；完整 JEPA + `SIGReg` 相对同层基线净多对 `+8/2,500` 题（`+0.32%`，精确 McNemar `p ∈ [0.169, 0.833]`，`BoolQ +12`、`ARC-C +1`，5 组有效秩上升，能量差 AUROC 均值 `0.7579 → 0.7575`）。独立三因素多随机种子消融与显式图式认知核心实验见 Phase 13。

![Phase 12 JEPA 低参数低延时理解模型实证](assets/fig_phase12_jepa_understand_0b3.png)

14. **Phase 13 受控图式认知核心实验（Exp A/B/C/D × 3 种子）与 Phase 12b 三因素独立诚实复验（`snce/schema_cognition.py`，`scripts/build_schema_cognition_bench.py`，`results/phase13_schema_cognition_results.json`）**：
    - **Exp A — 未见机构最小对角色互换反转（`N=1,200`, 0 实体重叠, 精确对数 McNemar）**：通用 `JEPA+SIGReg`（`V1`）反而拉低反转率（`33.5% → 16.5%`），而**实体不变正交图式分解（`z_struct ⊥ z_evid` + 改名同构对 JEPA）**相对等容普通判别器 `V0_plain`（`33.5%`, A1 一跳 `61.7%`）实现统计显著跃升——**`V2_schema_no_gate = 38.2%`（A1 `72.0%`, `p=0.0099`）**、**`V3_schema_full = 44.0%`（A1 `83.3%`, `+21.7%`, `p < 1e-6`，顽固旧名错误 `41.8% → 27.3%`）**！*（诚实边界：所有 12L 单步模型在未训练的 2 跳链 `A2` 上仅 `4.3–5.3%`，指明多步迭代绑定需求。）*
    - **Exp B — 未见图式来源监控与防幻觉（6 个完全未见测试图式、长度对齐中性填充句、同 4 选项池）**：28L 零样本把省略默认误报为事实的幻觉率高达 **`67.0%`**；梯度解耦的 **`V2_schema_no_gate`** 将默认误报率压至 **`0.33%`**、拿下最高未见图式答对率 **`81.26%`**，并在「省略文本问义务」防盲拒测试上狂超普通判别器 **`+17.67%`（`74.7%` vs `57.0%`）**（`SrcF1 86.8%`、`ConfF1 72.4%`）。*（诚实负向消融：`V3` 非分离 softmax 门控反向干扰来源头导致 `SrcF1` 降至 `55.8%`，证实门控梯度必须解耦。）*
    - **Exp C — 皮亚杰同化 vs 顺应（纯潜向量余弦门控，零元数据偷看）**：普通微调在 1 条临时洪水例外后把 24 个全新人物的通则**过覆盖 `94.4%–100.0%`**；SNCE 纯潜向量门控压至 **`0.0% ± 0.0%` 过覆盖**（`100%` 例外召回），并在 `m ≥ 2` 个不同上下文一致出现新规时触发顺应实现 **`100.0%` 未见人物迁移**。
    - **Part II — Phase 12b 独立三因素 × 3 种子诚实复验（`N=7,500` 配对样本，等活跃参 `11.81M`）**：等容量 `F0_plain_matched_cap`（**`71.37% ± 0.11%`**, `ARC-C 40.0%`）显著优于通用 `F2/F3/F4`（`69.99–70.27%`, `p = 0.00025–0.0045`），即使有效秩提升（`127 → 143`）——彻底厘清**通用 JEPA** 与 **实体不变图式分解** 的真实归因边界。

![Phase 13 图式认知四组实验与三因素诚实复验](assets/fig_phase13_schema_cognition.png)

15. **Phase 14 完全原创概念空间持续学习小模型 — `SNCE-JEPA-Brain`（仅 `3.22M` 可训练大脑 + `100.000%` 冻结 `Qwen3-0.6B` 壳体，零 LoRA、零在线 SGD、零原文存储！`snce/jepa_brain.py`，`scripts/build_jepa_brain_bench.py`，`scripts/train_eval_jepa_brain.py`，`examples/live_jepa_brain_chat.py`，`results/phase14_snce_jepa_brain_results.json`）**：
    - **全新范式突破**：将 **100.000% 永久冻结的极轻语言壳体**（`Qwen/Qwen3-0.6B`，位级 `0.000000` 权重漂移）与仅 **`3.22M` 参数（占壳体 `0.54%`，落盘权重 `12.32 MB`）的原创概念潜空间持续学习大脑**彻底解耦：
      1. **三路双向连续跨度原生流形提取器（`val`/`subj`/`sch`）**：在冻结 Layer-0 嵌入空间内无损直取连续跨度（移除扭曲未见词的 MLP），面向全部 `151,936` 词表零样本原样泛化；
      2. **100% 冻结 Bochner 随机傅里叶全息乘积核（`HolographicRFFKeyBinder`）**：$K((u_1,a_1),(u_2,a_2))=\exp(-\gamma^2(1-\cos(u_1,u_2)))\cdot\langle a_1,a_2\rangle$，数学上杜绝背诵训练人名表；
      3. **固定 $O(1)$ 正交 Delta 擦除双记忆（`M_ep`/`M_sch`，恒定 `37.0 MB` BF16，零原文存储）+ 精确 Gram-Schmidt 占据投影器（`P_ep`/`P_sch`：已知 `0.980` vs 未知 `0.015`，**`66×`** 分离）+ Delta 冲突寄存器（`C_ep`）**；
      4. **50 微秒零文本解码潜空间 2-Hop 绑定**：直接切片第一跳取出的原生概念槽 `Z_1[:, :6]` 绑定第二跳关系键 `k_2`（`0` `<think>` token！）。
    - **5 大 100% 未见实体流式套件正面实测（0% 人名/项目/城市/前缀重叠，RTX 6000 Ada）**：
      - **全面超越强公平 `BM25_RAG_Top3`（存储无界原文）**：**S1 未见召回 `71.7%` vs `68.3%`（`+3.4%`）**、**S2 动态覆写 `67.5%` vs `62.5%`（`+5.0%`）且陈旧事实残留 `0.0%` vs `30.0%`**、**S3 冲突检测 `100.0%` vs `0.0%` 与零幻觉拒答 `100.0%`（`0.0%` 幻觉）**、**S4 皮亚杰单次例外过覆盖 `0.0%` / 未见实体迁移 `100.0%` vs `0.0%`**、**S5 未见 2-Hop 潜空间推理 `42.5%` vs `12.5%`（`3.4×`、`0` `<think>` token）**。
      - **碾压 `Online LoRA (r=16)`**：实时学习快 **`51.6×`（`8.26 ms/条` vs `426.0 ms/条`）**、底座漂移 **`0.000000`** vs **`+55.62` PPL 灾难性遗忘**、脑区查询仅 **`7.15 ms`**（端到端直答 `108.0 ms`）。
      - **4 组因果消融逐一坐实**：移除 Delta 擦除致 S2 暴跌 `67.5% → 15.0%`（`-52.5%`，陈旧残留 `0% → 15%`）；移除双图式记忆 `M_sch` 致 S4 迁移归零 `100.0% → 0.0%`；移除 Gram-Schmidt 门控致 S3 拒答与冲突双归零 `100.0% → 0.0%`（幻觉 `0% → 100%`）；关闭 2-Hop 致 S5 归零 `42.5% → 0.0%`。
      - **诚实局限边界**：当前仅训练了 5 类闭合属性关系，`S1=71.7%`、`S4 控制保留=50.0%`、`S5 2-Hop=42.5%`（偶发罕见词截断如 `Geneva → Gene.`），为下一阶段开放关系扩展指明方向。

![Phase 14 SNCE-JEPA-Brain 实测结果](assets/fig_phase14_snce_jepa_brain.png)

16. **Phase 15 100% 从零原创多模态零注意力原生引擎 — `SNCE-VL-JEPA-Native`（`136.86M` 参数、`0` 层自注意力、推理期 `0.0%` Qwen 权重、文本+视觉+语音三模态全独立！`snce/native_vl_jepa.py`、`scripts/build_native_vl_jepa_bench.py`、`scripts/train_eval_native_vl_jepa.py`、`examples/demo_native_vl_jepa.py`、`results/phase15_native_vl_jepa_results.json`）**：
    - **零外挂壳体、零注意力、零 Token 生成原创架构**：100% 从随机初始化从零训练（底座 `261.04 MB` BF16 / 估算 `71.78 MB` INT4；含双持续学习银行的完整独立权重 `291.76 MB`，**`0` 层 `MultiheadAttention`/SDPA、推理期 `0.0%` Qwen/ViT 权重、`0` 生成 Token**）。统一融合分解 151K 中英文本 Stem（`19.55M`）+ 纯 ConvNeXt 视觉 Stem（`6.05M`, `224×224→49` token）+ 2D 时频等变卷积语音 Stem（`2.30M`, `80-Mel→16` token）→ 12 层 SNCE 正交 `DeltaProduct (n_h=2)` 主干（`92.63M`，含冻结 `L0–L1` 无监督 `24×4` 球面 K-Means 多原型锚点与可热插拔隔离图式库 `L2–L11`）→ 动作条件 VL-JEPA 世界模型 + 潜空间 System-2 自由能精炼 + 无生成 Bi-SNCE 参数指针（`16.33M`，`0.0%` JSON 语法错误）。强教师 `Qwen3-Embedding-4B`（`4.02B`）**严格仅用于 Stage 1 概念蒸馏（1.2 万开放域中英句），推理期彻底丢弃**。
    - **12 域 24 工具严格零泄漏中英三模态基准正面实测（0% 实体与工具重叠，RTX 6000 Ada）**：
      - **碾压严格等参自注意力 Transformer（`136.77M`, 12 层注意力，完全相同 Stage 1–2 配方）**：Base 三模态执行 **`92.60%` vs `73.68%`（`+18.92%`！）**——文本 `100.0%` vs `99.48%`、视觉 `100.0%` vs `96.88%`、**跨说话人语音 `71.88%` vs `3.75%`（`+68.13%`！）**、三模态一致 `100.0%`、4 路认识论守门 `94.40%` vs `93.23%`、**无生成参数指针 EM `40.45%` / F1 `68.87%` vs `22.57%` / `56.14%`（`+17.88% EM`，零样本参数 EM `20.0%` vs `5.5%`）**，且 `L=4096` 前向快 **`1.77×`**（`49.28 ms` vs `87.36 ms`）。*（诚实取舍：双向同参 Transformer 在纯文本零样本工具匹配上更高：`88.0%/83.0%` vs SNCE `72.0%/62.0%`。）*
      - **越级对抗 `27.4×` 更大的生成式多模态模型 `Qwen2.5-VL-3B-Instruct`（`3.75B`, `7.37 GB` 显存）**：文本 Base **`100.0%` vs `98.44%`**、Zero-Shot 4-Way **`72.0%` vs `72.5%`**、视觉界面文档 **`100.0%` vs `15.62%`**、参数 F1 **`68.87%` vs `63.24%`**（EM `40.45%` vs `55.47%`）、且原生支持语音（3B VLM 不支持），GPU 推理仅 **`28.83 ms`（比 3B VLM `344.7 ms` 快 `12.0×`！）**，甚至**纯 CPU 独立运行仅 `66.44 ms`（仍比 3B VLM 跑 GPU 快 `5.2×`！）**。
      - **Stage 3 零回放三模态持续学习（`Base → 医疗 → 风控`）与 4 组因果消融**：锚点/基座权重位级零漂移 **`0.000000`**，零任务 ID 三域自动路由 **`88.70%`**（Base `91.93%` / 医疗 `87.50%` / 风控 `86.67%`），**Base 遗忘 `0.00%`（Oracle）/ `0.49%`（自动路由）** vs 朴素全参微调 **`63.65%` 灾难性遗忘**（三域均分 **`67.37%` vs `46.87%`**，两新域文本与三模态均达 **`100.0%`**！）。防捷径消融去图视觉从 **`100.0% → 6.25%`**、去声语音从 **`71.88% → 6.25%`**（精确随机值）；去掉 Stage 1 强教师蒸馏使 Base 崩塌 **`92.60% → 6.91%`**；System-2 `K=3` 提升认识论守门（`93.88% → 94.40%`）与自由能 AUROC（`0.8179 → 0.8354`）。
      - **诚实局限边界**：非生成引擎（不可写开放长文）；冻结 `L0–L1` 感官锚点在确保 `0.000000` 不漂移的同时，限制了 Stage 3 未见新域单模态纯语音/纯视觉表现（`0% / 6.7–36.7%`，远低于新域文本与三模态 `100%`），且预学习无监督 OOD AUROC 为 `0.602/0.542`，指明了下一步引入轻量可切换感官适配器的优化方向。

![Phase 15 SNCE-VL-JEPA-Native 原生三模态实测结果](assets/fig_phase15_native_vl_jepa.png)

---

## 快速上手

```bash
pip install -e .
python examples/quickstart_demo.py
pytest -v tests/
```

```python
import torch
from snce import SNCEMatrixModel, SNCESchemaIsoModel, SNCEJEPAModel, SNCEFreeEnergyModel

# 1. 纯零注意力 O(1) 递推生成（零 KV Cache）
model = SNCEMatrixModel(vocab_size=50304, d_model=512, num_layers=8, num_heads=8)
prompt_ids = [15496, 995]
generated_ids = model.generate_recurrent(prompt_ids, max_new_tokens=32, temperature=0.7)

# 2. SNCE-FreeEnergy (Route B): DeltaProduct + 任意 K 域 EMA 隔离 + System 2 自由能推理
fe_model = SNCEFreeEnergyModel(
    vocab_size=50304, d_model=512, num_layers=8, num_heads=8,
    num_householder=2, decoupled_gates=True, use_system2=True,
)
logits, info = fe_model(
    torch.randint(0, 50304, (1, 32)),
    think_steps=4, adaptive_halt=True, return_aux_dict=True,
)
gen_ids, meta = fe_model.generate_recurrent(prompt_ids, max_new_tokens=32, think_steps=4, adaptive_halt=True)
```

## 仓库目录结构

```text
SNCE-ZeroAttention/
├── snce/                 # 核心模块（Matrix-FHRR、DeltaProduct+KDA、MLACausalAttention、2D-Tiled Triton 内核、JEPA/SIGReg、MultiDomainBank、FreeEnergySystem2、FastWeightTTT & EpisodicSpanStore、SEAL/Sleep、LiveEvolve）
├── scripts/              # 预训练（含 1.5B 双轨）、零样本评测、SNCE-JEPA 消融、Route B 自由能验证、Phase 3–9 全量实测、1.7B/9B 蒸馏与 AWQ-W4A16 打包脚本
├── docs/                 # 阶段技术报告（SNCE_FREE_ENERGY_TECHNICAL_REPORT.md）与架构对比/弱项优化路线图（SNCE_ARCHITECTURE_COMPARISON_AND_OPTIMIZATION_ROADMAP.md）
├── results/              # 全部原始实测 JSON 与实验日志（Phase 1–15 全量可复现）
├── paper/                # LaTeX 技术论文（18 页 PDF + .tex 源码 + 18 张高清矢量图 + 绘图脚本）
├── assets/               # README 展示用高清图表 PNG
├── examples/             # 一键演示、纯原生零 Qwen 三模态演示（`demo_native_vl_jepa.py`）、实时持续学习交互终端（`live_jepa_brain_chat.py`）、本机 8 GB RTX 5060 命令行启动器（1.7B & 9B-1M）及 Gradio 6 + OpenAI `/v1` Tools 网页服务（`web_chat_tools_5060.py`）
├── tests/                # Pytest 并行/递推等价性、System 2、LiveEvolve、KDA、Hybrid 3:1、FastWeightTTT、SpanStore、Qwen3-1.7B、Qwen3.5-9B-1M ZeroAttn/Hybrid-SWA、AWQ-W4A16、CUDA-Graph、9B 持续学习、9B 自由能思考、Phase 12 JEPA、Phase 13 图式认知、Phase 14 SNCE-JEPA-Brain 与 Phase 15 SNCE-VL-JEPA-Native 单测（47 项全通）
├── pyproject.toml        # 标准 Python 可安装包配置
├── README.md             # 英文文档
├── README_zh.md          # 中文文档
└── LICENSE               # MIT-NC 非商业开源协议（Copyright 2026 gulou）
```

## 开源协议（MIT-NC）

本项目采用 **MIT 非商业许可协议（[MIT-NC](LICENSE)）**（Copyright © 2026 gulou）：
- **允许**：免费用于学术研究、教学、评测及个人非商业用途的使用、复制、修改与再分发。
- **限制**：未经版权持有人（`gulou`）事先书面许可或单独商业授权，禁止将本代码、模型权重或衍生作品用于任何商业用途（包括但不限于商业产品集成、收费 API / SaaS 服务或盈利性分发）。

## 已闭合短板与下一阶段研究前沿（Phase 1–12 全部验收）

Phase 5–12 已系统闭合全部核心算法、算子、消费级部署、9B 持续学习、自适应思考推理与低延时 JEPA 理解前沿（**`37/37` 单测全通**、`AnchorBitExact = True`），最终交付四件套真机实证闭环：**`SNCE-HybridSWA-9B-1M`**（GSM8K `94.0%`、1M NIAH `100%`、`153.5 MB` 恒定态、`39.5 tok/s` `CUDA Graph` 解码）+ **`SNCE-9B-Continual v2`**（`5.47 GB` 本地训练：`0.000` Base 漂移、`Orion 100.0%` + `Helios 83.33%` 未见改写闭卷）+ **`SNCE-9B-FreeEnergyThink`**（`0.9355` 未见 AUROC、`FE-Halt` 零掉点实测提速 `1.59×`、`FE-Backtrack` 精度反超全预算 **`84.0% > 82.7%`** 且总 Token 仍少 `15.0%`）+ **`SNCE-JEPA-Understand-0.3B`**（12 层 `197M` 核 / 零生成头、`11.69 ms` = 比 `<think>` 快 `301.8×`、2,500 题 5 基准 `72.84%` vs `45.92%`，含 100% 零样本 OOD `ARC-Challenge`）。完整阶段复盘与剩余前沿研究方向：[docs/SNCE_FREE_ENERGY_TECHNICAL_REPORT.md](docs/SNCE_FREE_ENERGY_TECHNICAL_REPORT.md) 与 [docs/SNCE_ARCHITECTURE_COMPARISON_AND_OPTIMIZATION_ROADMAP.md](docs/SNCE_ARCHITECTURE_COMPARISON_AND_OPTIMIZATION_ROADMAP.md)。

## 引用

```bibtex
@misc{gulou2026snce,
  title  = {Schema-Native Cognitive Engine (SNCE): Zero-Attention Sequence Modeling via Matrix-FHRR Delta Memory and Layer-0 Invariant Fisher Schema Isolation},
  author = {gulou},
  year   = {2026},
  url    = {https://github.com/gulou99/SNCE-ZeroAttention}
}
```

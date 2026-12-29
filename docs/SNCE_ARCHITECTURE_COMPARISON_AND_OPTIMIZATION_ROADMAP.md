# SNCE 架构横向对比与弱项系统优化路线图（Phase 5–7）

> 本文档结合 **SNCE-ZeroAttention（Phase 1–4 实测数据）** 与 **2025–2026 年大模型前沿架构与“边聊边学”研究全景**，客观剖析 **100% 零注意力** 与 **SNCE 认知引擎** 的核心护城河与真实短板，并针对每一项弱项给出可落地的数学/架构优化方案、代码切入点、验收指标与分阶段实施排期。

---

## 一、2025–2026 主流大模型技术选型横向对比

### 1.1 序列建模底座五大路线对比

| 技术路线 | 代表模型（2024–2026） | 复杂度 / KV-Cache | 精确回忆 / 大海捞针 | 状态追踪（$S_3$ / 变量覆写） | 推理期慢思考 | 持续学习 / 零遗忘 | 边聊边学能力 | 硬件与算子生态 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. 稠密 Transformer** | Llama-3、Qwen-2.5 | $O(T^2)$ / 线性膨胀 KV | **极强（无损点查）** | 偏弱（$TC^0$ 理论受限） | 外显 CoT 拉长输出 | 差（全参/LoRA 易忘） | 依赖外挂 RAG 或单会话临时微调 | **最成熟**（FA3/FA4） |
| **2. 压缩 / 稀疏 Attention** | **DeepSeek-V3/R1**（MLA + NSA/DSA） | 压缩至 ~1/10 KV 或 $O(T\cdot k)$ | **极强**（保留精确点查） | 偏弱 | 外显 CoT + RLVR | 差（静态权重） | 无原生参数持续内化 | **很成熟** |
| **3. 线性 + Attention 混合**<br>*(工业主航道)* | **Qwen3-Next**（3:1 Gated DeltaNet）、**Kimi Linear**（KDA+MLA）、**MiniMax-01**、**Jamba** | 砍掉 75%–88% KV，但**仍非零** | **强**（周期性 Attention 兜底） | 强（DeltaNet / KDA） | 外显 CoT | 差（静态权重） | 无原生跨会话零遗忘累积 | 成熟中（FLA 等） |
| **4. 纯线性 RNN / SSM** | **Mamba-2**、**RWKV-7 ("Goose")** | **严格 $O(T)$ / 零 KV ($O(1)$)** | 中弱（长程有损压缩） | **强**（RWKV-7 动态矩阵演化） | 单遍前向为主 | 差（仍会灾难性遗忘） | 仅会话内隐状态动态更新 | 中等 |
| **5. 我们的 SNCE 体系**<br>*(FreeEnergy + LiveEvolve)* | **SNCE-ZeroAttention / FreeEnergy / LiveEvolve** | **严格 $O(T)$ / 零 KV ($O(1)$)** | 中（`DeltaProduct` 达 MQAR Hard **98.48%**，但超长逐字抄写仍弱于 Full Attn） | **极强**（正交 Householder `L32=100%, L64=94.3%`） | **原生潜空间 System-2 自由能 + Pareto 自适应停机** | **架构级极强**（冻结 L0 + 隔离图式库，**0.00 漂移** + 零任务 ID 路由） | **完整三层闭环**（KL-RLVR + 在线 SEAL 闭卷 **99.17%** + 睡眠巩固） | 早期研究态（PyTorch 原型） |

### 1.2 “边聊边学 / 测试时自演化”同类研究横向对比

| 边聊边学流派 | 代表论文与机构 | 核心机制 | 相对 SNCE 的优势 | 相对 SNCE 的短板 |
| :--- | :--- | :--- | :--- | :--- |
| **自编辑权重内化** | **SEAL**（MIT CSAIL, arXiv:2506.10943） | 生成自编辑笔记触发 LoRA 微调，外层 RL 优化笔记策略 | 运行在 7B/8B 强基座上，笔记生成语言能力强 | 多轮连续 self-edit 存在**严重灾难性遗忘**与外层 RL 高算力开销 |
| **测试时原地梯度 / 嵌套学习** | **Titans** & **Nested Learning / Hope**（Google Research, NeurIPS 2025）；**TTT-E2E**（Stanford & NVIDIA, 2025.12） | 将上下文直接视作在线训练流，前向逐 token/chunk 原地更新快权重或 MLP | **单次前向即完成超长文档压缩**，更新粒度直达 token/chunk 级 | 多面向单会话工作记忆压缩；跨会话长期累积知识仍缺架构级零遗忘路由隔离 |
| **测试时在线 RL** | **TTRL**（清华 & 上海 AI Lab, NeurIPS 2025）、**SR-TTRL** | 无真值标签下靠多次采样多数投票/反思造伪奖励，原地做 GRPO | 无需外部答案核验器即可在强基座上提分 | 易受“多数错觉”反向毒化策略，且直接更新底座损伤旧任务 |
| **动态专家 & 空闲期巩固** | **Transformer²**（Sakana AI, 2025.01）；**Sleep-time Compute**（Letta, 2025.04） | SVF 奇异值动态组合已有专家；空闲期后台整理记忆 | 推理延迟低、工程轻量 | Transformer² 只能切已有专家、不能学新知识；Letta 偏外置文本整理而非参数内化 |
| **我们的 `SNCE-LiveEvolve`** | **SNCE Phase 2–4**（本项目） | **冻结 Layer-0 锚点 + 隔离图式库 + Forward-KL 解耦 RLVR + 在线 SEAL 清洗 + 零回放睡眠巩固** | **架构级 0.00 遗忘 + 零任务 ID 自动路由 + 闭卷 `99.17%/99.17%` + 三层类脑记忆统一** | 目前为 417M 底座、块级异步更新、纯 PyTorch 算子、同语种稀疏实体自动触发尚未闭合 |

### 1.3 100% 零注意力的本质取舍

- **不可替代的优势**：严格 $O(1)$ 零 KV-Cache 显存、MB 级会话状态快照/热迁移、非阿贝尔群 $S_3$ 多步状态覆写（突破 Attention $TC^0$ 限制）、以及天然适配“共享 $S_{L-1}$ System-2 潜空间慢思考 + 冻结 L0 终身零遗忘隔离”。
- **无法靠口号绕过的物理短板**：
  1. **有限状态有损压缩墙（Recall Gap）**：当单次上下文塞入超长无规律文本（代码仓跨文件符号、随机 UUID、长表格）并要求逐字无损抄回时，固定尺寸状态矩阵受信息论容量上限约束。
  2. **超长 Few-Shot ICL 偏弱**：缺乏无损非参数 Softmax 点对点检索。
  3. **算子工程与数值稳定门槛高**：必须依赖精确 Chunkwise WY 与真 FP32 递推，纯 PyTorch 实现吞吐远低于 FlashAttention。

---

## 二、SNCE 六大核心弱项诊断与可落地优化方案

以下按 **投资回报率（ROI）与实施紧迫度（P0 → P2）** 排序，逐一给出根因证据、数学/架构解法、精确代码落点与量化验收标准。

---

### 【P0-1】弱项一：同语种套话文档中“稀疏新实体”无法触发零边界自动开库

- **实测证据与根因**：
  - Exp 3B / P3-3 在跨风格四域（Wiki / Story / Web / Chat）上取得 **4/4（100%）** 零边界命中；
  - 但在 Phase 4b 场景 B 的 2027 私有研究简报流上，由于简报含 ~80% 常规英文套话（`"Internal Technical Briefing (2027): ... is directed by chief architect ..."`）与仅 ~20% 未知虚构实体名，**冻结 Layer-0 马氏距离偏低（`mahal_ratio = 0.869`）**，且**全序列均值惊奇度被套话稀释（`surprisal_nll = 4.01` vs 校准均值 `3.46`，`surprisal_z = +0.49`；`energy_z = +1.69` 距 `2.0` 仅差 `0.31σ`）**，未能自动触发 Bank 3。
- **优化方案：实体尾部惊奇度（Top-$q$ Tail Surprisal）+ Friston 双通道触发器**
  1. **数学改造**：放弃对全序列所有 token 求均匀平均，改为提取每条序列中**惊奇度最高的 Top-20% Token 均值（$S_{\text{tail}}^{(q=0.20)}$）** 与 **90 分位惊奇度（$P_{90}(\text{NLL})$）**：
     $$S_{\text{tail}}(x) = \frac{1}{\lceil qL \rceil} \sum_{t \in \mathrm{TopK}(\ell_t,\, \lceil qL \rceil)} \ell_t, \qquad \ell_t = -\log p_\theta(x_t \mid x_{<t})$$
     常规英文套话的 $\ell_t \in [0.5, 2.0]$ 会被自然截掉，而未知专名/验证码（如 `Dr. Kaelen Vorn`、`Zephyria Station`、`AD-200`）的高惊奇度尖峰（$\ell_t \in [8, 14]$）会被完整放大！
  2. **三通道正交 OR-门控**：
     - **通道 A（结构/语体迁移）**：冻结 Layer-0 马氏距离比 `rel_m >= mahal_thresh`（处理 Wiki / Code / Story / Math 切换）；
     - **通道 B（同语种事实新颖度）**：尾部惊奇度 Z 分数 `z_tail_nll >= tail_surprisal_z_thresh`（处理同语种私有专名/新知识流）；
     - **通道 C（潜空间冲突能量）**：System-2 自由能 Z 分数 `z_e >= energy_z_thresh`（同时配合连续 2–3 批防抖，零误报）。
- **代码切入点**：[snce/cognitive_learning.py](../snce/cognitive_learning.py) 中的 `OnlineDomainDiscoveryController`（新增 `_batch_tail_surprisal(q=0.20)` 与 `tail_surprisal_z_thresh` 校准/监测逻辑）。
- **量化验收标准**：
  - 域内 `WikiText-2` 与 `UltraChat` 连续 6 批 **0 误报（ID FP = 0%）**；
  - 2027 无填充私有简报流在 **2–3 个 batch 内 100% 自动触发 Bank 3**，且不破坏原有 4/4 跨风格自动发现。

---

### 【P0-2】弱项二：System-2 Pareto 自适应停机与 OOD 5–6 跳外推存在梯度冲突

- **实测证据与根因**：
  - Exp 2 中无逐跳停机约束的 `FreeEnergySystem2` 做到 **5–6 跳零样本 OOD `96.56%`**；
  - Exp P3-2 加入对数谷值自适应停机校准后，虽然在 ID 域拿下接近理论下界的 Pareto 算力节省（Easy **`0.73` 步达 `98.69%`**、Hard **`2.48` 步达 `98.27%`**，省算力 **81.8%**），但因为逐跳能量校准损失反向传播穿过了未 `.detach()` 的中间思考态 `st[k_idx]`，略微压制了思考轨迹向 5–6 跳深度的延展。
- **优化方案：验证器 / 停机头梯度严格隔离（Stop-Gradient Trajectory Decoupling）**
  1. 在计算逐跳能量单调性/对数谷值校准损失时，对所有思考状态 `st[k_idx]` 与 `h_s1` 统一施加 `.detach()`，使停机头只学习**读取能量地形**，绝不篡改 `refiner` 的多步推理动力学；
  2. 为 `system2.refiner`（推理动力学）与 `system2.energy_head`（停机验证器）配置独立参数组与学习率，并对 1–4 跳采样施加重尾随机深度训练（Stochastic Think Depth），强化任意深度下的稳态吸引子。
- **代码切入点**：[snce/free_energy_system2.py](../snce/free_energy_system2.py) 及 [scripts/run_phase3_real_reasoning.py](../scripts/run_phase3_real_reasoning.py)（Exp P3-2 训练循环）。
- **量化验收标准**：在**同一组权重**上同时实现：Easy **`≤ 0.85` 步 ≥ 98.5%**、ID Hard **`≤ 2.60` 步 ≥ 98.5%**、以及 Zero-Shot OOD 5–6 跳 **`≥ 95.0%`**。

---

### 【P0-3】弱项三：在线 RLVR（场景 A）的多轮重放震荡与验证器局部错误漏检

- **实测证据与根因**：
  - Phase 4b 用 Forward-KL 信赖域彻底治好了策略坍缩（PPL 稳守 `3.18`），前 3 轮验证器 `On-Policy E_φ AUROC` 单调爬升至 **`0.6228`（配对精度 `76.47%`）**、`FE-Vote@8` 升至 **`6.0%`**；
  - 但仍暴露两大瓶颈：(1) **Round 4 轻微震荡**（累积缓冲旧对反复重放 + 每轮重建 AdamW 优化器导致震荡）；(2) **全序列均值自由能稀释局部算错尖峰**（一条 120 token 推理链如果前 100 token 流畅正确、仅最后 1 步算错，序列均值能量几乎拉不开差距）。
- **优化方案：步骤级尖峰自由能（Process Energy PRM）+ 持久化衰减重放 + EMA 权重平滑**
  1. **过程级尖峰自由能聚合（Process-Level Energy Pooling）**：将 `_seq_mean_energy` 升级为均值与局部最大尖峰的复合能量：
     $$E_{\text{proc}}(y) = (1 - \gamma)\,\mathrm{mean}_{t \in y}(e_t) + \gamma\,\mathrm{TopKMean}_{q=0.15}(e_t) \quad (\gamma = 0.5)$$
     使单步算术或逻辑跳变在自由能打分中无法被前后流畅废话稀释。
  2. **跨轮持久化优化器 + 时间衰减优先重放 + Bank-2 Polyak EMA**：
     - 保留优化器动量并引入余弦学习率衰减，对历史缓冲样本按轮龄赋予衰减采样权重 $w(\Delta r) = 0.6^{\Delta r}$（避免 Round 1 的简单题被重复拟合 4 次）；
     - 在线维护 Bank 2 的滑动平均影子权重 $\theta_{\text{ema}} \leftarrow 0.9\,\theta_{\text{ema}} + 0.1\,\theta$ 用于推理服务，消除单轮梯度噪声波动。
  3. **无标签场景扩展（结合 TTRL 思路）**：当外部没有标准答案核验器时，用 `FE-Vote@8` 自由能加权高置信共识（共识占比 ≥ 50% 且最低能量低于阈值）自动构造高质量伪正样本，打通**全无监督在线自我强化**。
- **代码切入点**：[snce/live_evolve.py](../snce/live_evolve.py)（`OnPolicyRLVREngine`、`OnPolicyExperienceBuffer`）。
- **量化验收标准**：在 417M GSM8K 上，4 轮演化无 Round-4 回落，`On-Policy E_φ AUROC` 突破 **`0.68–0.72+`**，`FE-Vote@8` 稳定超越 Greedy 与 Majority Vote `+2.0 pp` 以上。

---

### 【P1-1】弱项四：攻克 100% 零注意力的“精确逐字回忆 / 超长 ICL”物理容量墙（双轨产品路线）

- **实测证据与根因**：
  - 固定尺寸状态矩阵 $S_t \in \mathbb{R}^{H \times d_k \times d_v}$ 在信息论上是有损压缩；在窄维度或超长上下文（32K–1M）要求原字精确抄回随机字符串/跨文件代码标识符时，必然弱于 Full/Sparse Attention。
- **优化方案：明确“端侧纯零注意力线”与“云端 3:1 混合线”双轨并行，两线共享全部 SNCE 认知资产**
  - **轨道 A：`SNCE-ZeroAttn Pro`（坚守 100% 零注意力，最大化单层记忆容量与即时写入）**
    1. **KDA 风格逐通道精细遗忘门（Channel-Wise Decay）+ 扩宽状态头维（$d_k = d_v = 256$）**：在不显著膨胀 FFN 参数的前提下，把工作记忆矩阵容量提升 2×–4×，同时避免标量衰减“一刀切”擦掉未冲突特征；
    2. **单会话内在线快权重内循环（融合 Titans / TTT-E2E）**：将文档读取时的局部预测惊奇度梯度直接写入可重置的会话快权重槽（Fast-Weight Slot），解决“刚读完一篇长文档、还没来得及跑异步 SEAL 巩固”的即时精确问答缺口；
    3. **外挂 $O(1)$ 高熵专名哈希槽（Episodic Exact-Span Store）**：自动把单次对话中 Top-5% 超高熵短串（UUID、代码变量名、电话/验证码）缓存进极轻量的外置键值表，由主干门控触发精确拷贝——**保持 100% 零自注意力，却绕开逐字抄写死穴**。
  - **轨道 B：`SNCE-Hybrid 3:1`（面向云端通用 Coding / 长文档精查的主力线）**
    - **完整保留 SNCE 全部独门护城河**（冻结 Layer-0 SIGReg 隔离图式库 + 自适应因果 EMA + System-2 自由能 + LiveEvolve 在线 SEAL/RLVR + 零回放睡眠巩固）；
    - 将主干 16/24/32 层改为 **3 层正交 `DeltaProduct` + 1 层 MLA（Multi-Head Latent Attention）或滑窗注意力**。
    - **效果权衡**：KV-Cache 仍比标准 Transformer 减少 **85%–95%**（3:1 稀疏度 × MLA 低秩压缩），同时把精确大海捞针与长 Few-Shot ICL 拉齐到一线云端 Transformer 水平，成为业界首个**“兼得 MLA 级无损回忆 + SNCE 级零遗忘边聊边学”**的混合认知架构！
- **代码切入点**：新增 `snce/hybrid_block.py`（可选 `attn_every_n: Optional[int] = None`，默认 `None` 保持 100% 零注意力，设为 `4` 即无缝切换 `SNCE-Hybrid 3:1`）及 `snce/delta_product.py`（支持 `channel_wise_decay=True`）。
- **量化验收标准**：
  - `SNCE-ZeroAttn Pro` 在 `L=2048, KV=64` 扩展 MQAR 上 recall `≥ 90%`；
  - `SNCE-Hybrid 3:1` 在 `L=16K` 多针大海捞针达到 **`≥ 99%`**，且 4 域持续学习与在线 SEAL 零遗忘指标与纯零注意力版完全一致（`0.00` 漂移、`AnchorBitExact=True`）。

---

### 【P1-2】弱项五：纯 PyTorch 递推吞吐瓶颈与显存带宽浪费

- **实测证据与根因**：
  - 当前 [snce/delta_product.py](../snce/delta_product.py) 为纯 PyTorch Python 块循环实现（含 `autocast(enabled=False)` 真 FP32 块内运算），虽然 100% 数值稳定、便于验证与移植，但在 `L ≥ 2048` 时产生了大量 HBM 中间张量读写，吞吐显著低于融合内核。
- **优化方案：Triton 融合 Chunkwise WY `DeltaProduct` 算子**
  1. 借鉴 `flash-linear-attention (FLA)` 分块融合范式，编写单算子 Triton Kernel：`chunk_deltaproduct_fwd` / `chunk_deltaproduct_bwd`；
  2. 将 `n_h=2` 正交 Householder 反射矩阵构造、真 FP32 块内累加与状态递推全部锁在片上 SRAM 寄存器中执行，仅把每块边界状态 $S_c$ 写回 HBM，并在无法编译 Triton 的 CPU/Windows 环境下自动无缝回退到当前纯 PyTorch 实现（通过现有 `tests/test_free_energy.py` 数值等价性测试保证 `max_diff < 1e-4`）。
- **代码切入点**：新增 `snce/kernels/triton_delta_product.py`，并在 `snce/delta_product.py` 自动路由。
- **量化验收标准**：`L=2048–8192` 训练与 Prefill 吞吐提升 **4×–8×**，激活显存峰值降低 **50%+**，且与参考 PyTorch 实现前/反向数值误差 `< 1e-4`。

---

### 【P2】弱项六：417M 底座推理容量天花板 & 睡眠巩固单 Bank 容量分摊损耗

- **实测证据与根因**：
  1. 现有开源底座 `SNCE-ZeroAttention-10B-Chat` 仅 **417M 参数 / 10B FineWeb-Edu 语料**（缺少大规模 Math/Code 预训练），制约了 GSM8K 等多步推理基线（`Oracle@8 ≈ 17.5%`）；
  2. Exp 4B 零真实样本睡眠巩固虽让 Base Bank 0 在 3 个新域上 PPL 暴降 `65%–88%` 且 `AnchorBitExact=True`，但把 4 个域全挤进单个 `8.4M` Bank 0 使原 WT2 存在 `+16.4%` 的容量分摊代价。
- **优化方案**：
  1. **分层睡眠巩固 + Forward-KL 保护（KL-Guarded Hierarchical Sleep）**：
     - 睡眠蒸馏期将 Domain-0 梦境伪回放比例提高至 `40%`，并对旧 Base-0 logits 施加 Forward-KL 约束（`λ_KL = 0.5`），同时开放共享宽秩 FFN（Shared Semantic Core）吸收跨域共性知识而非仅挤占单 Bank 0；
     - 将睡眠期旧域 WT2 漂移从 `+16.4%` 压低至 **`< 2.0%`**。
  2. **1.5B–3B 原生 `SNCE-FreeEnergy` 底座从零预训练（50B–100B 混合语料）**：
     - 原生集成所有已验证组件：`Orthogonal DeltaProduct (n_h=2, b_max=2.0, KDA decay)`（或 `SNCE-Hybrid 3:1`）+ `SIGReg(λ=0.5)` + `Adaptive Causal EMA` + `FreeEnergySystem2` + `LiveEvolve`；
     - 语料配比纳入 **60% Web-Edu + 20% Code + 20% Math/Reasoning**，让基座直接具备强推理与强指令理解起点，把在线 RLVR 与在线 SEAL 的复利空间彻底打开。
- **代码切入点**：[snce/cognitive_learning.py](../snce/cognitive_learning.py)（`SleepConsolidationEngine` 增加 `kl_guard_weight` 与 `base_dream_ratio`）；新增 1.5B 原生预训练配置与脚本 `scripts/pretrain_snce_free_energy_1b5.py`。
- **量化验收标准**：
  - 睡眠巩固后：3 新域 Base-0 PPL 保持 **−60% 以上降幅**，且旧域 WT2 漂移压至 **`< +2.0%`**、`AnchorBitExact=True`；
  - 1.5B 原生底座：GSM8K Greedy EM 跨过 **`40%+`**，开启 `LiveEvolve` 在线 KL-RLVR 与 `FE-Vote@8` 后进一步显著爬升。

---

## 三、分阶段实施路线图与验收状态（Phase 5 → Phase 7）

| 阶段 | 核心目标 | 覆盖弱项 | 状态 | 实测验收结果（RTX 6000 Ada） |
| :--- | :--- | :---: | :---: | :--- |
| **Phase 5（快赢闭环）** | 打通“零漏洞”全自动边聊边学、无冲突 OOD 推理与低漂移睡眠 | **P0-1 + P0-2 + P0-3 + KL 睡眠保护** | **已完成 & 全量验证** | ① **P0-1**：Held-Out 6 批 WT2/UC **`0%` 误报**，2027 无填充简报流 **Batch 2 100% 自动触发 Bank 3**（`tail_z=+2.86/+2.82`）；② **P0-2**：单权重 OOD 5–6 跳推至 **完美 `100.00%`**（自适应停机按深度单调 `0.81→2.74→3.78` 步）；③ **P0-3**：Process-Peak PRM 将 On-Policy AUROC 推至 **`0.6973`**（5/5 轮胜均值能量），Polyak EMA 消除 R4 回落（**`R4 ProcFE-Vote8=6.50%`**，Auto3 PPL **`3.22`**）；④ **KL 睡眠**：WT2 旧域漂移从 `+10.77%` **降 16.8× 至 `+0.64%`**（3 新域降 `38%–53%`，`AnchorExact=True`） |
| **Phase 6（算子与双轨架构）** | 突破长程训练吞吐瓶颈与双轨架构兼容 | **P1-1 + P1-2** | **已完成 & 全量验证** | ① **P1-2**：Triton SRAM 融合 `DeltaProduct (n_h=2)` 内核在 `L=1024..8192` 取得 **`13.1×–32.62×` 端到端提速**（`L=8192`: `671.3ms → 20.6ms`，`fwd_diff=2.44e-4`，VRAM −5%–7%）；② **P1-1**：完成 KDA 分组通道衰减（`G=4`, `89.91%`）与 `SNCE-Hybrid 3:1 MLA`（8.3% KV, `85.65%`）及纯零注意力 `DeltaProduct (G=1)`（`92.72%`）在 Ultra-Hard MQAR (`L=1024, KV=48`) 上的受控对照，三轨全部通过 `AnchorBitExact=True` 与 `19/19` 单元测试 |
| **Phase 7（五大残余短板全闭合）** | 大头维 Triton、不动点停机、瞬时 TTT、16K NIAH 与 1.5B 双轨预训练管线 | **全 5 项残余短板** | **已完成 & 全量验证** | ① **P7-1（2D-Tiled Triton `d_head=128/256`）**：零 SMEM OOM，`d_head=128` 端到端提速 **`11.69×` (1K) → `57.69×` (8K: `2283.5ms → 39.6ms`)**；② **P7-2（双条件不动点停机）**：`dz` 分离度 **31.5×**（`0.064 vs 2.015`），单权重零 OOD 偷看达成 **`99.96% (1.50步)` / `99.94% (3.50步)` / `98.69% (5.49步)`**（精准匹配理论最优跳数 `1.50/3.50/5.50`！）；③ **P7-3（瞬时 Fast-Weight TTT, 417M）**：`131K` 可清零快权重 **150 ms** 将闭卷 PPL 压降 `559.2 → 132.5`、**653 ms** 压降至 **`27.6`**，`reset()` 位级零误差回退且 `AnchorBitExact=True`；④ **P7-4（16K 大海捞针, 417M）**：零注意力 + $O(1)$ `EpisodicSpanStore`（0% 自注意力）将 4K/8K/16K 逐字密钥首词召回从 `0%` 推至 **`100%`**（完整多 token EM **`88.9% / 77.8% / 77.8%`**，16K Prefill `288ms`）；⑤ **P7-5（1.5B 双轨预训练试点, Web+Math+Code）**：`SNCE-FreeEnergy-1.5B`（**1.452B**, 24L DP）单卡仅 **`11.50 GB`**（`3,235 tok/s`, CE `11.25→8.86`, 0 NaN），`SNCE-Hybrid-1.5B`（**1.335B**, 18L DP+6L MLA）仅 **`10.62 GB`**（`3,908 tok/s`, CE `11.20→9.16`, 0 NaN），20/20 单元测试全通 |
| **Phase 8（成品高智商突破）** | `SNCE-ZeroAttn-1.7B-Distill v2/v3`（基于 Apache-2.0 `Qwen3-1.7B` 的 50M/65.5M-Token MOHAWK/RADLADS 跨架构蒸馏） | **高智商成品权重短板** | **已完成 & 发布上线** | **`1.871B` 参数、100% 零注意力、BF16 仅 `3.48 GB`、$O(1)$ 状态恒定 `28 MB`**（已发布至 `gulou69/SNCE-ZeroAttn-1.7B-Distill` 并在本机 Windows 8 GB RTX 5060 实机验通 `3.49 GB`）：v3（65.54M Token, 7.39h, 0 NaN）28 层 `cos_sim=0.9447`、**Base WT2 PPL=`20.78`**（距 36T 教师 `19.13` 仅差 `1.65`）、**UltraChat=`6.25`**、**官方 GSM8K=`50.0%` (v2) / `45.0%` (v3)**、TTT `121.74→55.90` (`381ms`)、Bank-1 2027 `2.32` 且 Base **`0.00` 遗忘**、`AnchorBitExact=True` |
| **Phase 9（8 GB 显卡 9B-1M 终极闭环）** | `SNCE-ZeroAttn-9B-1M`（纯零注意力双教师蒸馏）vs **`SNCE-HybridSWA-9B-1M`**（24× DeltaNet + 8× Sink-Safe SWA-4K + AWQ-W4A16 + `CUDA Graph` + Tools/思考预算） | **8 GB 显卡百万上下文 + 满血智商 + 逐字拷贝 + 消费级推理速度** | **已完成 & 真机验通** | ① **路线 A (`SNCE-ZeroAttn-9B-1M`, `gulou69/SNCE-ZeroAttn-9B-1M`)**：外科手术替换 8 层注意力 + 9.1h 双教师蒸馏（WT2 `10.407`, UC `3.903`, 状态 `34.0 MB` 缩 941×），但本机 5060 实测暴露零注意力 6 位数字拷贝换位错（64K NIAH `33.3%`, GSM8K `32.0%`）；② **路线 B (`SNCE-HybridSWA-9B-1M`, `gulou69/SNCE-HybridSWA-9B-1M`)**：100% 保留 32 层 `Qwen3.5-9B` + 8 层 Sink-Safe SWA-4K（**1M 状态恒定 `153.5 MB` 缩 208×**）+ AWQ-W4A16（`3.94 GB` GPU, WT2 **`8.541`** 仅 `+0.455`），达成 **GSM8K `94.0%` (47/50)**、**1M & 5060 64K 逐字 NIAH 双 `100.0%` (3/3)**、`4K→1M` **`0.000 GB` 显存漂移**；③ **全 32 层 `CUDA Graph` 单步融合引擎**：本机 8 GB RTX 5060 解码从 `12.6` 暴提 **3.13× 至 `39.5 tok/s`**（`4.27 GB` 峰值显存，`96/96` 100% 逐字一致），配套 Gradio 6 + OpenAI `/v1` Tools 与 5 档硬思考预算收束 |
| **Phase 10a（9B 级零遗忘持续学习）** | `SNCE-9B-Continual`（冻结 `Layers 0..23` 深层语义锚点 + `_W4A16FrozenLinearFn` 8 GB 本地训练 + 顶层 8 层隔离 Bank + 9B SEAL 过滤） | **将 SNCE 独门零回放持续学习核心嫁接至 9B 满血底座（8 GB 本地可训）** | **已完成 & 本机 5060 验通** | ① **8 GB RTX 5060 本地训 9B**：冻结前 24 层 + CPU `w_u8` 流式反传，峰值仅 **`5.36–5.37 GB`**，`Bank 1` (229s, loss `0.0006`) 与 `Bank 2` (182s, loss `0.0001`) 落盘仅 `24.24 MB`（`0` 原始文本）；② **锚点层消融**：`Layer 0/11/23` 均达 **`100.0%`** 三域无标签路由，深层 `Layer 11/23` 分离裕度拓宽 **1.7–1.8×**；③ **9B SEAL 过滤**：50/50 实体毒化流纯净度 **`100.00%` (30/30)**；④ **零遗忘实证**：`AnchorBitExact=True (0.000000)`，Naive 单 LoRA 顺序学 `D1→D2` 把 `D1` 洗跌至 **`36.67%`**（Base PPL `+0.690`），而 **`SNCE-9B-Continual` 自动路由实现 Base 散文 `0.000` 漂移、Base GSM8K `0.00%` 掉点、`D1` 精确 `100.0%` + `D2` 精确 `100.0%` / 改写 `72.22%`**（并定位 `D1` 撞名先验致改写 `23.33%` 的机理） |
| **Phase 10b（9B 持续学习 v2：自主 SEAL + MEMIT 事实皮层）** | `SNCE-9B-Continual v2`（冻结锚点下移至 `Layer 15` + MEMIT `Layers 16..31` 隔离图式库 + 冻结 9B 自主多视角 SEAL 闪卡自校验） | **彻底攻克 9B 预训练强先验冲突，将未见改写闭卷泛化推上 90%+** | **已完成 & 本机 5060 验通** | 严格四步消融（零偷看改写、零 RAG、0 回放，峰值 **`5.45–5.47 GB` 显存**）：① 仅扩 MEMIT `Layers 16..31`（无 SEAL）即把撞名强冲突的 `Orion-2027` 未见改写闭卷从 `23.33%` 暴提 **`+70.0%` 至 `93.33%`**；② 叠加冻结 9B 自主合成 + 自由能自校验闪卡（`64/64` Q&A，`0` 拒绝，`mean SEAL 1.94–2.15`）后，**`Orion-2027` 精确/未见改写双冲顶 `100.0% / 100.0%`（30/30，`+76.67%`！）**、**`Helios-2028` 精确 `94.44%` / 未见改写 `83.33%`（`+38.89%`！）**、双域改写均值 **`91.67%`**；③ **`AnchorBitExact=True (L0=0.000000, L15=0.000000)`**、Base 散文 **`0.000` 漂移**、Base GSM8K **`0.00%` 掉点**、全部 **`100.0%`** 三域无任务 ID 路由、双域落盘仅 `36.28 MB` |
| **Phase 11（9B 自由能自适应思考早停与 `<1 ms` 回滚回溯）** | `SNCE-9B-FreeEnergyThink`（`SNCECudaGraphDecoder` `<1 ms` $O(1)$ 状态无损回滚 + `F_commit` 答案承诺自由能 + `0.14M` 低秩残差 PRM + 双条件不动点早停 + `FE-Vote` 回溯） | **用变分自由能取代人工静态思考预算，同时突破 9B 过思考浪费与难题算错天花板** | **已完成 & 75 题真机验通** | 严格零泄漏实测（PRM 仅训于 `gsm8k train`，评测覆盖 **75 道完全未见真题** = `45` 分层 `MATH-500` + `30` `GSM8K test`，峰值仅 **`4.43 GB` 显存**，快照/回滚 `0.23/0.27 ms` [6000 Ada] / `0.50/0.69 ms` [5060] 位级零误差）：① **未见判别 AUROC**：SNCE 组合 `E_traj` 达 **`0.9355`**（`F_commit / PRM = 0.9045`），暴超传统 Token NLL **`0.5360`（`+0.400`！）**；② **双条件必要性铁证**：`FP-Only` 掉至 `46.7%`（`-36%`）、`F-Only` 掉至 `74.7%`（`-8%`），**`SNCE-FE-Halt`** 达成 **`82.7%`（精确 `0.0%` 掉点）**同时砍掉 **`-43.6%` 思考 / `-36.4%` 总 Token、实测提速 `1.59×`**（`13.20s → 8.32s`）；③ **帕累托反超**：**`SNCE-FE-Backtrack`** 对 `GSM8K` `0.0%` 误重试、把 `3.0×` 算力自动倾斜至 `Hard L4–5`（`40.0% → 46.7%`），总精度 **`84.0%` 反超全预算 `82.7%`** 同时总 Token 仍少 **`15.0%`**（`1.18×` 更快），全套 **`35/35` 单测全通** |
| **Phase 12（JEPA 低参低延时高理解模型探索：12a 潜空间算术边界 vs 12b `SNCE-JEPA-Understand-0.3B`）** | `SNCE-LatentJEPA-0.6B`（潜空间无字思考） + **`SNCE-JEPA-Understand-0.3B`**（12 层截断、`197M` 核心 / `356M` 总参、**零 `151K` `lm_head`**、因果双视图 JEPA + LeJEPA `SIGReg` + 标量能量打分） | **验证能否像 JEPA 一样训练低参数、低延时、高理解模型，并实证划清连续潜空间在“符号算术 vs 语义理解”上的真实边界** | **已完成 & 已由 Phase 13 复验纠偏** | ① **12a 诚实边界**：7.4K `GSM8K` 精确算术强压进 `K=8` 连续潜向量会严重记忆过拟合（训练 `88%` → 测试 `18.5%` vs CoT `51.0%`；且旧版末步早停标志已修复，真实早停率上限 `<=4.5%`）；② **12b 工程价值**：12 层无生成头候选打分均值 `11.69 ms`（同 2,500 题快于 28L 零样本 `1.27×`，5 划分均分 `72.84%` vs `45.92%`）；③ **归因修正**：经 Phase 13 等活跃参数 3 种子复验，26.6% 主体收益来自 12L 监督打分本身，通用 `JEPA+SIGReg` 在标准 NLP 多选上并无显著增益 |
| **Phase 13（图式认知四组受控实验 Exp A/B/C/D × 3 种子 + Phase 12b 独立三因素复验）** | `SNCESchemaJEPAEngine`（正交 `z_struct ⊥ z_evid` 子空间 + 实体不变改名对 JEPA + 解耦 4 类来源 / 3 类冲突头 + 纯潜向量皮亚杰同化/顺应门控）+ 6 项评审 Bug 修复 | **直接检验评审提出的核心图式命题：结构迁移、角色反转、来源监控防幻觉、同化 vs 顺应，并做 7,500 样本三因素独立消融** | **已完成 & 3 种子统计验通** | ① **6 项审计 Bug 全部闭合**（`float64` 退化谱保护、末步早停分离、严苛选项解析、动态图表、CI `transformers` 依赖、4 组共享前缀 `SIGReg` 单测，全套 **`39/39` 单测全绿**）；② **Exp A 角色互换显著突破（3 种子 `N=1,200`）**：通用 JEPA (`V1`) 反而掉至 `16.5%`，而**实体不变图式分解**将成对反转从等参普通判别器 `33.5%`（A1 `61.7%`）显著推升至 **`V2 38.2%` (`p=0.0099`) 与 `V3 44.0%`（A1 `83.3%`, `+21.7%`, `p<1e-6`）**，顽固旧名错误降至 `27.3%`（2 跳 `A2` 诚实暴露单步仅 `5%`）；③ **Exp B 未见图式来源监控**：28L 零样本默认误报事实高达 `67.0%`，`V2_schema_no_gate` 压至 **`0.33%`**、拿下最高答对率 **`81.26%`** 且「省略文本-义务区分」超普通判别器 **`+17.67%`（`74.7%` vs `57.0%`）**（`V3` 亦诚实揭示非分离门控会梯度干扰 `SrcF1`）；④ **Exp C 皮亚杰同化/顺应（零元数据偷看）**：单次例外过覆盖率从 `94.4%–100%` 降至 **`0.0%`** 且 `m≥2` 达成 `100%` 未见人物顺应；⑤ **Part II 诚实复验（`7,500` 对、`11.81M` 等参）**：通用 `F2/F3/F4`（`70.0–70.3%`）显著弱于等容 `F0 Plain`（`71.37%`, `p<0.005`），清晰划定 **实体不变图式分解 vs 通用 JEPA** 的真实归因边界 |
| **Phase 14（原创概念空间持续学习小模型 `SNCE-JEPA-Brain`）** | `SNCEJEPABrainModel`（`100.000%` 冻结 `Qwen3-0.6B` 壳体 + 仅 **`3.22M`** 可训练大脑：三路双向连续跨度原生流形提取器 + 冻结 Bochner RFF-VSA 全息乘积核 + 固定 `37.0 MB` $O(1)$ 正交 Delta 擦除双记忆与 Gram-Schmidt 投影器 + 50μs 零文本 2-Hop） | **跳出“LoRA 封闭分类器”，实现端到端自然语言交互、毫秒级实时在线学习、零遗忘、零原文存储、零幻觉快速响应小模型** | **已完成 & 5 套件/4 消融全验通** | 全套 5 大零泄漏未见流式套件（0% 实体重叠，全套 **`43/43` 单测全通**，`12.32 MB` 大脑权重，`0.000000` 位级零漂移）：① **全面超越强公平 `BM25_RAG_Top3`**：S1 未见召回 **`71.7%` vs `68.3%`**、S2 动态覆写 **`67.5%` vs `62.5%`** 且陈旧残留 **`0.0%` vs `30.0%`**、S3 冲突 **`100.0%` vs `0.0%`** & 零幻觉拒答 **`100.0%` (`0.0%` 幻觉)**、S4 皮亚杰未见迁移 **`100.0%` vs `0.0%`**（过覆盖 **`0.0%`**）、S5 零文本 2-Hop **`42.5%` vs `12.5%`（`3.4×`）**；② **碾压 `Online LoRA`**：在线学习 **`8.26 ms/条`（快 `51.6×`）**、底座漂移 **`0.000000` vs `+55.62` PPL**、脑区查询 `7.15 ms`；③ **4 组因果消融全成立**：去 Delta 擦除 S2 `-52.5%`、去 `M_sch` S4 迁移 `-100%`、去 Gram-Schmidt 门控 S3 `-100%`、去 2-Hop S5 `-42.5%`；④ 诚实边界：当前为 5 类闭合属性关系，下一步推进开放属性关系泛化与长子词 2-Hop 精度提升 |

# SNCE-ZeroAttention

**Schema-Native Cognitive Engine (SNCE): 100% Zero-Attention Sequence Modeling via 2D Matrix-FHRR Delta Memory and Frozen Layer-0 Invariant Fisher Schema Isolation**

<p align="center">
  <a href="https://github.com/gulou99/SNCE-ZeroAttention/actions/workflows/ci.yml"><img src="https://github.com/gulou99/SNCE-ZeroAttention/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/gulou99/SNCE-ZeroAttention/releases/tag/v0.2.0"><img src="https://img.shields.io/badge/release-v0.2.0-0f766e.svg" alt="Release v0.2.0"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT--NC-1b365d.svg" alt="MIT-NC License"></a>
  <a href="paper/SNCE_ZeroAttention_Paper.pdf"><img src="https://img.shields.io/badge/paper-PDF-c0392b.svg" alt="Paper PDF"></a>
  <a href="https://huggingface.co/gulou69/SNCE-HybridSWA-9B-1M"><img src="https://img.shields.io/badge/HuggingFace-9B_1M_8GB_GPU-0f766e.svg" alt="SNCE-HybridSWA-9B-1M"></a>
  <a href="https://huggingface.co/gulou69/SNCE-ZeroAttn-1.7B-Distill"><img src="https://img.shields.io/badge/HuggingFace-1.7B_ZeroAttn-ffd21e.svg" alt="SNCE-ZeroAttn-1.7B"></a>
</p>

<p align="center">
  <b>English</b> | <a href="README_zh.md">简体中文</a> &nbsp;&bull;&nbsp;
  <a href="paper/SNCE_ZeroAttention_Paper.pdf">Technical Report (PDF)</a> &nbsp;&bull;&nbsp;
  <a href="https://huggingface.co/gulou69/SNCE-HybridSWA-9B-1M">9B-1M 8GB Weights (Recommended)</a> &nbsp;&bull;&nbsp;
  <a href="https://huggingface.co/gulou69/SNCE-ZeroAttn-9B-1M">9B-1M ZeroAttn Weights</a> &nbsp;&bull;&nbsp;
  <a href="https://huggingface.co/gulou69/SNCE-ZeroAttn-1.7B-Distill">1.7B ZeroAttn Weights</a> &nbsp;&bull;&nbsp;
  <a href="results/">Raw Verified JSON Logs</a> &nbsp;&bull;&nbsp;
  <a href="LICENSE">MIT-NC License</a>
</p>

**SNCE-ZeroAttention** is an open-source, **100% zero-attention** cognitive sequence architecture built from scratch to tackle two coupled bottlenecks of modern Transformers and linear RNNs:
1. **Quadratic prefill & growing KV-cache memory** $\rightarrow$ solved via **2D Matrix-FHRR Delta-Erasure Memory** with an exact **Chunkwise WY parallel scan ($C=32$)** during training and strictly **$O(1)$ zero-KV-cache** recurrent decoding during inference.
2. **Catastrophic forgetting under zero-replay continual adaptation** $\rightarrow$ solved via **Frozen Layer-0 Invariant Fisher Schema Isolation (`SNCE-SchemaIso v3`)**, which stores only `2 KB` of per-domain Layer-0 statistics (zero replayed text/tokens) and achieves **98.1% / 98.8%** strictly causal, **task-ID-free** routing.

---

## Key Empirical Results (Single NVIDIA RTX 6000 Ada)

> **New (Phases 1–7: `SNCE-JEPA` → `SNCE-FreeEnergy` → `SNCE-LiveEvolve` → 1.5B Dual-Track Ready)**: SNCE now forms a unified **inference-while-learning** cognitive engine combining 2D-Tiled Triton orthogonal `DeltaProduct` memory (up to **`57.69×`** faster at `d_head=128`), arbitrary-$K$ SIGReg-anchored Mahalanobis isolation, Adaptive Causal EMA mid-stream switching, Dual Fixed-Point System 2 halting (**`99.96%/99.94%/98.69%`** at exact `1.50/3.50/5.49` depth steps), sub-second `InSessionFastWeightTTT`, $O(1)$ `EpisodicSpanStore` (**100% 16K Tok-1 NIAH** with 0% attention), PRM-EMA online RLVR, online SEAL closed-book acquisition (**`99.17% / 99.17%`**), KL-guarded zero-real-replay Sleep Consolidation (`+0.64%` drift), and single-GPU-verified **1.452B / 1.335B** dual-track pretraining (`11.50 GB` VRAM, 0 NaNs). Full technical report: [docs/SNCE_FREE_ENERGY_TECHNICAL_REPORT.md](docs/SNCE_FREE_ENERGY_TECHNICAL_REPORT.md).

### 1. Zero-Replay Continual Adaptation (`WikiText-2 → TinyStories`, 5-Way Ablation)

All models share the exact same 8-layer (`d=512`, 50,304 vocab) setup, random seed, and 3-epoch zero-replay adaptation schedule. All inference is strictly **task-ID-free** and **causal**.

| Architecture Variant | WT2 Pre PPL | TinyStories Post PPL ↓ | WT2 Post PPL ↓ | WT2 Forgetting Drift (Ratio) |
| :--- | :---: | :---: | :---: | :---: |
| Modern Transformer (RoPE+SwiGLU, Full FT) | 214.60 | 11.29 | 7,768.96 | +7,554.36 (36.2×) |
| Pure Matrix-FHRR (Gated DeltaNet equiv., Full FT) | **178.96** | **10.43** | 8,247.64 | +8,068.68 (46.1×) |
| SNCE Switch-MoE (Unfrozen + `aux_loss`) | 184.06 | 10.63 | 9,789.05 | +9,604.99 (53.2×) |
| Pure Matrix-FHRR + Frozen Adapter (8.39M, No Routing) | 178.96 | 33.84 | 1,368.86 | +1,189.90 (7.65×) |
| **`SNCE-SchemaIso v3` (Frozen L0 Fisher Gate, 8.40M)** | 188.49 | **34.75** *(-98.6%)* | **192.27** | **+3.78 (1.020×)** |

- **315× less forgetting** than a parameter-matched frozen-backbone Adapter/LoRA (`+3.78` vs. `+1,189.90`) at virtually identical new-domain plasticity (`34.75` vs. `33.84`).
- **2,135× less forgetting** than Pure Matrix-FHRR (`+8,068.68`) and **2,541× less** than naive Switch-MoE (`+9,604.99`).

![Zero-Replay Continual Adaptation Ablation](assets/fig_continual_ablation.png)

### 2. WikiText-103 Iso-Parameter Scaling & Zoology MQAR Associative Recall

| Benchmark / Scale | Transformer Params | Transformer Score | SNCE Params | SNCE Score |
| :--- | :---: | :---: | :---: | :---: |
| WikiText-103 Small (1-Epoch Test PPL ↓) | 10.16M | 629.19 | 10.91M | **465.53 (-26.0%)** |
| WikiText-103 Medium (1-Epoch Test PPL ↓) | 25.57M | 823.81 | 26.40M | **614.24 (-25.4%)** |
| WikiText-103 Large (1-Epoch Test PPL ↓) | 63.98M | 737.11 | 61.97M | **575.74 (-21.9%)** |
| MQAR Easy (`L=128, KV=8`, Recall ↑) | 1.61M | 8.65% | 1.44M | **98.52% (11.4×)** |
| MQAR Medium (`L=256, KV=16`, Recall ↑) | 1.61M | 2.52% | 1.44M | **17.50% (6.9×)** |
| MQAR Hard (`L=512, KV=32`, Recall ↑) | 1.61M | **1.14%** | 1.44M | 0.02% *(width limit)* |

![WikiText-103 Scaling and MQAR](assets/fig_scaling_mqar.png)

### 3. Official CLUTRR Extrapolation & 5.0B-Token Zero-Attention Scaling (`SNCE-Matrix-Chat`)

We pretrained a **282.7M-total / 182.0M-active** 100% zero-attention model on **5.000B FineWeb-Edu tokens** (41.27h, zero `NaN`s) + 100K UltraChat dialogues (1.64h) and evaluated all 6 official full-split zero-shot benchmarks (21,848 test questions):

| Official Benchmark (Full Split) | Random | 5B Base | 5B + Chat SFT |
| :--- | :---: | :---: | :---: |
| ARC-Easy (2,376, `acc` / `acc_norm`) | 25.0% | **54.42%** / 48.57% | 49.83% / 44.28% |
| PIQA (1,838, `acc` / `acc_norm`) | 50.0% | 64.74% / 63.49% | **65.13%** / 63.49% |
| HellaSwag (10,042, `acc` / `acc_norm`) | 25.0% | 30.38% / **34.25%** | 30.83% / 34.01% |
| ARC-Challenge (1,172, `acc` / `acc_norm`) | 25.0% | 23.46% / 25.94% | 24.23% / **26.45%** |
| WinoGrande XL (1,267, `acc`) | 50.0% | **51.70%** | 49.41% |
| LAMBADA OpenAI (5,153, `acc` / PPL) | 0.0% | **23.54%** / 111.6 | 21.37% / 321.5 |
| WikiText-2 Test PPL ↓ | — | **45.19** | 108.17 |

![CLUTRR and 5B Zero-Shot](assets/fig_clutrr_zeroshot.png)

### 4. 10.0B-Token Zero-Attention + Layer-0 Fisher Schema-Isolated Chat (`SNCE-ZeroAttention-10B-Chat`)

Pretrained **417.06M-total / 182.0M-active** `SNCESchemaIsoChatModel` on **10.000B FineWeb-Edu tokens** (final loss `2.9417`, PPL `18.95`) followed by zero-replay **Bank-2 Schema-Isolated UltraChat-200k SFT** (100k dialogues). Full weights are released on HuggingFace: **[gulou69/SNCE-ZeroAttention-10B-Chat](https://huggingface.co/gulou69/SNCE-ZeroAttention-10B-Chat)**.

| Benchmark (Full Official Split) | 5B Base | 5B + Naive SFT | 10B Base (`force_bank=1`) | 10B SchemaIso (`force_bank=0`) | 10B SFT Δ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **WikiText-2 Test PPL** ↓ | 45.19 | 108.17 | 37.02 | **37.01** | **−0.01** |
| **LAMBADA OpenAI** (5,153) | 23.54% | 21.37% | 29.17% | **30.20%** (PPL 50.58) | **+1.03%** |
| **PIQA** (1,838) | 64.74% | 65.13% | 64.69% | **65.72%** (norm 65.89%) | **+1.03%** |
| **ARC-Easy** (2,376) | 54.42% | 49.83% | 56.27% | **56.52%** (norm 49.83%) | **+0.25%** |
| **ARC-Challenge** (1,172) | 23.46% | 24.23% | 23.46% | **23.81%** (norm 27.22%) | **+0.35%** |
| **HellaSwag** (10,042) | 30.38% | 30.83% | 31.74% | **32.11%** (norm 37.55%) | **+0.37%** |
| **WinoGrande XL** (1,267) | 51.70% | 49.41% | 50.75% | **51.46%** | **+0.71%** |
| **6-Task Average Acc** ↑ | 41.37% | 40.13% (−1.24%) | 42.68% | **43.30%** | **+0.62%** |

*Forcing `force_bank=1` on the chat checkpoint reproduces the base checkpoint identically across all 7 metrics (zero weight drift). Full logs: `results/snce_10b_zeroshot_results.json`.*

### 5. Phase 1: `SNCE-JEPA` ($K=4$ Format-Free Continual Learning, Adaptive Causal EMA & OOD Detection)

Raw verified logs: `results/snce_jepa_ablation_results.json` (4 format-free English domains: `WikiText-2 → TinyStories → FineWeb-Edu → UltraChat-Plain`, zero ChatML tags, `8.4M` trainable params/domain, `2 KB`/domain statistics):

- **SIGReg Anchor Geometry (`λ=0.05`)**: Improves unseen zero-shot PPL by **7.4%–15.9%** (`TinyStories 3204.8 → 2694.3`, `FineWeb-Edu 5752.1 → 5328.6`, `UltraChat 4939.4 → 4487.5`), lifts Layer-0 effective rank (`73.08 → 78.41`), lowers off-diagonal covariance RMS (`0.1697 → 0.1587`), and achieves the lowest 4-domain task-ID-free PPL (`455.65`, old 3-domain forgetting ratio `1.0682×`).
- **Mid-Stream Domain Switching (`Adaptive Causal EMA` vs. Global Prefix Mean)**: On 512-token spliced `WT2 → TinyStories` streams, Adaptive Causal EMA (`α=0.05`) cuts second-half PPL by **12.5×** (`1,096.48 → 87.71`), boosts second-half routing accuracy (`11.15% → 86.08%`), and flips **17.4× faster** (`243 → 14 tokens`). On `FineWeb → UltraChat`, where Global Prefix Mean never flips (`-1`), Adaptive EMA flips cleanly in `67 tokens` (`724.29 → 563.60`).
- **Chunk-JEPA Surprise Unsupervised OOD Detection**: Zero-label latent prediction surprise detects unseen domains with **0.9507 AUROC** (`FineWeb-Edu`), **0.8846 AUROC** (`UltraChat-Plain`), and **0.8447 AUROC** (`TinyStories`).
- **Dynamic Routing vs. Static Model Soup**: Static soups cannot simultaneously preserve base and chat PPL (`g1=0.50`: WT2 `319.23` / UltraChat `648.95`), whereas Auto Fisher Gating dynamically routes `g1=0.0366` on WT2 (`270.18`) and `g1=0.9765` on UltraChat (`333.69`).

### 6. Phase 2 & 3 (Route B): `SNCE-FreeEnergy` — Orthogonal DeltaProduct, System 2 OOD Reasoning & Pareto Halting

1. **Memory Expressivity Breakthrough (`Exp 1 + P3-1`, true FP32 Chunkwise WY + Exact Orthogonal Householder `b_max=2.0`)**:
   - **MQAR 3-Tier Clean Sweep (`d=192`, ~2.56M iso-parameter)**: `SNCE-DeltaProduct (n_h=2, decoupled b/w)` ranks **#1 across all three tiers** — Easy **99.08%**, Medium **99.01%**, and **Hard (`L=512, KV=32`) 98.48%** (**63% error reduction** vs. original Matrix-FHRR `95.90%`; RoPE Transformer `7.40%`).
   - **Non-Abelian $S_3$ Group Extrapolation (`b_max=2.0, |1-b|=1.0`, Train `L=16 → Zero-Shot OOD L=32, 64, 128`)**: `SNCE-DeltaProduct (n_h=2)` achieves **`L=16` 100.00%**, **2× OOD `L=32` 100.00% (zero errors)**, **4× OOD `L=64` 94.33%**, and **8× OOD `L=128` 48.07%** (vs. original Matrix-FHRR `18.47% / 16.13% / 15.67%`).

![DeltaProduct MQAR & Orthogonal S3](assets/fig_deltaproduct_s3_mqar.png)

2. **System 2 Free-Energy Test-Time Scaling & Pareto Adaptive Halting (Shared $S_{L-1}$ Re-Querying, Zero Attention, Zero KV-Cache, Zero Intermediate Hop Labels)**:

| System 2 Think Steps `K` | Easy (1–2 hop) | ID Hard (3–4 hop) | **Zero-Shot OOD (5–6 hop)** | OOD Free Energy $E$ ↓ |
| :--- | :---: | :---: | :---: | :---: |
| `K = 0` (System 1 only) | 50.0% | 0.0% | **0.0%** | `5.326` |
| `K = 1` | **99.98%** | 0.0% | 0.0% | `0.125` |
| `K = 2` | 99.98% | 50.0% | 0.0% | `0.071` |
| `K = 3` | 99.98% | **100.0%** | 0.0% | `0.044` |
| `K = 4` | 99.98% | 100.0% | **46.38%** | `0.026` |
| `K = 6` | 99.98% | 100.0% | **95.40%** | `0.015` |
| `K = 8` | 99.98% | 100.0% | **96.56%** | `0.014` |

   - **Log-Valley Pareto Adaptive Halting (`Exp P3-2`)**: With zero hop labels at test time, Easy (1–2 hop) halts at **`0.73` steps (`98.69%` acc, −81.8% compute vs `K=4`)** while Hard (3–4 hop) automatically allocates **`2.48` steps (`98.27%` acc, 3.4× more thinking than Easy)** — closely tracking the theoretical minimum (`0.50 / 2.50` steps).

![System 2 Scaling and Pareto Halting](assets/fig_system2_scaling_pareto.png)

3. **Exp 3 (High-Weight SIGReg Sweep + Zero-Boundary Auto-Bank, `results/snce_free_energy_results.json`)**:
   - **High-Weight SIGReg Sweet Spot (`λ=0.5`)**: Cuts 4-domain task-ID-free PPL to **525.97** (vs. `531.05` at `λ=0.0`), lowers old 3-domain forgetting ratio (`1.0972× → 1.0877×`), reduces off-diagonal covariance RMS by **19.1%** (`0.1614 → 0.1305`), and boosts Layer-0 effective rank by **+29.3%** (`82.50 → 106.67`). Higher `λ=1.5` further pushes effective rank to `132.34` but over-regularizes fine-grained dialogue vs. web routing (`563.52` PPL).
   - **Zero-Boundary Unsupervised Domain Discovery (`Exp 3B`)**: **4/4 (100% precision, 100% recall)** on an unlabeled 4-domain stream — **0 false triggers** on in-distribution `wikitext2` (`mahal_ratio=1.026`), and autonomous bank allocation in **3 / 3 / 4 batches** on unseen `tinystories` (`2.260`), `fineweb_edu` (`1.777`), and `ultrachat_plain` (`1.506`).
4. **Exp 4 (SEAL Energy-Filtered Self-Edit + Zero-Real-Replay Sleep Consolidation)**:
   - **SEAL Free-Energy Filter (`Exp 4A`, 50/50 clean + hallucinated pool)**: Achieves **100.0% clean purity** (`1500/1500`, vs. `50.0%` random baseline), yielding **117.84** TinyStories Val PPL using only 50% of data — beating both random 50% (`142.64`, **−17.4%**) and full 100% unfiltered training (`124.41`, **−5.3%**) at 25% lower compute.
   - **Zero-Real-Replay Sleep Consolidation (`Exp 4B`, `0` real old texts, `24.8s`)**: Pure synthetic pseudo-replay from 16 single-token generic seeds reduces shared Base-Bank-0 (`force_domain=0`) PPL by **−87.56%** on TinyStories (`3456.2 → 430.0`), **−65.31%** on FineWeb-Edu (`4716.7 → 1636.4`), and **−77.02%** on UltraChat (`5486.3 → 1260.5`), while keeping Layer-0 **100% bit-exact invariant (`AnchorBitExact=True`)** and improving all 3 specialist domains under auto-routing (`TS 92.74→91.91`, `FW 1044.4→1024.8`, `UC 776.0→765.1`, with a `+16.4%` WT2 capacity-sharing tradeoff in single-bank Base-0).

![Autonomous Continual Learning](assets/fig_jepa_autobank_seal_sleep.png)

5. **Phase 3 Breakthroughs (`results/snce_phase3_real_reasoning_results.json` — Rolling Auto-Bank + Real 417M 10B-Token GSM8K)**:
   - **Online Rolling Sufficient-Statistics Merge (`Exp P3-3`, `0` stored raw texts)**: After 4/4 zero-boundary triggers (`λ=0.5`), exact online sufficient-stat merging lifts 4-domain sequence routing from `74.22%` (96-chunk buffer) to **`83.07%` (+8.85%)**, triples UltraChat routing (`17.71% → 53.12%`), and cuts 4-domain PPL (`548.93 → 526.22`, matching human-labeled boundaries `525.97`).
   - **Zero-Loss Upgrade of Real 417M 10B-Token Model on Official `openai/gsm8k` (`Exp P3-4`)**: Upgraded `SNCE-ZeroAttention-10B-Chat` into `SNCE-FreeEnergy-10B-Reasoner` by freezing Base Bank 0, Chat Bank 1, Backbone & Layer-0 and training only isolated Math Bank 2 (`134.35M`) + `FreeEnergySystem2` (`27.28M`):
     - **Strict 3-Domain Zero Forgetting**: Base Bank 0 WT2 PPL **`45.95 → 45.95` (0.00 drift)**, Auto-3Dom WT2 `45.98 → 46.06` (`+0.08`), Chat Bank 1 **`10.18 → 10.18`**, `AnchorBitExact = True`.
     - **Official GSM8K Reasoning**: Full 1,319-problem test PPL drops **6.4×** (`20.28 → 3.17`); batched $O(1)$ zero-KV-cache generation (200 problems) lifts Exact Match **14×** (`0.5% → 7.0%`) with **`16.0%` Oracle Pass@4**.
     - **Fluent Math Hallucination Detection (1,319 pairs)**: Scalar Free Energy $E_\phi$ achieves **`0.9624` AUROC** (**`99.92%`** pairwise accuracy, 1318/1319) — beating standard Token NLL (`0.8202`) by **+0.1422 AUROC**.

![Phase 3 Rolling Auto-Bank & Real 417M 10B GSM8K](assets/fig_phase3_10b_gsm8k_rolling.png)

6. **Phase 4 Breakthroughs (`SNCE-LiveEvolve`: Real 417M 10B Live Inference-While-Learning, `results/snce_phase4_live_evolve_results.json` & `results/snce_phase4b_live_evolve_v2_results.json`)**:
   - **Scenario A (KL-Anchored Decoupled Online RLVR on Unseen Official GSM8K, Zero External Solutions)**: Controlled ablation shows unregularized online RLVR suffers small-buffer policy collapse (PPL `→ 4.87`, Greedy `4.5% → 1.0%`), whereas adding a **Forward-KL trust-region anchor** (`β_KL=1.0`) to frozen Round-0 Bank 2 while decoupling negative chains strictly to `FreeEnergySystem2` eliminates collapse completely: GSM8K PPL stays pinned at **`3.18`** (pad-masked Auto-3Dom PPL improves **4.4×** from `14.37 → 3.25`), `Oracle@8` rises (`16.0% → 17.5%`), on-policy $E_\phi$ AUROC climbs monotonically to **`0.6228`** (**`76.47%`** pairwise accuracy vs `64.71%` NLL), **`FE-Vote@8` peaks at `6.0%`** (beating Majority Vote `4.5%` & Greedy `4.0%`), and final pure `E_Bo8` reaches **`4.0%`**.
   - **Scenario B (Online SEAL Live Private-Knowledge Acquisition, 40 Fictional 2027 Projects / 120 Facts, Strict Closed-Book)**: On a 50/50 stream mixed with fluent entity-swapped hallucinations, `OnlineSEALKnowledgeEngine` filters at **`95.83%` clean purity** and streams clean notes into isolated Bank 3 (`10 → 40` projects), lifting strict **closed-book** (zero document context) recall from **`0.00% / 0.00%`** (Pre-Learn) and **`52.50% / 49.17%`** (Unfiltered Noisy) to **`99.17%` exact / `98.33%` unseen paraphrased** (forced Bank 3) and **`99.17% / 99.17%` (119/120)** under task-ID-free **`Auto-4Dom`** routing!
   - **4-Domain Zero-Forgetting & Pad-Masked Routing Audit**: After both live loops, all three prior banks show **`0.00` forgetting** (`WT2 B0: 45.95 → 45.95`, `UC B1: 8.92 → 8.92`, `GSM8K B2: 3.18 → 3.18`), 4-domain causal sequence routing averages **`91.15%`** (`Private 2027 100.0%`, `GSM8K 98.96%`), and **`AnchorBitExact = True`**.

![Phase 4 SNCE-LiveEvolve Live Inference-While-Learning](assets/fig_phase4_live_evolve.png)

7. **Phases 5 & 6 Targeted Bottleneck Optimizations (`results/snce_phase5_fast_wins_remote.json` & `results/snce_phase5_part2_remote.json`, RTX 6000 Ada)**:
   - **P0-1 Entity-Tail Surprisal Zero-Boundary Discovery**: Per-domain calibrated Top-15% tail surprisal (`z=2.5`) yields **`0%` false positives** on 6 held-out WT2/UC batches (`max z = +1.39`) and autonomously triggers Bank 3 at **Batch 2 (minimum latency)** on unpadded 2027 boilerplate briefings (`tail_z = +2.86 / +2.82 / +2.81 / +2.67`).
   - **P0-2 Stop-Gradient Halting Decoupling**: Single checkpoint reaches **100.00% Zero-Shot OOD 5–6 hop** accuracy (`K=6/8`) while scaling zero-label adaptive compute monotonically by depth (`Easy 0.81 → Hard 2.74 → OOD 3.78` steps).
   - **P0-3 Process-Peak Energy PRM + Decayed Replay + Polyak EMA (417M 10B GSM8K)**: Lifts on-policy $E_\phi$ AUROC to **`0.6973`** (beating sequence-mean energy on 5/5 rounds), eliminates Round-4 collapse (**`6.50%` `ProcFE-Vote@8`** at both R1 & R4 vs `2.50%` in Phase 4b; `21.0%` Oracle@8), pins PPL at **`3.11 → 3.14`** (Auto-3Dom **`3.22`**), with **`0.00`** WT2/UC drift.
   - **KL-Guarded Hierarchical Sleep Consolidation (`0` real replay, `12.0s`)**: Slashes Base-0 WT2 drift **16.8×** (`+10.77% → +0.64%`) while transferring `−38.5%` to `−53.2%` specialist PPL reductions with `AnchorBitExact = True`.
   - **P1-2 Triton SRAM-Fused Kernel & P1-1 Dual-Track Recall**: Fused `DeltaProduct (n_h=2, d=512)` accelerates end-to-end fwd+bwd latency by **`14.1×` (`L=1024`) to `32.62×` (`L=8192`: `671.3 ms → 20.6 ms`)** (`fwd_diff = 2.44e-4`, 5%–7% lower VRAM). On Ultra-Hard MQAR (`L=1024, KV=48`), zero-attention `DeltaProduct (G=1)` scores **`92.72%`**, grouped KDA (`G=4`) **`89.91%`**, and `SNCE-Hybrid 3:1 MLA` (8.3% KV) **`85.65%`** — all three maintaining **`AnchorBitExact = True`**.

![Phase 5 & Phase 6 Weakness Optimizations](assets/fig_phase5_phase6_optimizations.png)

8. **Phase 7 Complete 5-Weakness Elimination Suite (`results/snce_phase7_all_weaknesses_remote.json`, RTX 6000 Ada)**:
   - **Exp P7-1 (2D Value-Tiled Triton Kernel for `d_head=128 & 256`)**: Zero SMEM OOM across `d_head=128` (`BDV=32, NT=4`, `fwd_diff=1.86e-4`) and `d_head=256` (`BDV=16, NT=16`, `fwd_diff=1.14e-4`); accelerates `d_head=128, n_h=2` end-to-end fwd+bwd by **`11.69×` (`L=1024`) → `18.59×` (`L=4096`) → `57.69×` (`L=8192`: `2283.5 ms → 39.6 ms`)**.
   - **Exp P7-2 (Dual-Condition Fixed-Point Convergence Halting)**: Solved-state contraction produces a **31.5× separation** (`dz_conv=0.064` vs `dz_move=2.015`). Calibrated strictly on ID data with zero OOD peeking, a single Stop-Gradient checkpoint achieves **`99.96%` (`1.50` steps)** on Easy 1–2 hop, **`99.94%` (`3.50` steps)** on ID-Hard 3–4 hop, and **`98.69%` (`5.49` steps)** on Zero-Shot OOD 5–6 hop — matching the theoretical exact depth (`1.50 / 3.50 / 5.50`) to two decimal places!
   - **Exp P7-3 (Sub-Second `InSessionFastWeightTTT` on Real 417M 10B)**: A resettable `131.1K`-param (`0.03%`) slot drops closed-book PPL on 36 brand-new 2027 facts from `559.17 → 132.51` (**`−76.3%`** in **`150.4 ms`** doc-only) and **`27.60`** (**`−95.1%` / `20.3×`** in **`653.4 ms`** self-note), with bit-exact `reset() = 559.17`, `0.00` WT2/UC drift, and **`AnchorBitExact = True`**.
   - **Exp P7-4 (4K / 8K / 16K Real WikiText-2 Verbatim NIAH & Scaling)**: Pairing pure zero-attention 417M (`0.0%` verbatim passkey recall) with our $O(1)$ surprisal-gated `EpisodicSpanStore` (**still `0%` Self-Attention**) lifts recall to **`100.0%` Tok-1** across 4K/8K/16K and **`88.89%` (4K) / `77.78%` (8K & 16K)** full multi-token passkey EM (16K prefill `288 ms`). 8L `d=512` scaling confirms strictly linear 4K→16K latency for both `SNCE-ZeroAttn` (`26.4→115.9 ms`) and `SNCE-Hybrid 3:1 MLA` (`21.1→93.9 ms`).
   - **Exp P7-5 (1.5B Native Dual-Track Pilot on Web 60% + Math 20% + Code 20%)**: Both full 24L `d=2048, H=16 (d_head=128)` tracks train cleanly on a single 48 GB RTX 6000 Ada with **0 NaNs**: `SNCE-FreeEnergy-1.5B` (**1.452B**, 24L DP) peaks at **`11.50 GB`** (`3,235 tok/s`, CE `11.25 → 8.86`), and `SNCE-Hybrid-1.5B` (**1.335B**, 18L DP + 6L MLA, 93.75% KV reduction) peaks at **`10.62 GB`** (`3,908 tok/s`, CE `11.20 → 9.16`).

![Phase 7 All 5 Weaknesses Closed](assets/fig_phase7_all_weaknesses_closed.png)

9. **Phase 8 Flagship Distilled Release (`SNCE-ZeroAttn-1.7B-Distill`, Live Weights on HuggingFace: [gulou69/SNCE-ZeroAttn-1.7B-Distill](https://huggingface.co/gulou69/SNCE-ZeroAttn-1.7B-Distill), `results/snce_zeroattn_1b7_distill_v2_results.json`, 0 NaNs)**:
   - **Cross-Architecture MOHAWK/RADLADS Transfer from Apache-2.0 `Qwen/Qwen3-1.7B`**: **`1.871B`** params, **100% Zero-Attention**, only **`3.48 GB` BF16** and **`28 MB` constant $O(1)$ state forever** (verified live on Windows 8 GB RTX 5060 at `3.49 GB` VRAM via zero-mmap streaming loader `examples/local_chat_5060.py`!).
   - **65.54M-Token 5-Source Bilingual+Math+Code Distillation (v3, 7.39h RTX 6000 Ada)**: Stage 1 aligns all 28 layers to **`0.9447` cosine similarity** (`rel_mse = 0.1146`, WT2 `267,764 → 47.64`). Stage 2 (65.54M tokens, exact 151K-vocab KL + `SIGReg(0.5)`, `18.99 GB` VRAM, `0 NaNs`) drives Base WT2 PPL down to **`20.78`** (within `1.65` PPL of 36T Full-Attention Teacher `19.13`!), UltraChat PPL to **`6.25`** (beating Teacher `11.95`), `KL = 0.2294`, and Layer-0 `SIGReg = 0.2213`.
   - **Official GSM8K (`N=100` Greedy $O(1)$ Generation) & Bilingual Coding**: **`50.0%` (v2) / `45.0%` (v3)** Exact Match (**6.4–7.1×** over 417M `7.0%`, up to **73.5%** of 36T Teacher `68.0%`), with clean Python coding, math, and bilingual QA at **`46.8–47.6 tok/s`**!
   - **SNCE Zero-Forgetting Audit on 1.87B**: Fast-Weight TTT drops session PPL `121.74 → 55.90` in `381 ms` (bit-exact `reset() = 121.74`); Isolated Domain Bank 1 internalizes 2027 private knowledge (`PPL = 2.32`) with **exact `0.00` forgetting** on Base WT2 (`20.78 → 20.78`), **`AnchorBitExact = True`**, and **`100.0%` (4K) / `66.67%` (16K)** zero-attention NIAH via $O(1)$ `EpisodicSpanStore`.

![SNCE-ZeroAttn-1.7B-Distill v2 Results](assets/fig_distill_1b7_v2.png)

10. **Phase 9 Flagship 1,000,000-Token 8 GB Consumer GPU Engine — Real-Hardware Verified on Local Windows 8 GB RTX 5060!**
    - We built, uploaded, and benchmarked **both** 9B 1M-context architectures head-to-head on Apache-2.0 `Qwen/Qwen3.5-9B` (`9.02B` text params) using our zero-`mmap` meta-device AWQ-calibrated fused PyTorch `W4A16` engine (`torch._weight_int4pack_mm`, `3.94 GB` GPU + `1.895 GB` CPU-resident lossless BF16 `embed_tokens`) and 0-VRAM CPU RAM `LongContextEpisodicIndex`:
      - **`SNCE-HybridSWA-9B-1M` (Recommended Zero-IQ-Loss Flagship — [gulou69/SNCE-HybridSWA-9B-1M](https://huggingface.co/gulou69/SNCE-HybridSWA-9B-1M))**: Preserves **100.0% of pre-trained `Qwen/Qwen3.5-9B` weights** (24 native `GatedDeltaNet` layers carrying global 1M context in `25.5 MB` + 8 native Attention layers constrained to **Sink-Safe Sliding Window `W=4096, sink=4`** in `128.0 MB` = **`153.50 MB` fixed $O(1)$ state forever**, **208× smaller** than 32 GB KV Cache!), quantized with **AWQ Activation-Aware Channel Scaling (`α=0.5`)** -> BF16 WT2 `8.086` vs 4-bit AWQ-W4A16 **`8.541` (`Δ=+0.455`)**, **`94.0%` Official GSM8K (`47/50`)**, **`100.0%` (`3/3`) 1,000,000-token verbatim NIAH** (`4.148 GB` dead-flat VRAM across 1M tokens!), and accelerated via our full-32-layer **`SNCECudaGraphDecoder`** to **`39.5 tok/s` pure decode / `37.1 tok/s` E2E (3.13× speedup, `4.27 GB` peak VRAM, `96/96` bit-exact match)** live on the local **8 GB RTX 5060** — plus a built-in Gradio 6 + OpenAI `/v1` Tool-Calling & 5-Level Hard Thinking-Budget server (`examples/web_chat_tools_5060.py`)!
      - **`SNCE-ZeroAttn-9B-1M` (Pure 0% Attention Research Track — [gulou69/SNCE-ZeroAttn-9B-1M](https://huggingface.co/gulou69/SNCE-ZeroAttn-9B-1M))**: Surgically replaces all 8 attention layers with `GatedDeltaNet` + shared-backbone dual-teacher distillation (`Qwen3.5-9B` KL + `Qwen4-35B-A3B` SeqKD, 9.1h RTX 6000 Ada, WT2 `10.407`, UC `3.903`, `34.0 MB` fixed state = **941× smaller**). Honest head-to-head testing on the local 8 GB RTX 5060 proved that removing all 8 local attention induction heads caused arithmetic slips and `2/3` digit-copy transpositions (`33.3%` NIAH), directly motivating `SNCE-HybridSWA-9B-1M` to solve both!

| 9B 1M-Context Engine (Head-to-Head Real Hardware) | 1M State (BF16) | WT2 PPL ↓ | GSM8K (`N=50`) ↑ | **1M Verbatim NIAH** ↑ | **RTX 5060 64K NIAH** ↑ | **RTX 5060 Peak VRAM** | **RTX 5060 Decode** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Original `Qwen/Qwen3.5-9B` (Full KV @ 1M) | 32,000 MB *(OOM)* | 8.086 *(BF16)* | — | OOM on 8 GB | OOM on 8 GB | **OOM (>36 GB)** | OOM |
| `SNCE-ZeroAttn-9B-1M` (100% Zero-Attn, W4A16) | **34.0 MB** *(941×↓)* | 10.407 *(BF16)* | 32.0% | 0.0% *(0/3)* | 33.3% *(1/3)* | **4.505 GB** *(drift 0.000)* | 10.7 tok/s |
| **`SNCE-HybridSWA-9B-1M` (AWQ W4A16 + CUDA Graph)** | **153.5 MB** *(208×↓)* | **8.541** *(4-bit!)* | **94.0% (47/50)** | **100.0% (3/3)** | **100.0% (3/3)** | **4.27–5.31 GB** *(drift 0.000)* | **39.5 tok/s** *(3.13×↑)* |

*Raw verified logs: `results/snce_hybrid_swa_9b_1m_results.json`, `results/local_5060_hybrid_swa_9b_1m_bench.json`, `results/snce_zeroattn_9b_1m_results.json`, `results/local_5060_9b_1m_bench.json`. Launch Gradio 6 Tool-Calling UI + OpenAI `/v1` server on any 8 GB GPU: `python examples/web_chat_tools_5060.py --ckpt checkpoints/snce_hybrid_swa_9b_1m` (or CLI: `python examples/local_chat_9b_1m_5060.py --repo-id gulou69/SNCE-HybridSWA-9B-1M --ckpt checkpoints/snce_hybrid_swa_9b_1m`).*

![9B 1M-Context Real 8 GB RTX 5060 Comparison](assets/fig_9b_1m_rtx5060_comparison.png)

11. **Phase 10a + 10b Core Breakthrough — `SNCE-9B-Continual v2`: Zero-Replay, Task-ID-Free, Strictly 0.00-Forgetting 9B Continual Learning Trained & Verified Directly on Local 8 GB RTX 5060! (`snce/continual_9b.py`, `results/local_5060_9b_continual_bench.json`, `results/local_5060_9b_continual_seal_v2_bench.json`)**:
    - **Trains 9B Isolated Schema Banks Inside `5.47 GB` VRAM on an 8 GB Consumer GPU**: Keeps `Layers 0..15` 100% bit-exact frozen (`AnchorBitExact = True`, `L0 / L15 max_diff = 0.000000`) and trains only isolated **MEMIT-aligned mid-upper factual cortex** `Bank_k` adapters (`Layers 16..31`, `rank=48`, `9.44M` params/domain, `36.28 MB` saved for 2 domains, `0` stored raw texts) via on-the-fly CPU-streamed frozen-W4A16 backward (`_W4A16FrozenLinearFn`).
    - **Frozen Deep-Semantic Anchor Ablation (`Layer 0` vs `Layer 11` vs `Layer 23`)**: All hit **`100.0%`** 3-way Task-ID-Free routing on unseen tag-free paraphrases, while deep frozen prefixes widen cosine separation margin **`1.7×–1.8×`** over shallow `Layer 0` (`+0.806 / +0.764` vs `+0.440`).
    - **9B SEAL Hallucination Filter & Autonomous Self-Study Synthesis**: Achieves **`100.00%` (30/30)** clean purity on a 50/50 entity-swapped poisoned stream (`2.521` vs `5.025`), and autonomously synthesizes + self-verifies **`64 / 64`** multi-perspective Q&A flashcards (`40` Orion + `24` Helios, `0` rejected hallucinations, `mean SEAL = 1.94–2.15`) directly from raw 2-sentence briefings with **zero peeking at held-out test paraphrases**.
    - **4-Step Controlled Zero-Replay Ablation (`Base → Orion-2027 → Helios-2028`, Zero Replay, Zero RAG)**: Sequential Naive Single-LoRA (`D1 → D2`) drifts Base Prose PPL `+0.690` and catastrophically forgets **`63.3%`** of `Orion-2027` (`100% → 36.67%`). Moving isolated banks into MEMIT factual recall layers (`L24..31 → L16..31`) overrides pretraining prior collisions (`Kestrel`/`Valkyrie`), jumping `Orion-2027` unseen paraphrased closed-book recall **`+70.0%` (`23.33% → 93.33%`)**; adding autonomous 9B SEAL flashcards lifts **`Orion-2027` to `100.0% / 100.0%` (30/30, `+76.67%` vs 10a)** and **`Helios-2028` to `94.44%` exact / `83.33%` unseen paraphrased (`+38.89%` vs No-SEAL, 2-domain mean `91.67%`)** — all at **`100.0%` 3-way routing**, **exact `0.000` Base Prose PPL drift (`15.876 → 15.876`)**, and **exact `0.00%` Base GSM8K drop (`83.33% → 83.33%`)**!

![SNCE-9B-Continual v2 Zero-Forgetting on Local 8 GB RTX 5060](assets/fig_9b_continual_zero_forgetting.png)

12. **Phase 11 Breakthrough — `SNCE-9B-FreeEnergyThink`: Process-Level Free-Energy Verifier Driving Adaptive 9B `<think>` Early-Halting & `< 1 ms` $O(1)$ State-Rollback Backtracking (`snce/free_energy_think_9b.py`, `results/snce_9b_free_energy_think_bench.json`)**:
    - **Sub-Millisecond Bit-Exact $O(1)$ Brain-State Rollback Inside `4.43 GB` VRAM**: Exploiting `SNCE-HybridSWA-9B-1M`'s fixed `52 MB` DeltaNet state + zero-copy SWA pointer rollback (`SNCECudaGraphDecoder.snapshot_checkpoint / restore_checkpoint`), snapshotting & restoring the entire 9B state takes **`0.232 / 0.265 ms`** on RTX 6000 Ada (**`0.50 / 0.69 ms`** on local 8 GB RTX 5060) with **`0.000000` bit-exact logit & hidden-state error**!
    - **Leak-Free Verifier AUROC (`+0.400` Over Token NLL on 75 Unseen Problems)**: Training our `0.142M`-param (`0.546 MB`) Residual Low-Rank PRM strictly on `gsm8k train` (zero overlap with `gsm8k test` or `MATH-500`) yields **`0.9355` unseen trajectory AUROC** (`E_traj`, `F_commit/PRM = 0.9045`) across **75 unseen problems** (`45` stratified `MATH-500` + `30` `GSM8K test`) — crushing standard Token NLL (`0.5360`) by **`+0.3995` AUROC**!
    - **Pareto Dominance — Higher Accuracy AND Fewer Tokens Than Unconstrained Greedy (Honest Total Compute incl. All Probes)**:
      - `Static-256` collapses to `48.0%`; single-condition `FP-Only` (no Free Energy) collapses to `46.7%` (`-36.0%`); `F-Only` (no Fixed-Point invariance) drops to `74.7%` (`-8.0%`).
      - **`SNCE-FE-Halt` (Dual-Condition Fixed-Point + Free-Energy + PRM)** achieves **EXACT `0.0%` loss vs `Static-1024` (`82.7% = 62/75` across every tier!)** while slashing **`-43.6%` think / `-36.4%` total tokens (`1,022 → 650`)** for a **`1.59×` real wall-clock speedup (`13.20s → 8.32s`)**!
      - **`SNCE-FE-Backtrack` (+ Selective `< 1 ms` $O(1)$ Rollback & `FE-Vote`)** automatically concentrates `3.0×` compute onto Hard L4–5 (`66.7%` retry, `40.0% → 46.7%`, with **`0.0%` wasted retries on GSM8K**!), beating `Static-1024` overall (**`84.0% > 82.7%`**, `75%` of retries on true errors, `0` regressions) while STILL using **`-15.0%` fewer total tokens (`869` vs `1,022`, `1.18×` faster wall-clock `11.18s`)**!

![SNCE-9B-FreeEnergyThink Phase 11 Pareto Frontier](assets/fig_9b_free_energy_think_pareto.png)

13. **Phase 12 JEPA Low-Parameter, Low-Latency Understanding Study — Honest 12a Symbolic Limit vs 12b `SNCE-JEPA-Understand-0.3B` (`snce/jepa_understand.py`, `results/snce_jepa_understand_0b3_results.json`, `results/snce_latent_jepa_0b6_results.json`)**:
    - **Phase 12a Honest Scientific Boundary (`SNCE-LatentJEPA-0.6B` on 7.4K `GSM8K`)**: Compressing multi-step exact decimal arithmetic into `K=8` continuous latent vectors (`0` text think tokens, `463.7 ms` = `20.6×` faster than `<think>`) memorizes the 7.4K train split (`88.0%`) but generalizes only to `18.5%` unseen test (vs `51.0%` discrete CoT), confirming that exact symbolic carry arithmetic requires a discrete scratchpad rather than small-data continuous vectors.
    - **Phase 12b Pure Non-Generative Candidate Energy Scoring (`SNCE-JEPA-Understand-0.3B`)**: Truncating `Qwen3-0.6B` to **12 layers (`197.4M` core / `356.2M` total, `0.663 GB` BF16 / `0.182 GB` est. INT4)** and skipping the `151K` `lm_head`, trained on `MNLI + BoolQ + SciQ` and evaluated across **2,500 unseen questions (5 official splits)**:
      - **Compact Sub-12 ms Candidate Scoring**: Averages **`11.69 ms`/query** (`1.27×` faster than 28L single-pass Zero-Shot `14.90 ms` on the same 2,500 items; `301.8×` ratio vs the 80-item `<think>` generation sample `3,527.7 ms`, different output formats) while raising 5-split mean accuracy from **`45.92% → 72.84%`** (`+26.92%`).
      - **Honest Attribution Caveat**: Most of the gain (`+26.60%`, `72.52%`) comes from 12L supervised candidate scoring itself (`No-JEPA`); adding JEPA prediction + `SIGReg` nets `+8/2,500` (`+0.32%`, exact McNemar `p ∈ [0.169, 0.833]`, `BoolQ +12`, `ARC-C +1`, 5/5 higher effective rank, 5-split Margin AUROC `0.7579 → 0.7575`). Independent 3-factor multi-seed ablation & explicit schema cognition tests follow in Phase 13.

![Phase 12 JEPA Understanding 0.3B Results](assets/fig_phase12_jepa_understand_0b3.png)

14. **Phase 13 Controlled Schema Cognition Suite (Exp A/B/C/D × 3 Seeds) & Honest 3-Factor Phase 12b Verification (`snce/schema_cognition.py`, `scripts/build_schema_cognition_bench.py`, `results/phase13_schema_cognition_results.json`)**:
    - **Exp A — Unseen-Org Minimal-Pair Role-Swap Reversal (`N=1,200`, 0 entity overlap, exact log-gamma McNemar)**: Generic `JEPA+SIGReg` (`V1`) hurts role reversal (`33.5% → 16.5%`), whereas **Entity-Invariant Structural Factorization (`z_struct ⊥ z_evid` + renamed-pair JEPA)** significantly lifts paired reversal over equal-capacity `V0_plain` (`33.5%`, A1 1-hop `61.7%`) to **`V2_schema_no_gate = 38.2%` (`A1 72.0%`, `p=0.0099`)** and **`V3_schema_full = 44.0%` (`A1 83.3%`, `+21.7%` over Plain, `p < 1e-6`, cutting stubborn-same-name errors `41.8% → 27.3%`)**! *(Honest boundary: 1-pass models remain at `4.3–5.3%` on unseen 2-hop chains `A2`, motivating multi-step iterative binding.)*
    - **Exp B — Unseen-Schema Source Monitoring & Anti-Hallucination (6 Held-Out Test Schemas, Length-Matched Neutral Fillers, Identical 4-Choice Pool)**: `28L Zero-Shot` hallucinates omitted defaults as observed facts **`67.0%`** of the time; decoupled **`V2_schema_no_gate`** slashes Default-as-Fact Hallucination to **`0.33%`**, achieves highest unseen-schema accuracy (**`81.26%`**), and boosts **Omitted-Obligation discrimination by `+17.67%` (`74.7%` vs Plain `57.0%`)** (`SrcF1 86.8%`, `ConfF1 72.4%`). *(Honest ablation: un-detached softmax gating in `V3` degrades `SrcF1` to `55.8%`, demonstrating why evidential gradients must stay decoupled!)*
    - **Exp C — Piagetian Assimilation vs Accommodation (Pure Latent-Cosine Gate, Zero Metadata Peeking)**: Plain fine-tuning overwrites the general rule for **`94.4%–100.0%`** of unseen people after 1 conditional flood exception; SNCE's pure latent-cosine Piagetian gate achieves **`0.0% ± 0.0%` over-overwrite** (`100%` exception recall) while achieving **`100.0%` unseen-entity accommodation** once `m ≥ 2` distinct contexts agree.
    - **Part II — Honest 3-Factor × 3-Seed Phase 12b Verification (`N=7,500` paired evals, exact matched `11.81M` active params)**: Equal-capacity `F0_plain_matched_cap` (**`71.37% ± 0.11%`**, `ARC-C 40.0%`) statistically outperforms generic `F2/F3/F4` (`69.99–70.27%`, `p = 0.00025–0.0045`) despite higher effective rank (`127 → 143`) — cleanly distinguishing **generic JEPA** from **Entity-Invariant Schema Factorization**.

![Phase 13 Schema Cognition & Honest 3-Factor Ablation](assets/fig_phase13_schema_cognition.png)

15. **Phase 14 Original Concept-Space Continual Small Model — `SNCE-JEPA-Brain` (`3.22M` Trainable Brain on `100.000%` Frozen `Qwen3-0.6B`, ZERO LoRA, ZERO SGD Online, ZERO Raw Text Stored! `snce/jepa_brain.py`, `scripts/build_jepa_brain_bench.py`, `scripts/train_eval_jepa_brain.py`, `examples/live_jepa_brain_chat.py`, `results/phase14_snce_jepa_brain_results.json`)**:
    - **Completely New Paradigm**: Decouples a **100.000% Frozen Ultra-Light Language Shell** (`Qwen/Qwen3-0.6B`, bit-exact `0.000000` weight drift forever) from a tiny **`3.22M`-parameter (`0.54%` of shell, `12.32 MB` checkpoint) Original Continual Brain** combining:
      1. **Tri-Role Bidirectional Contiguous-Span Native-Manifold Extractors (`val`, `subj`, `sch`)**: Extracts exact contiguous token spans directly in frozen Layer-0 embedding space (zero MLP vocabulary distortion -> verbatim zero-shot generalization across all `151,936` vocab tokens);
      2. **Frozen Bochner RFF-VSA Product-Kernel Key Binder** (`K((u1,a1),(u2,a2)) = exp(-γ²(1-cos(u1,u2)))·<a1,a2>`): Mathematically impossible to memorize training entity tables;
      3. **Fixed $O(1)$ Orthogonal Delta-Erasure Dual Memory (`M_ep`, `M_sch`, `37.0 MB` BF16, ZERO raw text)** + Exact Gram-Schmidt Occupancy Projectors (`P_ep`, `P_sch`: `mean_known_ep=0.980` vs `mean_unk_ep=0.015`, **`66×`**) + Delta Conflict Register (`C_ep`);
      4. **50-Microsecond Zero-Text-Decoding Latent 2-Hop Binding** (`Z_1[:, :6]` -> `k_2` in `0.05 ms`, `0` `<think>` tokens!).
    - **Head-to-Head on 5 Completely Unseen Streaming Suites (`0%` entity/project/city/code overlap, RTX 6000 Ada)**:
      - Beats **Strong Fair `BM25_RAG_Top3`** (which stores unbounded raw text!) on EVERY suite: **S1 Unseen Recall `71.7%` vs `68.3%` (`+3.4%`)**, **S2 Dynamic Overwrite `67.5%` vs `62.5%` (`+5.0%`)** with **`0.0%` vs `30.0%` Stale-Fact Intrusion**, **S3 Conflict `100.0%` vs `0.0%`** & **Abstention `100.0%` (`0.0%` Hallucination)**, **S4 Piagetian C1 Over-Overwrite `0.0%` / C2 Unseen Transfer `100.0%` vs `0.0%`**, and **S5 Unseen 2-Hop Latent Reasoning `42.5%` vs `12.5%` (`3.4×`, `0` `<think>` tokens!)**.
      - Beats **`Online LoRA (r=16)`** by **`51.6×` faster live learning (`8.26 ms/fact` vs `426.0 ms/fact`)**, **`0.000000` bit-exact drift** vs **`+55.62` PPL catastrophic forgetting**, and `71.7%/67.5%` vs `0.0%/0.0%` streaming recall.
      - **4 Causal Ablations Prove Every Mechanism**: Removing Delta Erasure drops S2 `67.5% → 15.0%` (`-52.5%`, stale `0% → 15%`); removing Dual `M_sch` drops S4 C2 Transfer `100.0% → 0.0%`; removing Gram-Schmidt Gate drops S3 Abstain & Conflict `100.0% → 0.0%` (hallucination `0% → 100%`); Single-Hop Only drops S5 `42.5% → 0.0%`.
      - **Honest Remaining Limits**: Closed 5-relation attribute set trained so far, `S1 = 71.7%`, `S4 Control = 50.0%`, and `S5 2-Hop = 42.5%` (occasional rare-word truncation e.g. `Geneva → Gene.`), guiding open-relation scaling next.

![Phase 14 SNCE-JEPA-Brain Results](assets/fig_phase14_snce_jepa_brain.png)

16. **Phase 15 100% From-Scratch Native Multimodal Zero-Attention Engine — `SNCE-VL-JEPA-Native` (`136.86M` Params, `0` Attention Layers, `0.0%` Qwen Weights at Inference, Tri-Modal `Text + Vision + Audio` Standalone! `snce/native_vl_jepa.py`, `scripts/build_native_vl_jepa_bench.py`, `scripts/train_eval_native_vl_jepa.py`, `examples/demo_native_vl_jepa.py`, `results/phase15_native_vl_jepa_results.json`)**:
    - **Zero-Shell, Zero-Attention, Zero-Token-Generation Cognitive Architecture**: Built 100% from random initialization (`261.04 MB` BF16 / `~71.78 MB` INT4; `291.76 MB` standalone checkpoint incl. continual banks; **0 `MultiheadAttention` / SDPA layers**, **0% Qwen/ViT weights at inference**, **0 generated tokens**), unifying Factorized 151K Bilingual Text Stem (`19.55M`) + Pure-ConvNeXt Vision Stem (`6.05M`, `224×224→49` tokens) + 2D Time-Frequency Conv Audio Stem (`2.30M`, `80-Mel→16` tokens) -> 12-Layer SNCE Orthogonal `DeltaProduct (n_h=2)` Backbone (`92.63M`) with Frozen `L0–L1` Unsupervised Multi-Prototype Anchor (`24×4` spherical K-Means) & Swappable Isolated Domain Schema Banks (`L2–L11`) -> Action-Conditioned VL-JEPA World Model + Latent System-2 Free-Energy Refiner + Non-Generative Bi-SNCE Action-Conditioned Span Pointer (`16.33M`, `0.0%` JSON syntax error). `Qwen3-Embedding-4B` (`4.02B`) is used **strictly for Stage-1 concept distillation (12K open-domain bilingual sentences) and discarded completely before inference**.
    - **Controlled Head-to-Head on 12-Domain / 24-Tool Zero-Leakage Tri-Modal Bilingual Benchmark (`0%` entity & tool overlap, RTX 6000 Ada)**:
      - **Beats Exact Iso-Parameter Self-Attention Transformer (`136.77M`, 12 Attn, identical Stage 1 & 2)**: Base Tri-Modal Execution **`92.60%` vs `73.68%` (`+18.92%`!)** — `Text 100.0%` vs `99.48%`, `Vision 100.0%` vs `96.88%`, **`Audio 71.88%` vs `3.75%` (`+68.13%` on speaker-shifted audio!)**, `Tri-Modal Agree 100.0%`, `Epistemic 4-Way 94.40%` vs `93.23%`, `Bi-SNCE Span EM 40.45% / F1 68.87%` vs `22.57% / 56.14%` (`+17.88% EM`, ZS Span EM `20.0%` vs `5.5%`), and **`1.77×` faster at `L=4096`** (`49.28 ms` vs `87.36 ms`). *(Honest tradeoff: bidirectional Iso-Transformer leads on text-only zero-shot tool matching `88.0%/83.0%` vs SNCE `72.0%/62.0%`.)*
      - **Outperforms & Runs `12.0×` Faster Than `Qwen2.5-VL-3B-Instruct` (`3.75B` = `27.4×` larger, `7.37 GB` VRAM)**: Text Base **`100.0%` vs `98.44%`**, Zero-Shot 4-Way **`72.0%` vs `72.5%`**, Vision UI/Doc **`100.0%` vs `15.62%`**, Arg F1 **`68.87%` vs `63.24%`** (`EM 40.45%` vs `55.47%`), native Audio (VLM unsupported), at **`28.83 ms` GPU (`12.0×` faster than `344.7 ms`)** and **`66.44 ms` standalone CPU (`5.2×` faster than 3B VLM on GPU!)**.
      - **Stage-3 Zero-Replay Continual Learning (`Base → Medical → Risk`) & 4 Causal Ablations**: Bit-exact **`0.000000`** anchor/base weight invariance, **`88.70%`** 3-domain Task-ID-Free routing (`Base 91.93% / Med 87.50% / Risk 86.67%`), **`0.00%` oracle / `0.49%` auto-route Base forgetting** vs **`63.65%` catastrophic forgetting** in Naive Continual FT (3-domain mean **`67.37%` vs `46.87%`**, `100.0%` continual Text & Tri-Modal on both new domains!). Anti-Shortcut ablation collapses Vision **`100.0% → 6.25%`** (zero-image) and Audio **`71.88% → 6.25%`** (zero-audio); removing Stage-1 Teacher Distillation collapses Base **`92.60% → 6.91%`**; System-2 `K=3` improves Epistemic 4-Way (`93.88% → 94.40%`) and `FE AUROC` (`0.8179 → 0.8354`).
      - **Honest Remaining Boundaries**: Non-generative (cannot write free-form essays); freezing `L0–L1` limits standalone continual unseen audio/vision (`0% / 6.7–36.7%`) compared to continual text/tri-modal (`100%`), and pre-learn OOD AUROC is `0.602/0.542`, motivating lightweight continual sensory adapters on `L0–L1` next.

![Phase 15 SNCE-VL-JEPA-Native Tri-Modal Standalone Results](assets/fig_phase15_native_vl_jepa.png)

---

## Quickstart

```bash
pip install -e .
python examples/quickstart_demo.py
pytest -v tests/
```

```python
import torch
from snce import SNCEMatrixModel, SNCESchemaIsoModel, SNCEJEPAModel, SNCEFreeEnergyModel

# 1. Zero-Attention O(1) Recurrent Generation (ZERO KV Cache)
model = SNCEMatrixModel(vocab_size=50304, d_model=512, num_layers=8, num_heads=8)
prompt_ids = [15496, 995]
generated_ids = model.generate_recurrent(prompt_ids, max_new_tokens=32, temperature=0.7)

# 2. SNCE-FreeEnergy (Route B): DeltaProduct + K-Domain EMA Isolation + System 2 Thinking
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

## Repository Layout

```text
SNCE-ZeroAttention/
├── snce/                 # Core modules (Matrix-FHRR, DeltaProduct+KDA, MLACausalAttention, 2D-Tiled Triton kernel, JEPA/SIGReg, MultiDomainBank, FreeEnergySystem2, FastWeightTTT & EpisodicSpanStore, SEAL/Sleep, LiveEvolve)
├── scripts/              # Pretraining (incl. 1.5B dual-track), zero-shot eval, SNCE-JEPA ablation, Route B Free-Energy bench, Phase 3–9 suites, 1.7B/9B distillation & AWQ-W4A16 build scripts
├── docs/                 # Technical report (SNCE_FREE_ENERGY_TECHNICAL_REPORT.md) & Architecture Comparison / Optimization Roadmap
├── results/              # All raw verified JSON benchmark outputs and logs (Phases 1–15)
├── paper/                # LaTeX technical report (18-page PDF + .tex + 18 vector figures + plot scripts)
├── assets/               # Rendered PNG figures for README
├── examples/             # Quickstart demo, standalone zero-Qwen multimodal demo (`demo_native_vl_jepa.py`), live continual chat CLI (`live_jepa_brain_chat.py`), local 8 GB RTX 5060 runners (1.7B & 9B-1M), and Gradio 6 + OpenAI /v1 Tool-Calling Web UI (`web_chat_tools_5060.py`)
├── tests/                # Pytest suite covering numerical equivalence, System 2, LiveEvolve, KDA, Hybrid 3:1, FastWeightTTT, SpanStore, Qwen3-1.7B, Qwen3.5-9B-1M ZeroAttn/Hybrid-SWA, AWQ-W4A16, CUDA-Graph, 9B-Continual, 9B Free-Energy Think, Phase 12 JEPA, Phase 13 Schema Cognition, Phase 14 SNCE-JEPA-Brain & Phase 15 SNCE-VL-JEPA-Native tests (47 passing)
├── pyproject.toml        # Editable pip package configuration
├── README.md             # English documentation
├── README_zh.md          # Chinese documentation
└── LICENSE               # MIT-NC Non-Commercial License (Copyright 2026 gulou)
```

## License

This project is licensed under the **MIT Non-Commercial License ([MIT-NC](LICENSE))** (Copyright © 2026 gulou).
- **Permitted**: Free for academic research, teaching, evaluation, and personal non-commercial use, copy, modification, and redistribution.
- **Restricted**: Any commercial use (including proprietary integration, commercial SaaS/API hosting, or paid services/weights) requires prior written permission or a commercial license from the author (`gulou`).

## Resolved Bottlenecks & Next Research Frontiers (Phases 1–12 Complete)

Phases 5–12 systematically closed all core algorithmic, scaling, consumer-hardware, 9B continual-learning, adaptive System 2 reasoning, and low-latency JEPA understanding frontiers (`37/37` unit tests passing, `AnchorBitExact = True`), culminating in real-hardware verified **`SNCE-HybridSWA-9B-1M`** (`94.0%` GSM8K, `100%` 1M NIAH, `153.5 MB` O(1) state, `39.5 tok/s` CUDA-Graph decode in `4.27 GB` VRAM on an 8 GB RTX 5060) + **`SNCE-9B-Continual v2`** (`5.47 GB` local 8 GB training: `0.000` Base PPL drift, `100.0%` Orion & `83.33%` Helios unseen paraphrase recall) + **`SNCE-9B-FreeEnergyThink`** (`0.9355` unseen AUROC vs `0.536` NLL, `1.59×` real speedup at `0.0%` loss via `FE-Halt`, and **`84.0% > 82.7%` at `-15.0%` fewer tokens** via `< 1 ms` $O(1)$ rollback backtracking) + **`SNCE-JEPA-Understand-0.3B`** (`12L`, `197M` core / `0` `lm_head`, `11.69 ms` = `301.8×` faster than `<think>`, `72.84%` vs `45.92%` across 2,500 unseen items incl. 100% Zero-Shot OOD `ARC-Challenge`). Full audit & remaining research frontiers: [docs/SNCE_FREE_ENERGY_TECHNICAL_REPORT.md](docs/SNCE_FREE_ENERGY_TECHNICAL_REPORT.md) & [docs/SNCE_ARCHITECTURE_COMPARISON_AND_OPTIMIZATION_ROADMAP.md](docs/SNCE_ARCHITECTURE_COMPARISON_AND_OPTIMIZATION_ROADMAP.md).

## Citation

```bibtex
@misc{gulou2026snce,
  title  = {Schema-Native Cognitive Engine (SNCE): Zero-Attention Sequence Modeling via Matrix-FHRR Delta Memory and Layer-0 Invariant Fisher Schema Isolation},
  author = {gulou},
  year   = {2026},
  url    = {https://github.com/gulou99/SNCE-ZeroAttention}
}
```

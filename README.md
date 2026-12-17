# SNCE-ZeroAttention

**Schema-Native Cognitive Engine (SNCE): 100% Zero-Attention Sequence Modeling via 2D Matrix-FHRR Delta Memory and Frozen Layer-0 Invariant Fisher Schema Isolation**

<p align="center">
  <a href="https://github.com/gulou99/SNCE-ZeroAttention/actions/workflows/ci.yml"><img src="https://github.com/gulou99/SNCE-ZeroAttention/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/gulou99/SNCE-ZeroAttention/releases/tag/v0.1.0"><img src="https://img.shields.io/badge/release-v0.1.0-0f766e.svg" alt="Release v0.1.0"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-1b365d.svg" alt="MIT License"></a>
  <a href="paper/SNCE_ZeroAttention_Paper.pdf"><img src="https://img.shields.io/badge/paper-PDF-c0392b.svg" alt="Paper PDF"></a>
  <a href="https://huggingface.co/gulou69/SNCE-ZeroAttention-10B-Chat"><img src="https://img.shields.io/badge/HuggingFace-10B_Weights-ffd21e.svg" alt="HuggingFace Weights"></a>
</p>

<p align="center">
  <b>English</b> | <a href="README_zh.md">简体中文</a> &nbsp;&bull;&nbsp;
  <a href="paper/SNCE_ZeroAttention_Paper.pdf">Technical Report (PDF)</a> &nbsp;&bull;&nbsp;
  <a href="https://huggingface.co/gulou69/SNCE-ZeroAttention-10B-Chat">HuggingFace Weights</a> &nbsp;&bull;&nbsp;
  <a href="results/">Raw Verified JSON Logs</a> &nbsp;&bull;&nbsp;
  <a href="LICENSE">MIT License</a>
</p>

**SNCE-ZeroAttention** is an open-source, **100% zero-attention** cognitive sequence architecture built from scratch to tackle two coupled bottlenecks of modern Transformers and linear RNNs:
1. **Quadratic prefill & growing KV-cache memory** $\rightarrow$ solved via **2D Matrix-FHRR Delta-Erasure Memory** with an exact **Chunkwise WY parallel scan ($C=32$)** during training and strictly **$O(1)$ zero-KV-cache** recurrent decoding during inference.
2. **Catastrophic forgetting under zero-replay continual adaptation** $\rightarrow$ solved via **Frozen Layer-0 Invariant Fisher Schema Isolation (`SNCE-SchemaIso v3`)**, which stores only `2 KB` of per-domain Layer-0 statistics (zero replayed text/tokens) and achieves **98.1% / 98.8%** strictly causal, **task-ID-free** routing.

---

## Key Empirical Results (Single NVIDIA RTX 6000 Ada)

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

---

## Quickstart

```bash
pip install -e .
python examples/quickstart_demo.py
pytest -v tests/
```

```python
import torch
from snce import SNCEMatrixModel, SNCESchemaIsoModel

# 1. Zero-Attention O(1) Recurrent Generation (ZERO KV Cache)
model = SNCEMatrixModel(vocab_size=50304, d_model=512, num_layers=8, num_heads=8)
prompt_ids = [15496, 995]
generated_ids = model.generate_recurrent(prompt_ids, max_new_tokens=32, temperature=0.7)

# 2. Zero-Replay Continual Adaptation via Frozen Layer-0 Fisher Gate
iso_model = SNCESchemaIsoModel(vocab_size=50304, d_model=512, num_layers=8, num_heads=8)
# Phase 1: train with force_bank=1, then call iso_model.record_layer0_stats(d1_chunks, slot=1)
# Phase 2: call iso_model.record_layer0_stats(d2_chunks, slot=2) & iso_model.freeze_and_activate_phase2()
#          train Bank 2 with force_bank=2 (aux_loss=0.0)
# Inference: call iso_model(x) with force_bank=None (strictly causal & task-ID-free)
```

## Repository Layout

```text
SNCE-ZeroAttention/
├── snce/                 # Core PyTorch modules (Matrix-FHRR, Fisher Schema Bank, Models)
├── scripts/              # End-to-end training, zero-shot evaluation, and ablation scripts
├── results/              # All raw verified JSON benchmark outputs
├── paper/                # 5-page LaTeX technical report (PDF + .tex + vector figures + plot script)
├── assets/               # Rendered PNG figures for README
├── examples/             # Runnable CPU/GPU quickstart demo
├── tests/                # Pytest numerical equivalence & invariance tests
├── pyproject.toml        # Editable pip package configuration
├── README.md             # English documentation
├── README_zh.md          # Chinese documentation
└── LICENSE               # MIT License (Copyright 2026 gulou)
```

## Honest Limitations

- **MQAR Hard (`L=512, KV=32`) at narrow width (`d=128`)**: Matrix-FHRR drops to `0.02%` when state capacity is saturated.
- **CLUTRR ID vs. OOD tradeoff**: Pure-native SNCE achieves `9.0×` higher 10-hop OOD accuracy (`36.89%` vs. `4.10%`), but lower 2–4 hop ID accuracy (`39.19%` vs. `95.50%`).
- **Full-parameter SFT alignment tax**: Standard full-weight SFT on our 5B base model increased WikiText-2 PPL (`45.19 → 108.17`); applying `SNCE-SchemaIso v3` directly to SFT at 283M–1B+ scale and extending Fisher gating to $K \gg 2$ sequential domains are active next steps.

## Citation

```bibtex
@misc{gulou2026snce,
  title  = {Schema-Native Cognitive Engine (SNCE): Zero-Attention Sequence Modeling via Matrix-FHRR Delta Memory and Layer-0 Invariant Fisher Schema Isolation},
  author = {gulou},
  year   = {2026},
  url    = {https://github.com/gulou99/SNCE-ZeroAttention}
}
```

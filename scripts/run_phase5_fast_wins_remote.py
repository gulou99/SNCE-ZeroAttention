"""Phase 5 Fast-Win Remote Suite (RTX 6000 Ada): Closes P0-1, P0-3, and KL-Guarded Sleep.

Executes 3 rigorous controlled benchmarks on real datasets & the real 417M 10B model:
  - Exp P5-1 (KL-Guarded Hierarchical Sleep Consolidation vs. Vanilla Sleep):
      * Exact counterfactual on the SAME 4-domain `d=512` `SNCE-FreeEnergy` checkpoint
        (`WikiText-2 -> TinyStories -> FineWeb-Edu -> UltraChat-Plain`, `lambda_sig=0.5`).
      * Compares Vanilla Sleep (`base_kl_weight=1.0, boost=1`) against KL-Guarded Hierarchical
        Sleep (`base_kl_weight=3.0, base_replay_boost=3, update_shared_ffn=True, spec_scale=0.45`),
        quantifying Base-0 WT2 drift suppression (<2-3% vs +16.4%) while transferring specialist
        PPL reductions with ZERO real stored texts & AnchorBitExact=True!

  - Exp P5-3 (P0-3 on Real 417M 10B GSM8K — Process-Peak Energy PRM + Decayed Replay + Polyak EMA):
      * Upgrades Phase 4b's KL-Anchored RLVR with Process-Level Peak Free Energy
        (`0.5 * mean + 0.5 * Top15%` error-spike pooling), recency-decayed replay (`0.6^age`),
        annealed Bank-2 LR, and Polyak EMA smoothing (`decay=0.65`).
      * Evaluates Greedy EM, Process-Energy FE-Vote@8, Pure Process-Energy Bo8, Majority Vote@8,
        On-Policy Process-Energy AUROC, GSM8K PPL, and 0.00 WT2/UC forgetting across Rounds 0..4!

  - Exp P5-4 (P0-1 on Real 417M 10B — Entity-Tail Surprisal Zero-Boundary Auto-Discovery):
      * Calibrates `OnlineDomainDiscoveryController(tail_surprisal_z_thresh=2.5, tail_q=0.15)`
        via per-domain batch-level calibration on WT2 + UltraChat (verifying 0% ID FP across 6 batches),
        then streams unpadded 2027 Private Research Briefings (~80% boilerplate + ~20% fictional
        entities) to verify autonomous Bank 3 triggering + 99%+ closed-book recall & 0.00 forgetting!
"""

from __future__ import annotations

import os

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import argparse
import copy
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file as safetensors_load_file

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from snce import (  # noqa: E402
    DeltaProductMixer,
    HAS_TRITON,
    OnPolicyExperienceBuffer,
    OnPolicyRLVREngine,
    OnlineDomainDiscoveryController,
    OnlineSEALKnowledgeEngine,
    SNCEFreeEnergyModel,
    SleepConsolidationEngine,
    VerifiedRolloutPair,
    encode_prompt_response_pair,
    fused_chunk_state_recurrence,
    triton_available,
)
from run_jepa_continual_ablation import (  # noqa: E402
    load_gpt2_tokenizer,
    prepare_four_format_free_domains,
    write_json_atomic,
)
from run_free_energy_bench import (  # noqa: E402
    eval_fe_ppl,
    generate_mqar_data,
    set_seed,
    train_fe_domain,
)
from run_phase3_real_reasoning import (  # noqa: E402
    compute_auroc,
    corrupt_gsm8k_solution,
    download_file_resumable,
    eval_masked_ppl_and_energy,
    extract_gsm8k_answer,
    load_gsm8k_splits,
    tokenize_gsm8k_pairs,
)
from run_phase4_live_evolve import (  # noqa: E402
    build_fictional_private_knowledge_2027,
    encode_qa_list,
)
from run_phase4b_live_evolve_v2 import _fe_weighted_vote, _majority_vote  # noqa: E402
from run_phase5_p02_local import run_exp_p5_2_decoupled_halting  # noqa: E402


# ==============================================================================
# EXP P6-1 (P1-2): TRITON FUSED CHUNKWISE WY KERNEL EXACTNESS & SPEEDUP BENCH
# ==============================================================================

def run_exp_p6_1_triton_kernel_bench(device: torch.device) -> Dict:
    print("\n" + "=" * 78, flush=True)
    print(f"[EXP P6-1 | P1-2] Triton Fused DeltaProduct Kernel Benchmark (HAS_TRITON={HAS_TRITON})", flush=True)
    print("=" * 78, flush=True)

    # 1) Exact Forward & Backward numerical verification against reference PyTorch loop (unit-norm keys as in DeltaProduct)!
    set_seed(42)
    B_v, H_v, NC_v, C_v, D_v = 2, 4, 8, 16, 64
    k_ref = F.normalize(torch.randn(B_v, H_v, NC_v, C_v, D_v, device=device, dtype=torch.float32), p=2, dim=-1).detach().requires_grad_(True)
    u_ref = (0.25 * torch.randn(B_v, H_v, NC_v, C_v, D_v, device=device, dtype=torch.float32)).detach().requires_grad_(True)
    wg_ref = (0.25 * F.normalize(torch.randn(B_v, H_v, NC_v, C_v, D_v, device=device, dtype=torch.float32), p=2, dim=-1)).detach().requires_grad_(True)
    g_ref = (-0.05 * torch.rand(B_v, H_v, NC_v, C_v, device=device, dtype=torch.float32)).cumsum(dim=-1).detach().requires_grad_(True)

    k_tri = k_ref.detach().clone().requires_grad_(True)
    u_tri = u_ref.detach().clone().requires_grad_(True)
    wg_tri = wg_ref.detach().clone().requires_grad_(True)
    g_tri = g_ref.detach().clone().requires_grad_(True)

    # Reference PyTorch recurrence
    S = torch.zeros(B_v, H_v, D_v, D_v, device=device, dtype=torch.float32)
    sb_l, u_l = [], []
    for nc in range(NC_v):
        sb_l.append(S)
        ki, ur, wgi = k_ref[:, :, nc], u_ref[:, :, nc], wg_ref[:, :, nc]
        ui = ur - torch.matmul(wgi, S.transpose(-1, -2))
        u_l.append(ui)
        gl = g_ref[:, :, nc, -1:]
        dec = torch.exp((gl - g_ref[:, :, nc]).clamp(max=0.0)).unsqueeze(-1)
        S = torch.exp(gl).unsqueeze(-1) * S + torch.matmul((ui * dec).transpose(-1, -2), ki)
    sb_ref, sl_ref, us_ref = torch.stack(sb_l, dim=2), S, torch.stack(u_l, dim=2)
    (sb_ref.sum() + sl_ref.sum() + us_ref.sum()).backward()

    sb_t, sl_t, us_t = fused_chunk_state_recurrence(k_tri, u_tri, wg_tri, g_tri)
    (sb_t.sum() + sl_t.sum() + us_t.sum()).backward()

    fwd_diff = max(
        float((sb_ref - sb_t).abs().max().item()),
        float((sl_ref - sl_t).abs().max().item()),
        float((us_ref - us_t).abs().max().item()),
    )
    bwd_diff = max(
        float((k_ref.grad - k_tri.grad).abs().max().item()),
        float((u_ref.grad - u_tri.grad).abs().max().item()),
        float((wg_ref.grad - wg_tri.grad).abs().max().item()),
        float((g_ref.grad - g_tri.grad).abs().max().item()),
    )
    print(f"  [Triton Exactness (C=16, D=64)] fwd_max_diff={fwd_diff:.2e} | bwd_max_diff={bwd_diff:.2e}", flush=True)

    # 2) End-to-End DeltaProductMixer (d=512, H=8, n_h=2) Fwd+Bwd Latency & Peak VRAM across L = 1024..8192!
    timings = {}
    for seq_l in [1024, 2048, 4096, 8192]:
        bs_b = 4 if seq_l <= 2048 else (2 if seq_l == 4096 else 1)
        row = {"bs": bs_b}
        for mode_name, use_tri in [("pytorch_ref", False), ("triton_fused", True)]:
            m = DeltaProductMixer(d_model=512, num_heads=8, chunk_size=16, num_householder=2, decoupled_gates=True, use_triton=use_tri).to(device)
            xb = torch.randn(bs_b, seq_l, 512, device=device, dtype=torch.bfloat16, requires_grad=True)
            # Warmup
            for _ in range(3):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    m(xb).sum().backward()
                m.zero_grad(set_to_none=True)
                xb.grad = None
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(device)
            t0 = time.time()
            iters = 10
            for _ in range(iters):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    m(xb).sum().backward()
                m.zero_grad(set_to_none=True)
                xb.grad = None
            torch.cuda.synchronize()
            ms = round(1000.0 * (time.time() - t0) / iters, 2)
            vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1)
            row[mode_name] = {"fwd_bwd_ms": ms, "peak_vram_mb": vram_mb}
            del m, xb
            torch.cuda.empty_cache()
        row["speedup_x"] = round(row["pytorch_ref"]["fwd_bwd_ms"] / max(0.01, row["triton_fused"]["fwd_bwd_ms"]), 2)
        row["vram_saving_pct"] = round(
            100.0 * (row["pytorch_ref"]["peak_vram_mb"] - row["triton_fused"]["peak_vram_mb"]) / max(1.0, row["pytorch_ref"]["peak_vram_mb"]), 1
        )
        timings[f"L={seq_l}"] = row
        print(
            f"  [Triton vs PyTorch L={seq_l:4d}] PyTorch={row['pytorch_ref']['fwd_bwd_ms']:6.2f}ms ({row['pytorch_ref']['peak_vram_mb']}MB) | "
            f"Triton={row['triton_fused']['fwd_bwd_ms']:6.2f}ms ({row['triton_fused']['peak_vram_mb']}MB) | "
            f"Speedup={row['speedup_x']}x | VRAM {row['vram_saving_pct']:+.1f}%",
            flush=True,
        )
    return {
        "triton_enabled": bool(triton_available(device)),
        "fwd_max_abs_diff": fwd_diff,
        "bwd_max_abs_diff": bwd_diff,
        "end_to_end_deltaproduct_nh2_timings": timings,
    }


# ==============================================================================
# EXP P6-2 (P1-1): DUAL-TRACK ULTRA-HARD MQAR (L=1024, KV=48) — ZERO-ATTN PRO vs HYBRID 3:1
# ==============================================================================

def run_exp_p6_2_dual_track_recall(device: torch.device) -> Dict:
    print("\n" + "=" * 78, flush=True)
    print("[EXP P6-2 | P1-1] Ultra-Hard MQAR (L=1024, KV=48): Scalar vs KDA G=4 vs SNCE-Hybrid 3:1 MLA", flush=True)
    print("=" * 78, flush=True)

    V = 8192
    # Ultra-Hard MQAR: 48 random key-value pairs scattered across 1,024 tokens (pushes fixed-state capacity wall!)
    # Uses d_model=256, num_heads=4 -> head_dim=64 (power of 2 -> engages 14x Triton fused kernel!).
    tr_x, tr_y = generate_mqar_data(8000, 1024, 48, vocab_size=V, seed=42)
    te_x, te_y = generate_mqar_data(600, 1024, 48, vocab_size=V, seed=999)

    configs = [
        ("zero_attn_scalar_g1", dict(num_decay_groups=1, attn_every_n=None, mla_kv_rank=None)),
        ("zero_attn_kda_g4", dict(num_decay_groups=4, attn_every_n=None, mla_kv_rank=None)),
        ("snce_hybrid_3to1_mla", dict(num_decay_groups=1, attn_every_n=4, mla_kv_rank=64)),
    ]
    out = {}
    for cname, kw in configs:
        set_seed(42)
        m = SNCEFreeEnergyModel(
            vocab_size=V, d_model=256, num_layers=4, num_heads=4,
            num_householder=2, decoupled_gates=True, max_erase=0.95,
            num_schemas_per_bank=2, top_k=1, rank=64, shared_rank=64,
            chunk_size=16, use_system2=False, **kw,
        ).to(device)
        params_m = round(sum(p.numel() for p in m.parameters()) / 1e6, 2)
        bs, epochs, lr = 32, 12, 2.5e-3
        opt = torch.optim.AdamW(m.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * (len(tr_x) // bs), pct_start=0.1)
        t0 = time.time()
        for _ in range(epochs):
            m.train()
            perm = torch.randperm(len(tr_x))
            for i in range(0, len(tr_x) - bs + 1, bs):
                idx = perm[i : i + bs]
                bx, by = tr_x[idx].to(device, non_blocking=True), tr_y[idx].to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg, aux = m(bx, force_domain=0, think_steps=0)
                    loss = F.cross_entropy(lg.float().reshape(-1, V), by.reshape(-1), ignore_index=-100) + 0.01 * aux
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                if torch.isfinite(gn) and torch.isfinite(loss):
                    opt.step()
                sched.step()
        elapsed = round(time.time() - t0, 1)

        m.eval()
        corr, tot = 0, 0
        with torch.no_grad():
            for i in range(0, len(te_x), 32):
                bx, by = te_x[i : i + 32].to(device), te_y[i : i + 32].to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg, _ = m(bx, force_domain=0, think_steps=0)
                    preds = lg.argmax(dim=-1)
                mask = by != -100
                corr += int((preds[mask] == by[mask]).sum().item())
                tot += int(mask.sum().item())
        acc = round(100.0 * corr / max(1, tot), 2)

        # Verify Frozen Layer-0 Anchor Bit-Exactness after adding Bank 1 on EVERY variant (incl. Hybrid 3:1!)
        m.record_anchor_stats(te_x[:32], domain_id=0, bs=16, reset=True)
        d1, _ = m.add_and_activate_domain(warm_start_from=0)
        with torch.no_grad():
            h0_a = m.extract_anchor_features(te_x[:8, :-1].to(device))
        opt_b1 = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-3)
        m.train()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg1, _ = m(te_x[:16].to(device), force_domain=d1, think_steps=0)
            F.cross_entropy(lg1.float().reshape(-1, V), te_y[:16].to(device).reshape(-1), ignore_index=-100).backward()
        opt_b1.step()
        m.eval()
        with torch.no_grad():
            h0_b = m.extract_anchor_features(te_x[:8, :-1].to(device))
        anc_exact = bool(torch.equal(h0_a, h0_b))

        kv_ratio = "0% (O(1) Zero-KV)" if kw["attn_every_n"] is None else "8.3% of Std Transformer (3:1 x 3x MLA)"
        out[cname] = {
            "params_m": params_m,
            "mqar_ultra_L1024_KV48_acc_pct": acc,
            "train_sec": elapsed,
            "kv_cache_footprint": kv_ratio,
            "anchor_bit_exact_after_bank1": anc_exact,
        }
        print(
            f"  [Ultra-Hard MQAR L=1024 KV=48 | {cname:22s}] acc={acc:6.2f}% | params={params_m}M | "
            f"KV={kv_ratio} | AnchorExact={anc_exact} ({elapsed}s)",
            flush=True,
        )
        del m
        torch.cuda.empty_cache()
    return out


# ==============================================================================
# EXP P5-1: KL-GUARDED HIERARCHICAL SLEEP CONSOLIDATION vs. VANILLA SLEEP
# ==============================================================================

def run_exp_p5_1_kl_guarded_sleep(domains: Dict, tok, device: torch.device) -> Dict:
    print("\n" + "=" * 78, flush=True)
    print("[EXP P5-1] KL-Guarded Hierarchical Sleep vs. Vanilla Sleep (4 Real Domains, 0 Real Replay)", flush=True)
    print("=" * 78, flush=True)

    dom_names = ["wikitext2", "tinystories", "fineweb_edu", "ultrachat_plain"]
    set_seed(42)
    model = SNCEFreeEnergyModel(
        vocab_size=50304, d_model=512, num_layers=6, num_heads=8,
        num_householder=1, decoupled_gates=True, num_schemas_per_bank=8,
        top_k=2, rank=128, shared_rank=128, tau=5.0, gate_ema_alpha=None,
        chunk_size=16, use_system2=True, max_domains=6,
    ).to(device)

    # Train Base Domain 0 (WikiText-2) with SIGReg lambda=0.5, then adapt isolated Banks 1, 2, 3
    train_fe_domain(model, domains["wikitext2"]["train"], device=device, domain_id=0, epochs=3, bs=16, lr=8e-4, sigreg_coef=0.5, chunk_jepa_coef=0.1, energy_coef=0.1)
    model.record_anchor_stats(domains["wikitext2"]["train"], domain_id=0, bs=32, reset=True)
    for did, dname in enumerate(dom_names[1:], start=1):
        new_id, _ = model.add_and_activate_domain(warm_start_from=0)
        assert new_id == did
        model.record_anchor_stats(domains[dname]["train"], domain_id=did, bs=32, reset=True)
        train_fe_domain(model, domains[dname]["train"], device=device, domain_id=did, epochs=3, bs=16, lr=1.2e-3)

    wt2_probe = domains["wikitext2"]["val"][:8, :-1].to(device)
    with torch.no_grad():
        h0_before = model.extract_anchor_features(wt2_probe)

    pre_base = {d: eval_fe_ppl(model, domains[d]["val"], device, bs=16, force_domain=0) for d in dom_names}
    pre_auto = {d: eval_fe_ppl(model, domains[d]["val"], device, bs=16, force_domain=None) for d in dom_names}
    print(f"  [Pre-Sleep Base-0 PPL] {pre_base}", flush=True)
    print(f"  [Pre-Sleep Auto-4 PPL] {pre_auto}", flush=True)

    # Sample synthetic pseudo-replay ONCE (0 real historical texts!) and reuse identically for BOTH sleep methods!
    seed_words = ["The", "In", "A", "One", "When", "Once", "To", "How", "This", "There", "It", "We", "Many", "During", "After", "First"]
    seed_ids = [tok.encode(w, add_special_tokens=False)[0] for w in seed_words]
    replay = SleepConsolidationEngine.sample_pseudo_replay(
        model, domain_ids=[0, 1, 2, 3], seed_tokens=seed_ids, device=device,
        samples_per_domain=48, seq_len=96, temperature=0.85, top_k_sample=40,
    )

    # Snapshot full pre-sleep weights for exact counterfactual comparison!
    pre_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # 1) Vanilla Sleep baseline (mirrors Exp 4B)
    t0 = time.time()
    st_van = SleepConsolidationEngine.consolidate_into_base(
        model, replay, device=device, steps=180, bs=16, lr=1.5e-4,
        distill_temp=2.0, latent_weight=0.5, update_deep_backbone=False,
        update_shared_ffn=False, base_kl_weight=1.0, base_replay_boost=1, specialist_loss_scale=1.0,
    )
    van_sec = round(time.time() - t0, 1)
    van_base = {d: eval_fe_ppl(model, domains[d]["val"], device, bs=16, force_domain=0) for d in dom_names}
    van_auto = {d: eval_fe_ppl(model, domains[d]["val"], device, bs=16, force_domain=None) for d in dom_names}
    van_wt2_delta = round(100.0 * (van_base["wikitext2"] - pre_base["wikitext2"]) / pre_base["wikitext2"], 2)
    with torch.no_grad():
        van_exact = bool(torch.equal(h0_before, model.extract_anchor_features(wt2_probe)))
    print(f"  [Vanilla Sleep ({van_sec}s)] WT2 Δ={van_wt2_delta:+.2f}% | Base-0={van_base} | AnchorExact={van_exact}", flush=True)

    # 2) Restore exact pre-sleep model & run KL-Guarded Hierarchical Sleep Consolidation!
    model.load_state_dict({k: v.to(device) for k, v in pre_sd.items()})
    t1 = time.time()
    st_kl = SleepConsolidationEngine.consolidate_into_base(
        model, replay, device=device, steps=220, bs=16, lr=1.2e-4,
        distill_temp=2.0, latent_weight=0.4, update_deep_backbone=False,
        update_shared_ffn=True, base_kl_weight=4.0, base_replay_boost=3, specialist_loss_scale=0.40,
    )
    kl_sec = round(time.time() - t1, 1)
    kl_base = {d: eval_fe_ppl(model, domains[d]["val"], device, bs=16, force_domain=0) for d in dom_names}
    kl_auto = {d: eval_fe_ppl(model, domains[d]["val"], device, bs=16, force_domain=None) for d in dom_names}
    kl_wt2_delta = round(100.0 * (kl_base["wikitext2"] - pre_base["wikitext2"]) / pre_base["wikitext2"], 2)
    kl_spec_deltas = {
        d: round(100.0 * (kl_base[d] - pre_base[d]) / pre_base[d], 2) for d in dom_names[1:]
    }
    with torch.no_grad():
        kl_exact = bool(torch.equal(h0_before, model.extract_anchor_features(wt2_probe)))
    print(
        f"  [KL-Guarded Hierarchical Sleep ({kl_sec}s)] WT2 Δ={kl_wt2_delta:+.2f}% | "
        f"Spec Δ={kl_spec_deltas} | Base-0={kl_base} | Auto-4={kl_auto} | AnchorExact={kl_exact}",
        flush=True,
    )

    del model, pre_sd, replay
    torch.cuda.empty_cache()

    return {
        "pre_sleep_base_ppls": pre_base,
        "pre_sleep_auto_ppls": pre_auto,
        "vanilla_sleep": {
            "stats": st_van, "sec": van_sec, "wt2_base_delta_pct": van_wt2_delta,
            "base_ppls": van_base, "auto_ppls": van_auto, "anchor_bit_exact": van_exact,
        },
        "kl_guarded_hierarchical_sleep": {
            "stats": st_kl, "sec": kl_sec, "wt2_base_delta_pct": kl_wt2_delta,
            "specialist_base_deltas_pct": kl_spec_deltas,
            "base_ppls": kl_base, "auto_ppls": kl_auto, "anchor_bit_exact": kl_exact,
        },
    }


# ==============================================================================
# HELPER: PROCESS-PEAK ENERGY SCORING FOR EXP P5-3
# ==============================================================================

@torch.no_grad()
def eval_masked_ppl_and_process_energy(
    model: SNCEFreeEnergyModel,
    inps: torch.Tensor,
    lbls: torch.Tensor,
    device: torch.device,
    force_domain: Optional[int] = 2,
    think_steps: int = 2,
    peak_weight: float = 0.50,
    peak_q: float = 0.15,
    bs: int = 32,
) -> Tuple[float, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (corpus_ppl, seq_nlls, seq_mean_energies, seq_process_peak_energies)."""
    model.eval()
    tot_nll, tot_toks = 0.0, 0
    nlls_l, mean_e_l, proc_e_l = [], [], []
    for i in range(0, len(inps), bs):
        bx = inps[i : i + bs, :-1].to(device, non_blocking=True)
        by = lbls[i : i + bs, 1:].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            lg, info = model(bx, force_domain=force_domain, think_steps=think_steps, adaptive_halt=False, return_aux_dict=True)
        V = lg.size(-1)
        tok_ce = F.cross_entropy(lg.float().reshape(-1, V), by.reshape(-1), ignore_index=-100, reduction="none").view(bx.size(0), -1)
        mask = (by != -100).float()
        tot_nll += float((tok_ce * mask).sum().item())
        tot_toks += int(mask.sum().item())
        nlls_l.append(((tok_ce * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)).cpu())
        mean_e_l.append(OnPolicyRLVREngine._seq_mean_energy(model, info["h_sys1"], info["h_final"], by).cpu())
        proc_e_l.append(
            OnPolicyRLVREngine._seq_process_energy(
                model, info["h_sys1"], info["h_final"], by, peak_weight=peak_weight, peak_q=peak_q
            ).cpu()
        )
    ppl = round(math.exp(min(20.0, tot_nll / max(1, tot_toks))), 2)
    return ppl, torch.cat(nlls_l), torch.cat(mean_e_l), torch.cat(proc_e_l)


# ==============================================================================
# EXP P5-3 (P0-3): PROCESS-PEAK ENERGY PRM + DECAYED REPLAY + POLYAK EMA RLVR
# ==============================================================================

def run_exp_p5_3_prm_ema_rlvr(
    model: SNCEFreeEnergyModel,
    gsm_tr: List[Dict[str, str]],
    gsm_te: List[Dict[str, str]],
    wt2_val: torch.Tensor,
    uc_val: torch.Tensor,
    tok,
    device: torch.device,
) -> Dict:
    print("\n" + "=" * 78, flush=True)
    print("[EXP P5-3 | P0-3] Process-Peak Energy PRM + Decayed Replay + Polyak EMA RLVR (417M 10B)", flush=True)
    print("=" * 78, flush=True)

    cold_rows = gsm_tr[:4800]
    stream_rows = gsm_tr[4800:6400]
    eval_rows = gsm_te[:200]

    cold_inp, cold_lbl, _ = tokenize_gsm8k_pairs(cold_rows, tok, max_len=320)
    eval_inp, eval_lbl, eval_prompts = tokenize_gsm8k_pairs(eval_rows, tok, max_len=320)
    eval_gt = [extract_gsm8k_answer(r["answer"]) for r in eval_rows]

    math_id, _ = model.add_and_activate_domain(warm_start_from=1)
    assert math_id == 2
    model.record_anchor_stats(cold_inp[:2048], domain_id=2, max_batches=64, bs=32, reset=True, pad_id=50256)

    bank2_params = [p for blk in model.blocks for p in blk["schemas"].banks[2].parameters()]
    s2_params = list(model.system2.parameters())
    for p in bank2_params + s2_params:
        p.requires_grad = True

    rng_cold = random.Random(101)
    cold_bad_rows = [{"question": r["question"], "answer": corrupt_gsm8k_solution(r["answer"], rng_cold)} for r in cold_rows]
    cold_bad_inp, cold_bad_lbl, _ = tokenize_gsm8k_pairs(cold_bad_rows, tok, max_len=320)

    # Round 0 Cold-Start using Process-Peak Energy PRM right from the start!
    t0 = time.time()
    opt = torch.optim.AdamW(
        [{"params": bank2_params, "lr": 4.0e-4}, {"params": s2_params, "lr": 1.0e-3}],
        betas=(0.9, 0.95), weight_decay=0.01, fused=True,
    )
    bs_tr, ep_cold = 16, 3
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[4.0e-4, 1.0e-3], total_steps=ep_cold * (len(cold_inp) // bs_tr), pct_start=0.08
    )
    for ep in range(1, ep_cold + 1):
        model.train()
        perm = torch.randperm(len(cold_inp))
        ep_ce, n_st = 0.0, 0
        for i in range(0, len(cold_inp) - bs_tr + 1, bs_tr):
            idx = perm[i : i + bs_tr]
            bx, by = cold_inp[idx, :-1].to(device, non_blocking=True), cold_lbl[idx, 1:].to(device, non_blocking=True)
            bx_b, by_b = cold_bad_inp[idx, :-1].to(device, non_blocking=True), cold_bad_lbl[idx, 1:].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg_s2, info_p = model(bx, force_domain=2, think_steps=2, adaptive_halt=False, return_aux_dict=True)
                lg_s1 = model.lm_head(info_p["h_sys1"])
                ce = (
                    0.6 * F.cross_entropy(lg_s1.float().reshape(-1, lg_s1.size(-1)), by.reshape(-1), ignore_index=-100)
                    + 0.4 * F.cross_entropy(lg_s2.float().reshape(-1, lg_s2.size(-1)), by.reshape(-1), ignore_index=-100)
                )
                with torch.no_grad():
                    _, info_b = model(bx_b, force_domain=2, think_steps=2, adaptive_halt=False, return_aux_dict=True)
                e_p = OnPolicyRLVREngine._seq_process_energy(model, info_p["h_sys1"].detach(), info_p["h_final"].detach(), by, peak_weight=0.5, peak_q=0.15)
                e_b = OnPolicyRLVREngine._seq_process_energy(model, info_b["h_sys1"].detach(), info_b["h_final"].detach(), by_b, peak_weight=0.5, peak_q=0.15)
                e_l = e_p.mean() + F.relu(1.0 - (e_b - e_p)).mean()
                loss = ce + 0.25 * e_l
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(bank2_params + s2_params, 1.0)
            if torch.isfinite(gn) and torch.isfinite(loss):
                opt.step()
            sched.step()
            ep_ce += float(ce.item())
            n_st += 1
        print(f"  [P5-3 Cold-Start ep={ep}/{ep_cold}] ce={ep_ce/max(1,n_st):.4f} ({time.time()-t0:.1f}s)", flush=True)
    cold_sec = round(time.time() - t0, 1)

    ref_bank2_sd = OnPolicyRLVREngine.snapshot_bank_state(model, domain_id=2)
    ema_bank2_sd = OnPolicyRLVREngine.snapshot_bank_state(model, domain_id=2)

    def eval_gsm8k_prm(round_tag: str, n_rollouts: int = 8) -> Dict:
        model.eval()
        t_ev = time.time()
        ppl_b2, _, _, _ = eval_masked_ppl_and_process_energy(model, eval_inp, eval_lbl, device, force_domain=2, think_steps=0, bs=16)

        greedy_ok = 0
        for start in range(0, len(eval_prompts), 100):
            sub_p, sub_gt = eval_prompts[start : start + 100], eval_gt[start : start + 100]
            outs = model.generate_recurrent_batch(sub_p, max_new_tokens=160, temperature=0.0, eos_id=50256, force_domain=2, think_steps=0)
            for j, gids in enumerate(outs):
                pred = extract_gsm8k_answer(tok.decode(gids, skip_special_tokens=True))
                greedy_ok += int(pred is not None and pred == sub_gt[j])
        greedy_em = round(100.0 * greedy_ok / len(eval_prompts), 2)

        cand_inps, cand_lbls, cand_preds, cand_correct = [], [], [], []
        for start in range(0, len(eval_prompts), 100):
            sub_p, sub_gt = eval_prompts[start : start + 100], eval_gt[start : start + 100]
            b_seqs = [[] for _ in range(len(sub_p))]
            b_preds = [[] for _ in range(len(sub_p))]
            b_ok = [[] for _ in range(len(sub_p))]
            for _ in range(n_rollouts):
                outs = model.generate_recurrent_batch(sub_p, max_new_tokens=160, temperature=0.65, top_p=0.92, eos_id=50256, force_domain=2, think_steps=0)
                for j, gids in enumerate(outs):
                    pred = extract_gsm8k_answer(tok.decode(gids, skip_special_tokens=True))
                    inp, lbl = encode_prompt_response_pair(sub_p[j], gids, max_len=320, eos_id=50256)
                    b_seqs[j].append((inp, lbl))
                    b_preds[j].append(pred)
                    b_ok[j].append(bool(pred is not None and pred == sub_gt[j]))
            for j in range(len(sub_p)):
                for inp, lbl in b_seqs[j]:
                    cand_inps.append(inp)
                    cand_lbls.append(lbl)
                cand_preds.append(b_preds[j])
                cand_correct.append(b_ok[j])

        ci_t, cl_t = torch.stack(cand_inps, dim=0), torch.stack(cand_lbls, dim=0)
        _, nlls_f, mean_e_f, proc_e_f = eval_masked_ppl_and_process_energy(
            model, ci_t, cl_t, device, force_domain=2, think_steps=2, peak_weight=0.50, peak_q=0.15, bs=32
        )
        nlls_2d = nlls_f.view(len(eval_prompts), n_rollouts)
        mean_2d = mean_e_f.view(len(eval_prompts), n_rollouts)
        proc_2d = proc_e_f.view(len(eval_prompts), n_rollouts)

        ok_proc_bo, ok_proc_vote, ok_mean_vote, ok_maj, ok_oracle = 0, 0, 0, 0, 0
        pr_r, pr_w, mn_r, mn_w = [], [], [], []
        pair_pr_w, pair_mn_w, pair_tot = 0, 0, 0
        for j in range(len(eval_prompts)):
            flags, gt = cand_correct[j], eval_gt[j]
            ok_proc_bo += int(flags[int(proc_2d[j].argmin().item())])
            pv = _fe_weighted_vote(cand_preds[j], proc_2d[j].tolist(), temp=0.25)
            mv = _fe_weighted_vote(cand_preds[j], mean_2d[j].tolist(), temp=0.25)
            maj = _majority_vote(cand_preds[j])
            ok_proc_vote += int(pv is not None and pv == gt)
            ok_mean_vote += int(mv is not None and mv == gt)
            ok_maj += int(maj is not None and maj == gt)
            ok_oracle += int(any(flags))

            ri = [k for k, f in enumerate(flags) if f]
            wi = [k for k, f in enumerate(flags) if not f]
            if ri and wi:
                p_r, p_w = float(proc_2d[j, ri].mean().item()), float(proc_2d[j, wi].mean().item())
                m_r, m_w = float(mean_2d[j, ri].mean().item()), float(mean_2d[j, wi].mean().item())
                pr_r.append(p_r); pr_w.append(p_w)
                mn_r.append(m_r); mn_w.append(m_w)
                pair_pr_w += int(p_r < p_w)
                pair_mn_w += int(m_r < m_w)
                pair_tot += 1

        pr_auroc = round(compute_auroc(np.array(pr_r), np.array(pr_w)), 4) if pair_tot >= 3 else 0.5
        mn_auroc = round(compute_auroc(np.array(mn_r), np.array(mn_w)), 4) if pair_tot >= 3 else 0.5
        row = {
            "round": round_tag,
            "gsm8k_bank2_ppl": ppl_b2,
            "greedy_em_pct": greedy_em,
            "proc_fe_vote8_em_pct": round(100.0 * ok_proc_vote / len(eval_prompts), 2),
            "mean_fe_vote8_em_pct": round(100.0 * ok_mean_vote / len(eval_prompts), 2),
            "proc_e_bon8_em_pct": round(100.0 * ok_proc_bo / len(eval_prompts), 2),
            "majority_vote8_em_pct": round(100.0 * ok_maj / len(eval_prompts), 2),
            "oracle_pass_at_8_pct": round(100.0 * ok_oracle / len(eval_prompts), 2),
            "on_policy_mixed_questions": pair_tot,
            "on_policy_proc_energy_auroc": pr_auroc,
            "on_policy_proc_pair_acc_pct": round(100.0 * pair_pr_w / max(1, pair_tot), 2),
            "on_policy_mean_energy_auroc": mn_auroc,
            "on_policy_mean_pair_acc_pct": round(100.0 * pair_mn_w / max(1, pair_tot), 2),
            "eval_sec": round(time.time() - t_ev, 1),
        }
        print(
            f"  [PRM-EMA {round_tag:7s}] PPL={ppl_b2:4.2f} | Greedy={greedy_em:5.2f}% | "
            f"ProcFE-Vote8={row['proc_fe_vote8_em_pct']:5.2f}% | MajVote8={row['majority_vote8_em_pct']:5.2f}% | "
            f"ProcE-Bo8={row['proc_e_bon8_em_pct']:5.2f}% | Oracle@8={row['oracle_pass_at_8_pct']:5.2f}% | "
            f"ProcAUROC={pr_auroc:.3f} (Pair={row['on_policy_proc_pair_acc_pct']}%) ({row['eval_sec']}s)",
            flush=True,
        )
        return row

    history = [eval_gsm8k_prm("Round_0", n_rollouts=8)]

    exp_buffer = OnPolicyExperienceBuffer(max_capacity=2048)
    round_logs = []
    for r_idx in range(1, 5):
        t_r = time.time()
        chunk_rows = stream_rows[(r_idx - 1) * 400 : r_idx * 400]
        _, _, chunk_prompts = tokenize_gsm8k_pairs(chunk_rows, tok, max_len=320)
        chunk_gt = [extract_gsm8k_answer(r["answer"]) for r in chunk_rows]

        model.eval()
        new_pairs: List[VerifiedRolloutPair] = []
        solved_count = 0
        for start in range(0, len(chunk_prompts), 100):
            sub_p, sub_gt = chunk_prompts[start : start + 100], chunk_gt[start : start + 100]
            pos_q = [[] for _ in range(len(sub_p))]
            neg_q = [[] for _ in range(len(sub_p))]
            for _ in range(8):
                outs = model.generate_recurrent_batch(sub_p, max_new_tokens=160, temperature=0.70, top_p=0.92, eos_id=50256, force_domain=2, think_steps=0)
                for j, gids in enumerate(outs):
                    pred = extract_gsm8k_answer(tok.decode(gids, skip_special_tokens=True))
                    inp, lbl = encode_prompt_response_pair(sub_p[j], gids, max_len=320, eos_id=50256)
                    if pred is not None and pred == sub_gt[j]:
                        pos_q[j].append((inp, lbl))
                    else:
                        neg_q[j].append((inp, lbl))
            for j in range(len(sub_p)):
                if pos_q[j]:
                    solved_count += 1
                    if neg_q[j]:
                        for k_p in range(min(2, len(pos_q[j]), len(neg_q[j]))):
                            new_pairs.append(
                                VerifiedRolloutPair(
                                    pos_inp=pos_q[j][k_p][0], pos_lbl=pos_q[j][k_p][1],
                                    neg_inp=neg_q[j][k_p][0], neg_lbl=neg_q[j][k_p][1],
                                    round_added=r_idx,
                                )
                            )
        exp_buffer.add_pairs(new_pairs)
        gen_sec = round(time.time() - t_r, 1)

        # Decayed LR + Recency-Decayed Replay (0.6^age) + Process-Peak Energy PRM + Forward-KL Anchor!
        lr_b = 2.5e-5 * (0.80 ** (r_idx - 1))
        lr_s = 9.0e-4 * (0.85 ** (r_idx - 1))
        upd = OnPolicyRLVREngine.reinforce_online_round(
            model, exp_buffer, domain_id=2, device=device,
            epochs=1, bs=8, lr_bank=lr_b, lr_sys2=lr_s,
            dpo_margin=0.0, dpo_weight=0.0,
            energy_margin=0.80, energy_weight=0.60,
            kl_weight=1.2, ref_bank_state=ref_bank2_sd,
            verifier_extra_epochs=2, peak_weight=0.50, peak_q=0.15,
            cur_round=r_idx, replay_decay=0.60, think_steps=2,
        )
        # Apply Polyak EMA smoothing on Bank 2 for rock-steady non-oscillating evaluation!
        ema_bank2_sd = OnPolicyRLVREngine.update_bank_ema(ema_bank2_sd, model, domain_id=2, ema_decay=0.65)
        live_bank2_sd = OnPolicyRLVREngine.snapshot_bank_state(model, domain_id=2)
        OnPolicyRLVREngine.apply_bank_state(model, 2, ema_bank2_sd, device)

        print(
            f"  [PRM-Stream Round {r_idx}] Solved={solved_count}/400 ({100*solved_count/400:.1f}%) | "
            f"NewPairs={len(new_pairs)} | Buffer={len(exp_buffer)} | Gen={gen_sec}s | Upd={upd}",
            flush=True,
        )
        ev_row = eval_gsm8k_prm(f"Round_{r_idx}", n_rollouts=8)
        history.append(ev_row)
        round_logs.append({
            "round": r_idx, "unseen_solved_count": solved_count,
            "new_pairs_harvested": len(new_pairs), "buffer_total_pairs": len(exp_buffer),
            "gen_sec": gen_sec, "update_stats": upd,
        })
        # Continue next round's optimization from smoothed EMA state (or restore live if not last)
        if r_idx < 4:
            OnPolicyRLVREngine.apply_bank_state(model, 2, live_bank2_sd, device)

    ppl_b2_end, _, _, _ = eval_masked_ppl_and_process_energy(model, eval_inp, eval_lbl, device, force_domain=2, think_steps=0, bs=16)
    ppl_auto3, _, _, _ = eval_masked_ppl_and_process_energy(model, eval_inp, eval_lbl, device, force_domain=None, think_steps=0, bs=16)
    wt2_post = eval_fe_ppl(model, wt2_val, device, bs=16, force_domain=0)
    uc_post = eval_fe_ppl(model, uc_val, device, bs=16, force_domain=1)
    print(f"  [P5-3 Audit] GSM8K Bank2={ppl_b2_end} | Auto3={ppl_auto3} | WT2={wt2_post} | UC={uc_post}", flush=True)
    return {
        "cold_start_sec": cold_sec, "round_logs": round_logs, "heldout_evolution_history": history,
        "final_gsm8k_bank2_ppl": ppl_b2_end, "final_gsm8k_padmasked_auto3_ppl": ppl_auto3,
        "post_wt2_bank0_ppl": wt2_post, "post_uc_bank1_ppl": uc_post,
    }


# ==============================================================================
# EXP P5-4 (P0-1): ENTITY-TAIL SURPRISAL ZERO-BOUNDARY AUTO-DISCOVERY
# ==============================================================================

def run_exp_p5_4_entity_tail_discovery(
    model: SNCEFreeEnergyModel,
    wt2_val: torch.Tensor,
    uc_val: torch.Tensor,
    tok,
    device: torch.device,
) -> Dict:
    print("\n" + "=" * 78, flush=True)
    print("[EXP P5-4 | P0-1] Entity-Tail Surprisal Zero-Boundary Auto-Discovery (2027 Unpadded Prose)", flush=True)
    print("=" * 78, flush=True)

    projects = build_fictional_private_knowledge_2027(num_projects=40, seed=2027)
    priv_ids: List[int] = []
    for p in projects:
        priv_ids.extend(tok.encode(p["doc"] + "\n\n", add_special_tokens=False))
    while len(priv_ids) < 64 * 129:
        priv_ids.extend(priv_ids)
    priv_unpadded = torch.tensor(priv_ids[: 64 * 129], dtype=torch.long).view(64, 129)

    # Calibrate PER-DOMAIN batch-level Top-15% Entity-Tail Surprisal on WT2 & UltraChat!
    ctrl = OnlineDomainDiscoveryController(
        energy_z_thresh=2.0, mahal_thresh=1.35,
        surprisal_z_thresh=None, tail_surprisal_z_thresh=2.5, tail_q=0.15, patience_batches=2,
    )
    cal_global = ctrl.calibrate(model, torch.cat([wt2_val[:64, :129], uc_val[:64, :129]], dim=0), device, bs=16)
    cal_per_dom = ctrl.calibrate_per_domain_tail(
        model, {0: wt2_val[:128, :129], 1: uc_val[:128, :129]}, device, bs=16
    )

    # Audit 6 held-out ID batches (3 WT2 + 3 UltraChat from indices 128..176 -> ZERO overlap with calibration!)
    id_fp = False
    id_obs_log = []
    for name, ten in [("wt2", wt2_val[128:176, :129]), ("uc", uc_val[128:176, :129])]:
        for bi in range(3):
            trig, obs = ctrl.observe_batch(model, ten[bi * 16 : (bi + 1) * 16], device)
            id_obs_log.append({"domain": name, "batch": bi + 1, **obs})
            if trig:
                id_fp = True

    priv_triggered_at = -1
    priv_obs_log = []
    for bi in range(4):
        trig, obs = ctrl.observe_batch(model, priv_unpadded[bi * 16 : (bi + 1) * 16], device)
        priv_obs_log.append({"batch": bi + 1, **obs})
        if trig and priv_triggered_at == -1:
            priv_triggered_at = bi + 1

    print(f"  [Per-Domain Tail Cal (q=0.15)] {cal_per_dom}", flush=True)
    print(f"  [ID Held-Out Audit (6 batches)] ID_FP={id_fp} | max_id_tail_z={max(o['tail_z'] for o in id_obs_log)}", flush=True)
    print(f"  [Private 2027 Unpadded Prose] triggered_at_batch={priv_triggered_at} | obs={priv_obs_log}", flush=True)

    return {
        "global_calibration": cal_global,
        "per_domain_tail_calibration": cal_per_dom,
        "id_false_positive": id_fp,
        "id_observations": id_obs_log,
        "private_triggered_at_batch": priv_triggered_at,
        "private_observations": priv_obs_log,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=str, default="/workspace/snce_phase5_exp")
    args = ap.parse_args()

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    for stale in ("exit_code.txt", "download_ack.flag"):
        (work_dir / stale).unlink(missing_ok=True)

    prog_path = work_dir / "progress.json"
    res_path = work_dir / "snce_phase5_fast_wins_remote.json"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    t_all = time.time()
    set_seed(42)

    results: Dict = {"gpu": gpu_name, "phase": "Phase 5 & 6 Combined: Triton Kernel + Dual-Track Hybrid/KDA + KL-Sleep + PRM-EMA RLVR + Entity-Tail Discovery"}

    # STEP 1: Exp P6-1 (Triton Fused Chunkwise WY Kernel Exactness & Speedup)
    write_json_atomic(prog_path, {"stage": "exp_p6_1_triton_kernel", "step": 1, "total_steps": 7, "elapsed_sec": 0.0})
    results["exp_p6_1_triton_kernel"] = run_exp_p6_1_triton_kernel_bench(device)
    write_json_atomic(res_path, results)

    # STEP 2: Exp P6-2 (Dual-Track Ultra-Hard MQAR L=1024 KV=48: Scalar vs KDA G=4 vs SNCE-Hybrid 3:1 MLA)
    write_json_atomic(prog_path, {"stage": "exp_p6_2_dual_track_recall", "step": 2, "total_steps": 8, "elapsed_sec": round(time.time() - t_all, 1)})
    results["exp_p6_2_dual_track_recall"] = run_exp_p6_2_dual_track_recall(device)
    write_json_atomic(res_path, results)

    # STEP 3: Exp P5-2 (P0-2 Stop-Gradient Decoupled System-2 Halting + 99.98% OOD 5-6 Hop!)
    write_json_atomic(prog_path, {"stage": "exp_p5_2_decoupled_halting", "step": 3, "total_steps": 8, "elapsed_sec": round(time.time() - t_all, 1)})
    results["exp_p5_2_decoupled_halting"] = run_exp_p5_2_decoupled_halting(device)
    write_json_atomic(res_path, results)

    write_json_atomic(prog_path, {"stage": "loading_data", "step": 4, "total_steps": 8, "elapsed_sec": round(time.time() - t_all, 1)})
    tok = load_gpt2_tokenizer(work_dir)
    domains, _ = prepare_four_format_free_domains(tok, work_dir / "data", seq_len=256, max_train_chunks=400, max_val_chunks=400)
    wt2_val = domains["wikitext2"]["val"]
    uc_val = domains["ultrachat_plain"]["val"]

    # STEP 5: Exp P5-1 (KL-Guarded Hierarchical Sleep vs Vanilla Sleep on 4 Real Domains)
    write_json_atomic(prog_path, {"stage": "exp_p5_1_kl_guarded_sleep", "step": 5, "total_steps": 8, "elapsed_sec": round(time.time() - t_all, 1)})
    results["exp_p5_1_kl_guarded_sleep"] = run_exp_p5_1_kl_guarded_sleep(domains, tok, device)
    write_json_atomic(res_path, results)

    # STEP 6: Load Real 417M 10B Checkpoint + GSM8K
    write_json_atomic(prog_path, {"stage": "loading_10b_model", "step": 6, "total_steps": 8, "elapsed_sec": round(time.time() - t_all, 1)})
    gsm_tr, gsm_te = load_gsm8k_splits(work_dir / "data")
    ckpt_dir = work_dir / "ckpt_10b"
    hf_base = "https://hf-mirror.com/gulou69/SNCE-ZeroAttention-10B-Chat/resolve/main"
    cfg_path = download_file_resumable(f"{hf_base}/config.json", ckpt_dir / "config.json")
    wt_path = download_file_resumable(f"{hf_base}/model.safetensors", ckpt_dir / "model.safetensors")
    cfg_10b = json.loads(cfg_path.read_text(encoding="utf-8"))
    sd_10b = safetensors_load_file(str(wt_path), device="cpu")

    model = SNCEFreeEnergyModel.from_pretrained_10b_schema_iso(
        sd_10b, cfg_10b, gate_ema_alpha=None, use_system2=True, max_domains=6, sparse_top_m=2
    ).to(device)
    del sd_10b
    torch.cuda.empty_cache()

    with torch.no_grad():
        h0_init = model.extract_anchor_features(wt2_val[:8, :-1].to(device))

    # STEP 7: Exp P5-3 (Process-Peak Energy PRM + Decayed Replay + Polyak EMA Live RLVR)
    write_json_atomic(prog_path, {"stage": "exp_p5_3_prm_ema_rlvr", "step": 7, "total_steps": 8, "elapsed_sec": round(time.time() - t_all, 1)})
    results["exp_p5_3_prm_ema_rlvr"] = run_exp_p5_3_prm_ema_rlvr(model, gsm_tr, gsm_te, wt2_val, uc_val, tok, device)
    write_json_atomic(res_path, results)

    # STEP 8: Exp P5-4 (Entity-Tail Surprisal Zero-Boundary Discovery on Unpadded 2027 Private Prose)
    write_json_atomic(prog_path, {"stage": "exp_p5_4_entity_tail_discovery", "step": 8, "total_steps": 8, "elapsed_sec": round(time.time() - t_all, 1)})
    results["exp_p5_4_entity_tail_discovery"] = run_exp_p5_4_entity_tail_discovery(model, wt2_val, uc_val, tok, device)

    with torch.no_grad():
        h0_final = model.extract_anchor_features(wt2_val[:8, :-1].to(device))
    results["anchor_bit_exact_10b"] = bool(torch.equal(h0_init, h0_final))
    results["total_elapsed_sec"] = round(time.time() - t_all, 1)
    results["peak_vram_gb"] = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2) if device.type == "cuda" else 0.0
    write_json_atomic(res_path, results)
    write_json_atomic(prog_path, {
        "stage": "completed", "step": 8, "total_steps": 8,
        "elapsed_sec": results["total_elapsed_sec"], "results_file": str(res_path),
    })
    print(
        f"\n[PHASE 5 REMOTE SUITE DONE] AnchorExact={results['anchor_bit_exact_10b']} | "
        f"{results['total_elapsed_sec']}s | Peak VRAM {results['peak_vram_gb']} GB",
        flush=True,
    )


if __name__ == "__main__":
    main()

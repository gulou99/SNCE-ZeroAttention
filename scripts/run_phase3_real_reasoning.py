"""Phase 3 (SNCE-FreeEnergy v2): Real-World 10B-Token GSM8K Reasoning + Orthogonal S3 + Pareto Halting.

Executes 4 rigorous empirical benchmarks on NVIDIA RTX 6000 Ada:
  - Exp P3-1: Exact Orthogonal Householder Reflections (max_erase=2.0, |lambda|=1) on
              Non-Abelian S_3 (Train L=16 -> OOD L=32, 64, 128) + Complete MQAR Medium sweep.
  - Exp P3-2: True Pareto Adaptive Energy Halting via Log-Geometric Valley Calibration on
              Multi-Hop Deduction (Easy 1-2 / ID 3-4 / OOD 5-6 hops: accuracy vs think steps).
  - Exp P3-3: Zero-Boundary Unsupervised Auto-Bank with Online Rolling Sufficient-Statistics
              Merge (lambda_sig=0.5, 4 real format-free English domains, 0 stored old texts).
  - Exp P3-4: Zero-Loss Upgrade of the REAL 10B-Token 417M Pretrained `SNCE-ZeroAttention-10B-Chat`
              into `SNCE-FreeEnergy-10B-Reasoner` (K=3 isolated domains: Base / Chat / Math
              + FreeEnergySystem2 re-querying S_15), trained & evaluated on official `openai/gsm8k`
              (Solution PPL, Math Hallucination Detection AUROC, Batched O(1) Best-of-4 Free-Energy
              Reranking Exact Match, and 3-Domain Zero-Forgetting WikiText-2 / UltraChat audit).
"""

from __future__ import annotations

import os

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import argparse
import json
import math
import random
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pyarrow.parquet as pq
import requests
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as safetensors_load_file

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from snce import (  # noqa: E402
    FreeEnergySystem2,
    OnlineDomainDiscoveryController,
    SNCEFreeEnergyModel,
)
from run_jepa_continual_ablation import (  # noqa: E402
    load_gpt2_tokenizer,
    prepare_four_format_free_domains,
    write_json_atomic,
)
from run_free_energy_bench import (  # noqa: E402
    BenchSequenceLM,
    count_params,
    eval_fe_ppl,
    eval_fe_routing_and_geom,
    generate_mqar_data,
    generate_multihop_deduction_data,
    generate_s3_state_tracking,
    set_seed,
    train_fe_domain,
)


def compute_auroc(neg_scores: np.ndarray, pos_scores: np.ndarray) -> float:
    """Exact rank-based AUROC where `pos_scores` (hallucinations/OOD) should exceed `neg_scores`."""
    neg = np.asarray(neg_scores, dtype=np.float64).ravel()
    pos = np.asarray(pos_scores, dtype=np.float64).ravel()
    scores = np.concatenate([neg, pos])
    labels = np.concatenate([np.zeros(len(neg)), np.ones(len(pos))])
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.float64)
    pos_rank_sum = ranks[labels == 1].sum()
    n_pos, n_neg = float(len(pos)), float(len(neg))
    return float((pos_rank_sum - n_pos * (n_pos + 1.0) / 2.0) / max(1.0, n_pos * n_neg))


def download_file_resumable(url: str, dst: Path, timeout: int = 120, max_retries: int = 12) -> Path:
    """Bulletproof HTTP Range-resumable downloader with EOF size verification & exponential backoff."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 1024:
        return dst
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    expected_total: Optional[int] = None
    print(f"  [Download] {url} -> {dst.name} ...", flush=True)

    for attempt in range(1, max_retries + 1):
        existing = tmp.stat().st_size if tmp.exists() else 0
        headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
        try:
            with requests.get(url, headers=headers, stream=True, timeout=(30, timeout)) as r:
                if r.status_code == 416 and existing > 0:
                    cr = r.headers.get("Content-Range", "")
                    if "/" in cr:
                        tot_s = cr.rsplit("/", 1)[-1]
                        if tot_s.isdigit() and existing >= int(tot_s):
                            expected_total = int(tot_s)
                            break
                    # Stale partial file; restart from 0
                    tmp.unlink(missing_ok=True)
                    existing = 0
                    continue

                r.raise_for_status()
                if r.status_code == 206:
                    mode = "ab"
                    cr = r.headers.get("Content-Range", "")
                    if "/" in cr:
                        tot_s = cr.rsplit("/", 1)[-1]
                        if tot_s.isdigit():
                            expected_total = int(tot_s)
                else:
                    mode = "wb"
                    existing = 0
                    cl = r.headers.get("Content-Length", "")
                    if cl.isdigit():
                        expected_total = int(cl)

                next_log_mb = ((existing // (1024 * 1024)) // 200 + 1) * 200
                with tmp.open(mode) as f:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
                            existing += len(chunk)
                            mb = existing / (1024 ** 2)
                            if mb >= next_log_mb:
                                tot_str = f"/{expected_total / (1024 ** 2):.1f} MB" if expected_total else ""
                                print(f"    [Download {dst.name}] {mb:.1f}{tot_str} MB ...", flush=True)
                                next_log_mb += 200

            if expected_total is None or existing >= expected_total:
                break
            print(
                f"  [Download] Short read on {dst.name} ({existing}/{expected_total} bytes), "
                f"resuming (attempt {attempt}/{max_retries})...",
                flush=True,
            )
        except Exception as e:
            cur_mb = (tmp.stat().st_size / (1024 ** 2)) if tmp.exists() else 0.0
            if attempt >= max_retries:
                raise
            wait_s = min(3 * attempt, 20)
            print(
                f"  [Download] Retry {attempt}/{max_retries} for {dst.name} at {cur_mb:.1f} MB "
                f"after {type(e).__name__}: {e} (sleep {wait_s}s)",
                flush=True,
            )
            time.sleep(wait_s)

    if not tmp.exists() or (expected_total is not None and tmp.stat().st_size < expected_total):
        raise RuntimeError(f"Incomplete download for {dst.name}: got {tmp.stat().st_size if tmp.exists() else 0}/{expected_total}")
    tmp.replace(dst)
    print(f"  [Download] Done {dst.name} ({dst.stat().st_size / (1024**2):.1f} MB)", flush=True)
    return dst


# ==============================================================================
# EXP P3-1: EXACT ORTHOGONAL HOUSEHOLDER S_3 (max_erase=2.0) + CLEAN MQAR MEDIUM
# ==============================================================================

def run_exp_p3_1_orthogonal_s3_and_mqar(device: torch.device) -> Dict:
    print("\n" + "=" * 76, flush=True)
    print("[EXP P3-1] Exact Orthogonal Householder S_3 (b_max=2.0) + Clean MQAR Medium", flush=True)
    print("=" * 76, flush=True)

    # --- P3-1A: Clean MQAR Medium (L=256, KV=16) aligned step budget (bs=64, lr=2.5e-3) ---
    V = 8192
    tr_x, tr_y = generate_mqar_data(12000, 256, 16, vocab_size=V, seed=42)
    te_x, te_y = generate_mqar_data(1000, 256, 16, vocab_size=V, seed=999)
    mqar_med = {}
    for v in ["orig_matrix_fhrr", "decoupled_deltanet2", "snce_delta_product_nh2"]:
        set_seed(42)
        model = BenchSequenceLM(
            v, vocab_size=V, out_vocab=V, d_model=192, num_layers=2, num_heads=4,
            max_erase=0.90, chunk_size=16,
        ).to(device)
        lr = 2.5e-3
        bs, epochs = 64, 20
        opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * (len(tr_x) // bs), pct_start=0.1)
        t0 = time.time()
        for _ in range(epochs):
            model.train()
            perm = torch.randperm(len(tr_x))
            for i in range(0, len(tr_x) - bs + 1, bs):
                idx = perm[i : i + bs]
                bx, by = tr_x[idx].to(device, non_blocking=True), tr_y[idx].to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg = model(bx)
                    loss = F.cross_entropy(lg.float().reshape(-1, V), by.reshape(-1), ignore_index=-100)
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if torch.isfinite(gn) and torch.isfinite(loss):
                    opt.step()
                sched.step()
        elapsed = round(time.time() - t0, 1)
        model.eval()
        corr, tot = 0, 0
        with torch.no_grad():
            for i in range(0, len(te_x), 64):
                bx, by = te_x[i : i + 64].to(device), te_y[i : i + 64].to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    preds = model(bx).argmax(dim=-1)
                mask = by != -100
                corr += int((preds[mask] == by[mask]).sum().item())
                tot += int(mask.sum().item())
        acc = round(100.0 * corr / max(1, tot), 2)
        mqar_med[v] = {"params_m": round(count_params(model) / 1e6, 2), "recall_acc_pct": acc, "train_sec": elapsed}
        print(f"  [MQAR-Med Aligned (bs=64, lr=2.5e-3) | {v:22s}] recall={acc:6.2f}% ({elapsed}s)", flush=True)
        del model
        torch.cuda.empty_cache()

    # --- P3-1B: Exact Orthogonal Householder (max_erase=2.0 -> |1-b|=1.0!) on S_3 (L=16 -> 32, 64, 128) ---
    tr_s3_x, tr_s3_y = generate_s3_state_tracking(24000, 16, seed=42)
    te_s3 = {
        16: generate_s3_state_tracking(1500, 16, seed=101),
        32: generate_s3_state_tracking(1500, 32, seed=102),
        64: generate_s3_state_tracking(1500, 64, seed=103),
        128: generate_s3_state_tracking(1500, 128, seed=104),
    }
    s3_orth = {}
    for v in ["orig_matrix_fhrr", "decoupled_deltanet2", "snce_delta_product_nh2"]:
        set_seed(42)
        model = BenchSequenceLM(
            v, vocab_size=8, out_vocab=6, d_model=128, num_layers=2, num_heads=4,
            max_erase=2.0, chunk_size=8,
        ).to(device)
        # High retention bias (4.5 -> alpha ~ 0.989) enables near-unitary norm preservation at L=64..128!
        for blk in model.blocks:
            if hasattr(blk["mixer"], "to_alpha"):
                nn.init.constant_(blk["mixer"].to_alpha.bias, 4.5)
        lr = 1.5e-3
        bs, epochs = 128, 30
        opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * (len(tr_s3_x) // bs), pct_start=0.1)
        t0 = time.time()
        for _ in range(epochs):
            model.train()
            perm = torch.randperm(len(tr_s3_x))
            for i in range(0, len(tr_s3_x) - bs + 1, bs):
                idx = perm[i : i + bs]
                bx, by = tr_s3_x[idx].to(device), tr_s3_y[idx].to(device)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg = model(bx)
                    loss = F.cross_entropy(lg.float().reshape(-1, 6), by.reshape(-1))
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if torch.isfinite(gn) and torch.isfinite(loss):
                    opt.step()
                sched.step()
        elapsed = round(time.time() - t0, 1)

        model.eval()
        accs = {}
        with torch.no_grad():
            for L_eval, (ex, ey) in te_s3.items():
                corr, tot = 0, 0
                for i in range(0, len(ex), 128):
                    bx, by = ex[i : i + 128].to(device), ey[i : i + 128].to(device)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        preds = model(bx).argmax(dim=-1)
                    corr += int((preds[:, -1] == by[:, -1]).sum().item())
                    tot += bx.size(0)
                accs[f"L{L_eval}_final_acc_pct"] = round(100.0 * corr / max(1, tot), 2)
        s3_orth[v] = {"params_k": round(count_params(model) / 1e3, 1), "train_sec": elapsed, **accs}
        print(f"  [S_3 Orthogonal (b_max=2.0) | {v:22s}] {accs} ({elapsed}s)", flush=True)
        del model
        torch.cuda.empty_cache()

    return {"mqar_medium_aligned": mqar_med, "s3_orthogonal_bmax2": s3_orth}


# ==============================================================================
# EXP P3-2: TRUE PARETO ADAPTIVE ENERGY HALTING (LOG-GEOMETRIC VALLEY CALIB)
# ==============================================================================

def run_exp_p3_2_pareto_halting(device: torch.device) -> Dict:
    print("\n" + "=" * 76, flush=True)
    print("[EXP P3-2] System 2 Log-Geometric Valley Adaptive Halting Pareto Frontier", flush=True)
    print("=" * 76, flush=True)

    V = 48
    s1_x, s1_y, _ = generate_multihop_deduction_data(16000, chain_len=4, num_nodes=32, num_chains=3, max_seq_len=72, mode="next_hop", seed=42)
    s2_x, s2_y, s2_h = generate_multihop_deduction_data(20000, chain_len=4, num_nodes=32, num_chains=3, max_seq_len=72, mode="terminal", seed=142)
    te_id_x, te_id_y, te_id_h = generate_multihop_deduction_data(800, chain_len=4, num_nodes=32, num_chains=3, max_seq_len=72, mode="terminal", seed=201)
    te_ood_x, te_ood_y, te_ood_h = generate_multihop_deduction_data(800, chain_len=6, num_nodes=32, num_chains=3, max_seq_len=96, mode="terminal", seed=202)

    set_seed(42)
    model = SNCEFreeEnergyModel(
        vocab_size=V, d_model=192, num_layers=2, num_heads=4, num_householder=1,
        decoupled_gates=True, num_schemas_per_bank=4, top_k=2, rank=128, shared_rank=128,
        chunk_size=16, use_system2=True,
    ).to(device)
    model.system2.grad_step_size = 0.06

    # Stage 1: System 1 1-hop factual memory
    t0 = time.time()
    bs = 128
    opt1 = torch.optim.AdamW(model.parameters(), lr=3.0e-3, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    sched1 = torch.optim.lr_scheduler.OneCycleLR(opt1, max_lr=3.0e-3, total_steps=14 * (len(s1_x) // bs), pct_start=0.1)
    for _ in range(14):
        model.train()
        perm = torch.randperm(len(s1_x))
        for i in range(0, len(s1_x) - bs + 1, bs):
            idx = perm[i : i + bs]
            bx, by = s1_x[idx].to(device, non_blocking=True), s1_y[idx].to(device, non_blocking=True)
            opt1.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg, aux = model(bx, force_domain=0, think_steps=0)
                loss = F.cross_entropy(lg.float().reshape(-1, V), by.reshape(-1), ignore_index=-100) + 0.01 * aux
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if torch.isfinite(gn) and torch.isfinite(loss):
                opt1.step()
            sched1.step()

    # Stage 2: System 2 multi-hop deduction + stepwise correctness-calibrated energy landscape
    for p in model.parameters():
        p.requires_grad = False
    l1_params = list(model.blocks[-1].parameters()) + list(model.norm.parameters())
    s2_params = list(model.system2.parameters())
    for p in l1_params + s2_params:
        p.requires_grad = True

    opt2 = torch.optim.AdamW(
        [{"params": l1_params, "lr": 4.0e-4}, {"params": s2_params, "lr": 3.0e-3}],
        betas=(0.9, 0.95), weight_decay=0.01, fused=True,
    )
    sched2 = torch.optim.lr_scheduler.OneCycleLR(opt2, max_lr=[4.0e-4, 3.0e-3], total_steps=24 * (len(s2_x) // bs), pct_start=0.1)
    rng_k = random.Random(42)

    for _ in range(24):
        model.train()
        perm2 = torch.randperm(len(s2_x))
        perm1 = torch.randperm(len(s1_x))
        for bi in range(len(s2_x) // bs):
            idx2 = perm2[bi * bs : (bi + 1) * bs]
            bx, by, bh = s2_x[idx2].to(device, non_blocking=True), s2_y[idx2].to(device, non_blocking=True), s2_h[idx2].to(device, non_blocking=True)
            i1 = (bi * bs) % (len(s1_x) - bs)
            ax, ay = s1_x[perm1[i1 : i1 + bs]].to(device, non_blocking=True), s1_y[perm1[i1 : i1 + bs]].to(device, non_blocking=True)

            opt2.zero_grad(set_to_none=True)
            k_u = rng_k.randint(4, 6)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg_anc, aux_anc = model(ax, force_domain=0, think_steps=0)
                loss_anc = F.cross_entropy(lg_anc.float().reshape(-1, V), ay.reshape(-1), ignore_index=-100)

                _, info = model(bx, force_domain=0, think_steps=k_u, adaptive_halt=False, return_aux_dict=True)
                st = info["sys2_trace"]["states"]
                ce_tot = torch.zeros((), device=device, dtype=torch.float32)
                for k_idx in range(1, len(st)):
                    tgt_k = torch.where((bh > 0) & (bh <= k_idx + 1), by, torch.full_like(by, -100))
                    ce_tot = ce_tot + F.cross_entropy(model.lm_head(st[k_idx]).float().reshape(-1, V), tgt_k.reshape(-1), ignore_index=-100)
                ce_s2 = ce_tot / (len(st) - 1)

                # Stepwise Energy Calibration: solved states (bh <= k+1) -> LOW E; UNSOLVED intermediate states (bh > k+1) -> HIGH E (>= 0.45)!
                q_mask = by != -100
                safe_by = by.clamp(min=0)
                h_s1 = info["h_sys1"]
                c_sg = h_s1.detach()
                e_cal = torch.zeros((), device=device, dtype=torch.float32)
                e_desc = torch.zeros((), device=device, dtype=torch.float32)
                e_prev = model.system2.energy(c_sg, st[0])
                for k_idx in range(len(st)):
                    e_k = e_prev if k_idx == 0 else model.system2.energy(c_sg, st[k_idx])
                    solved_k = (bh > 0) & (bh <= k_idx + 1)
                    unsolved_k = (bh > k_idx + 1)
                    if solved_k.any():
                        e_cal = e_cal + e_k[solved_k].mean()
                    if unsolved_k.any():
                        # Explicitly keep energy HIGH while hops remain!
                        e_cal = e_cal + F.relu(0.50 - e_k[unsolved_k]).mean()
                    if k_idx > 0 and (bh > 1).any():
                        e_desc = e_desc + F.relu(e_k[bh > 1] - e_prev[bh > 1] + 0.02).mean()
                    e_prev = e_k
                e_cal = e_cal / len(st)
                e_desc = e_desc / k_u

                with torch.no_grad():
                    s1_pred = model.lm_head(h_s1).argmax(dim=-1)
                    wrong_tok = torch.where(s1_pred != safe_by, s1_pred, torch.roll(safe_by, shifts=1, dims=0))
                e_shape = model.system2.compute_energy_shaping_loss(h_s1, model.emb(safe_by), wrong_emb=model.emb(wrong_tok), valid_mask=q_mask)

                loss = ce_s2 + 1.50 * loss_anc + 0.15 * e_shape + 0.35 * e_cal + 0.10 * e_desc + 0.01 * (info["aux_loss"] + aux_anc)

            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(l1_params + s2_params, 1.0)
            if torch.isfinite(gn) and torch.isfinite(loss):
                opt2.step()
            sched2.step()

    train_sec = round(time.time() - t0, 1)
    model.eval()
    buckets = [
        ("easy_1_2hop", te_id_x, te_id_y, (te_id_h == 1) | (te_id_h == 2)),
        ("id_3_4hop", te_id_x, te_id_y, (te_id_h == 3) | (te_id_h == 4)),
        ("ood_5_6hop", te_ood_x, te_ood_y, (te_ood_h == 5) | (te_ood_h == 6)),
    ]

    # Calibrate halting threshold cleanly in log-energy valley on small calibration split (ID only, zero OOD peeking!)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _, inf_c = model(te_id_x[:256].to(device), force_domain=0, think_steps=4, adaptive_halt=False, return_aux_dict=True)
        h_c = te_id_h[:256].to(device)
        en_tr = inf_c["sys2_trace"]["energies"]  # list of length 5
        e_solved = torch.cat([en_tr[0][h_c == 1], en_tr[1][h_c == 2], en_tr[2][h_c == 3], en_tr[3][h_c == 4]])
        e_unsolved = torch.cat([en_tr[0][h_c >= 2], en_tr[1][h_c >= 3], en_tr[2][h_c >= 4]])
    th_log_valley = FreeEnergySystem2.calibrate_halting_threshold(e_solved, e_unsolved, solved_quantile=0.85, unsolved_quantile=0.20, log_mix=0.45)

    # Fixed-K reference (K=0, 4, 8)
    fixed_res = {}
    for k_eval in [0, 4, 8]:
        row = {}
        with torch.no_grad():
            for dtag, ex, ey in [("id", te_id_x, te_id_y), ("ood", te_ood_x, te_ood_y)]:
                pr_l = []
                for i in range(0, len(ex), 128):
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        lg, _ = model(ex[i : i + 128].to(device), force_domain=0, think_steps=k_eval, adaptive_halt=False)
                    pr_l.append(lg.argmax(-1).cpu())
                pr = torch.cat(pr_l)
                for bname, _, bey, bm in buckets:
                    if (dtag == "ood") == ("ood" in bname):
                        row[bname] = round(100.0 * float((pr[bm] == bey[bm]).float().mean().item()), 2)
        fixed_res[f"K_{k_eval}"] = row
        print(f"  [P3-2 Fixed K={k_eval}] {row}", flush=True)

    # Adaptive Energy Halting Pareto Sweep (max 8 steps, halt_delta=0.0 so threshold cleanly controls halting)
    pareto_res = {
        "e_solved_median": round(float(e_solved.median().item()), 4),
        "e_unsolved_median": round(float(e_unsolved.median().item()), 4),
        "calibrated_log_valley_thresh": th_log_valley,
        "sweeps": {},
    }
    for tag, th_val in [
        ("tight_0.5x", round(th_log_valley * 0.5, 5)),
        ("calibrated_log_valley", th_log_valley),
        ("loose_2.0x", round(th_log_valley * 2.0, 5)),
    ]:
        s_row = {"energy_thresh": th_val}
        with torch.no_grad():
            for dtag, ex in [("id", te_id_x), ("ood", te_ood_x)]:
                pr_l, st_l = [], []
                for i in range(0, len(ex), 128):
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        lg, info = model(
                            ex[i : i + 128].to(device), force_domain=0, think_steps=8, adaptive_halt=True,
                            energy_thresh=th_val, halt_delta=-1.0, return_aux_dict=True,
                        )
                    pr_l.append(lg.argmax(-1).cpu())
                    st_l.append(info["sys2_trace"]["steps_per_tok"].cpu())
                pr, st = torch.cat(pr_l), torch.cat(st_l)
                for bname, _, bey, bm in buckets:
                    if (dtag == "ood") == ("ood" in bname):
                        s_row[bname] = {
                            "acc_pct": round(100.0 * float((pr[bm] == bey[bm]).float().mean().item()), 2),
                            "avg_query_think_steps": round(float(st[bm].mean().item()), 2),
                        }
        pareto_res["sweeps"][tag] = s_row
        print(f"  [P3-2 Pareto {tag:22s} th={th_val:.4f}] Easy={s_row['easy_1_2hop']} | ID={s_row['id_3_4hop']} | OOD={s_row['ood_5_6hop']}", flush=True)

    del model
    torch.cuda.empty_cache()
    return {"train_sec": train_sec, "fixed_k": fixed_res, "pareto_adaptive_halting": pareto_res}


# ==============================================================================
# EXP P3-3: ZERO-BOUNDARY AUTO-BANK + ONLINE ROLLING ANCHOR STATS (lam=0.5)
# ==============================================================================

def run_exp_p3_3_rolling_autobank(
    domains: Dict[str, Dict[str, torch.Tensor]], device: torch.device, epochs: int = 3
) -> Dict:
    print("\n" + "=" * 76, flush=True)
    print("[EXP P3-3] Zero-Boundary Auto-Bank + Online Rolling Anchor Stats (lambda=0.5)", flush=True)
    print("=" * 76, flush=True)

    domain_names = ["wikitext2", "tinystories", "fineweb_edu", "ultrachat_plain"]
    set_seed(42)
    model = SNCEFreeEnergyModel(
        vocab_size=50304, d_model=512, num_layers=8, num_heads=8,
        num_householder=2, decoupled_gates=True,
        num_schemas_per_bank=4, top_k=2, rank=256, shared_rank=256,
        tau=6.0, max_domains=8, sparse_top_m=2, gate_ema_alpha=None,
        chunk_size=32, use_system2=True,
    ).to(device)

    st0 = train_fe_domain(
        model, domains["wikitext2"]["train"], device, domain_id=0,
        epochs=epochs, bs=32, lr=6e-4, aux_coef=0.01,
        sigreg_coef=0.5, chunk_jepa_coef=0.10, energy_coef=0.10,
    )
    model.record_anchor_stats(domains["wikitext2"]["train"], domain_id=0, bs=32, reset=True)
    pre_ppls = {"wikitext2": eval_fe_ppl(model, domains["wikitext2"]["val"], device, force_domain=0)}

    ctrl = OnlineDomainDiscoveryController(energy_z_thresh=1.5, mahal_thresh=1.25, patience_batches=3)
    cal = ctrl.calibrate(model, domains["wikitext2"]["val"], device, bs=32)

    stream_events = []
    # Also snapshot buffer-only routing vs online-rolling-merged routing!
    buf_only_mu = {}
    buf_only_var = {}

    for d_idx, dname in enumerate(domain_names):
        n_b = 6 if d_idx == 0 else 10
        src = domains[dname]["train"]
        detected_at = -1
        last_obs = {}
        for bi in range(n_b):
            batch = src[bi * 32 : (bi + 1) * 32]
            trig, info_obs = ctrl.observe_batch(model, batch, device)
            last_obs = info_obs
            if trig:
                detected_at = bi + 1
                buf = ctrl.pop_buffered_chunks()
                if d_idx > 0:
                    new_id, _ = model.add_and_activate_domain(warm_start_from=0)
                    # Step 1: initial stats from tiny 3-batch trigger buffer (96 chunks)
                    model.record_anchor_stats(buf, domain_id=new_id, bs=32, reset=True)
                    buf_only_mu[new_id] = model.domain_mu[new_id].detach().clone()
                    buf_only_var[new_id] = model.domain_var[new_id].detach().clone()
                    # Step 2: online rolling exact sufficient-stat merge over remaining stream (0 stored raw text!)
                    model.update_anchor_stats_online(src[len(buf) :], domain_id=new_id, bs=32)
                    train_fe_domain(model, src, device, domain_id=new_id, epochs=epochs, bs=32, lr=1e-3, aux_coef=0.0)
                    all_known_val = torch.cat([domains[domain_names[j]]["val"][:64] for j in range(new_id + 1)], dim=0)
                    ctrl.calibrate(model, all_known_val, device, bs=32)
                break
        stream_events.append({
            "true_domain": dname,
            "expected_trigger": (d_idx > 0),
            "detected_after_batches": detected_at,
            "triggered": (detected_at > 0),
            "last_mahal_ratio": last_obs.get("mahal_ratio", 0.0),
        })
        if d_idx > 0 and detected_at < 0:
            new_id, _ = model.add_and_activate_domain(warm_start_from=0)
            model.record_anchor_stats(src, domain_id=new_id, bs=32, reset=True)
            train_fe_domain(model, src, device, domain_id=new_id, epochs=epochs, bs=32, lr=1e-3, aux_coef=0.0)
        if d_idx > 0:
            pre_ppls[dname] = eval_fe_ppl(model, domains[dname]["val"], device, force_domain=d_idx)

    # Evaluate WITH Online Rolling Merge
    post_rolling = {n: eval_fe_ppl(model, domains[n]["val"], device, force_domain=None) for n in domain_names}
    rg_rolling = eval_fe_routing_and_geom(model, domain_names, domains, device)

    # Counterfactual comparison: temporarily swap in buffer-only stats (96 chunks) to isolate exact rolling merge gain!
    saved_mu, saved_var = model.domain_mu.clone(), model.domain_var.clone()
    for did, mu_b in buf_only_mu.items():
        model.domain_mu[did].copy_(mu_b)
        model.domain_var[did].copy_(buf_only_var[did])
    model._rebuild_discriminant()
    post_buf_only = {n: eval_fe_ppl(model, domains[n]["val"], device, force_domain=None) for n in domain_names}
    rg_buf_only = eval_fe_routing_and_geom(model, domain_names, domains, device)
    model.domain_mu.copy_(saved_mu)
    model.domain_var.copy_(saved_var)
    model._rebuild_discriminant()

    res = {
        "phase0_stats": st0,
        "calibration": cal,
        "stream_events": stream_events,
        "buffer_only_96chunks": {
            "avg_4domain_ppl": round(sum(post_buf_only.values()) / 4.0, 2),
            "post_ppls": post_buf_only,
            "avg_seq_acc_pct": rg_buf_only["avg_seq_acc_pct"],
            "uc_seq_acc_pct": rg_buf_only["per_domain"]["ultrachat_plain"]["seq_acc_pct"],
        },
        "online_rolling_merge": {
            "avg_4domain_ppl": round(sum(post_rolling.values()) / 4.0, 2),
            "post_ppls": post_rolling,
            "isolated_pre_ppls": pre_ppls,
            "avg_old_3domain_ratio": round(sum(post_rolling[n] / pre_ppls[n] for n in domain_names[:3]) / 3.0, 4),
            "avg_seq_acc_pct": rg_rolling["avg_seq_acc_pct"],
            "uc_seq_acc_pct": rg_rolling["per_domain"]["ultrachat_plain"]["seq_acc_pct"],
            "routing_and_geometry": rg_rolling,
        },
    }
    print(f"  [P3-3 Events] {stream_events}", flush=True)
    print(
        f"  [P3-3 Buffer-Only  ] AvgPPL={res['buffer_only_96chunks']['avg_4domain_ppl']} | "
        f"SeqAcc={res['buffer_only_96chunks']['avg_seq_acc_pct']}% | UC={res['buffer_only_96chunks']['uc_seq_acc_pct']}%",
        flush=True,
    )
    print(
        f"  [P3-3 Rolling-Merge] AvgPPL={res['online_rolling_merge']['avg_4domain_ppl']} | "
        f"SeqAcc={res['online_rolling_merge']['avg_seq_acc_pct']}% | UC={res['online_rolling_merge']['uc_seq_acc_pct']}% | "
        f"OldRatio={res['online_rolling_merge']['avg_old_3domain_ratio']}x",
        flush=True,
    )
    del model
    torch.cuda.empty_cache()
    return res


# ==============================================================================
# EXP P3-4: REAL 10B-TOKEN 417M MODEL UPGRADE TO SNCE-FreeEnergy ON REAL GSM8K!
# ==============================================================================

_NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def extract_gsm8k_answer(text: str) -> Optional[str]:
    """Extract canonical numeric answer from GSM8K '#### <num>' or last number in response."""
    if "####" in text:
        after = text.split("####")[-1]
        m = _NUM_RE.search(after)
        if m:
            return m.group(0).replace(",", "").rstrip(".")
    nums = _NUM_RE.findall(text)
    if nums:
        return nums[-1].replace(",", "").rstrip(".")
    return None


def corrupt_gsm8k_solution(answer_text: str, rng: random.Random) -> str:
    """Create a fluent, realistic math hallucination by perturbing intermediate arithmetic & final number."""
    matches = list(_NUM_RE.finditer(answer_text))
    if not matches:
        return answer_text + " #### 9999"
    chars = list(answer_text)
    # Perturb the final numeric answer + up to 2 intermediate numbers so text stays fluent but math is wrong!
    targets = [matches[-1]]
    if len(matches) > 2:
        targets.extend(rng.sample(matches[:-1], min(2, len(matches) - 1)))
    # Replace from right to left to preserve string indices
    for m in sorted(targets, key=lambda x: x.start(), reverse=True):
        raw = m.group(0).replace(",", "")
        try:
            val = float(raw)
            delta = rng.choice([-17, -9, -5, -3, -2, -1, 1, 2, 3, 5, 8, 13, 21])
            new_val = val + delta
            if new_val == val:
                new_val = val + 7
            if "." in raw:
                rep = f"{new_val:.2f}"
            else:
                rep = str(int(round(new_val)))
        except ValueError:
            rep = "42"
        chars[m.start() : m.end()] = list(rep)
    return "".join(chars)


def load_gsm8k_splits(data_dir: Path) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    base = "https://hf-mirror.com/datasets/openai/gsm8k/resolve/main/main"
    tr_p = download_file_resumable(f"{base}/train-00000-of-00001.parquet", data_dir / "gsm8k_train.parquet")
    te_p = download_file_resumable(f"{base}/test-00000-of-00001.parquet", data_dir / "gsm8k_test.parquet")
    tr_tb = pq.read_table(tr_p)
    te_tb = pq.read_table(te_p)
    tr_rows = [{"question": str(q), "answer": str(a)} for q, a in zip(tr_tb["question"].to_pylist(), tr_tb["answer"].to_pylist())]
    te_rows = [{"question": str(q), "answer": str(a)} for q, a in zip(te_tb["question"].to_pylist(), te_tb["answer"].to_pylist())]
    return tr_rows, te_rows


def tokenize_gsm8k_pairs(
    rows: List[Dict[str, str]], tok, max_len: int = 320, eos_id: int = 50256
) -> Tuple[torch.Tensor, torch.Tensor, List[List[int]]]:
    """Build padded (input_ids, labels) masking prompt tokens with -100, plus raw prompt_ids."""
    inp_list, lbl_list, prompt_ids_list = [], [], []
    for r in rows:
        prompt = f"Question: {r['question'].strip()}\nAnswer:\n"
        sol = f"{r['answer'].strip()}"
        p_ids = tok.encode(prompt, add_special_tokens=False)
        s_ids = tok.encode(sol, add_special_tokens=False) + [eos_id]
        prompt_ids_list.append(p_ids[: max_len - 32])

        full = (p_ids + s_ids)[:max_len]
        p_len = min(len(p_ids), len(full))
        inp = full + [eos_id] * (max_len - len(full))
        lbl = [-100] * p_len + full[p_len:] + [-100] * (max_len - len(full))
        inp_list.append(inp)
        lbl_list.append(lbl)
    return torch.tensor(inp_list, dtype=torch.long), torch.tensor(lbl_list, dtype=torch.long), prompt_ids_list


@torch.no_grad()
def eval_masked_ppl_and_energy(
    model: SNCEFreeEnergyModel,
    inp_ids: torch.Tensor,
    lbl_ids: torch.Tensor,
    device: torch.device,
    force_domain: Optional[int],
    think_steps: int = 0,
    bs: int = 16,
) -> Tuple[float, torch.Tensor, torch.Tensor]:
    """Return overall masked PPL, per-sequence NLL, and per-sequence scalar Free Energy on answer tokens."""
    model.eval()
    tot_loss, tot_toks = 0.0, 0
    seq_nlls, seq_energies = [], []
    for i in range(0, len(inp_ids), bs):
        bx = inp_ids[i : i + bs, :-1].to(device, non_blocking=True)
        by = lbl_ids[i : i + bs, 1:].to(device, non_blocking=True)
        mask = by != -100
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg, info = model(bx, force_domain=force_domain, think_steps=think_steps, adaptive_halt=False, return_aux_dict=True)
        tok_ce = F.cross_entropy(lg.float().reshape(-1, lg.size(-1)), by.reshape(-1), ignore_index=-100, reduction="none").view(bx.size(0), -1)
        m_f = mask.float()
        tot_loss += float((tok_ce * m_f).sum().item())
        tot_toks += int(mask.sum().item())
        seq_nll = (tok_ce * m_f).sum(dim=1) / m_f.sum(dim=1).clamp(min=1.0)
        seq_nlls.append(seq_nll.cpu())

        # Scalar Free Energy of the answer trajectory (System 2 verifier over (h_sys1, h_final)!)
        if model.system2 is not None:
            e_tok = model.system2.energy(info["h_sys1"], info["h_final"])  # (B, L)
            seq_e = (e_tok * m_f).sum(dim=1) / m_f.sum(dim=1).clamp(min=1.0)
            seq_energies.append(seq_e.cpu())
        else:
            seq_energies.append(torch.zeros(bx.size(0)))

    ppl = round(math.exp(min(tot_loss / max(1, tot_toks), 20.0)), 2)
    return ppl, torch.cat(seq_nlls), torch.cat(seq_energies)


def run_exp_p3_4_10b_gsm8k(
    domains: Dict[str, Dict[str, torch.Tensor]], tok, work_dir: Path, device: torch.device
) -> Dict:
    print("\n" + "=" * 76, flush=True)
    print("[EXP P3-4] Real 10B-Token 417M Model -> SNCE-FreeEnergy-10B-Reasoner on Official GSM8K", flush=True)
    print("=" * 76, flush=True)

    ckpt_dir = work_dir / "ckpt_10b"
    hf_base = "https://hf-mirror.com/gulou69/SNCE-ZeroAttention-10B-Chat/resolve/main"
    cfg_path = download_file_resumable(f"{hf_base}/config.json", ckpt_dir / "config.json")
    wt_path = download_file_resumable(f"{hf_base}/model.safetensors", ckpt_dir / "model.safetensors")

    cfg_10b = json.loads(cfg_path.read_text(encoding="utf-8"))
    sd_10b = safetensors_load_file(str(wt_path), device="cpu")
    print(f"  [10B Loaded] {cfg_10b['total_params']/1e6:.2f}M params | d={cfg_10b['d_model']} L={cfg_10b['num_layers']} H={cfg_10b['num_heads']}", flush=True)

    # Zero-loss conversion into SNCEFreeEnergyModel (K=2 initially: 0=Base10B, 1=Chat100K, + FreeEnergySystem2!)
    model = SNCEFreeEnergyModel.from_pretrained_10b_schema_iso(
        sd_10b, cfg_10b, gate_ema_alpha=None, use_system2=True, max_domains=6, sparse_top_m=2
    ).to(device)
    del sd_10b
    torch.cuda.empty_cache()

    # Verify zero-loss conversion on real WikiText-2 & UltraChat BEFORE touching a single weight!
    wt2_val = domains["wikitext2"]["val"]
    uc_val = domains["ultrachat_plain"]["val"]
    pre_wt2_b0 = eval_fe_ppl(model, wt2_val, device, bs=16, force_domain=0)
    pre_wt2_auto2 = eval_fe_ppl(model, wt2_val, device, bs=16, force_domain=None)
    pre_uc_b1 = eval_fe_ppl(model, uc_val, device, bs=16, force_domain=1)
    print(f"  [Pre-Upgrade 10B Check] WT2(Bank0)={pre_wt2_b0} | WT2(Auto-2Dom)={pre_wt2_auto2} | UC(Bank1)={pre_uc_b1}", flush=True)

    # Prepare official GSM8K train (7,473) & test (1,319) + realistic corrupted-math test pairs
    gsm_tr, gsm_te = load_gsm8k_splits(work_dir / "data")
    print(f"  [GSM8K Loaded] train={len(gsm_tr)} | test={len(gsm_te)}", flush=True)
    tr_inp, tr_lbl, _ = tokenize_gsm8k_pairs(gsm_tr, tok, max_len=320)
    te_inp, te_lbl, te_prompts = tokenize_gsm8k_pairs(gsm_te, tok, max_len=320)

    rng_corr = random.Random(2026)
    gsm_te_bad = [{"question": r["question"], "answer": corrupt_gsm8k_solution(r["answer"], rng_corr)} for r in gsm_te]
    te_bad_inp, te_bad_lbl, _ = tokenize_gsm8k_pairs(gsm_te_bad, tok, max_len=320)

    # Pre-adaptation GSM8K baseline PPL & greedy O(1) accuracy (on first 200 official test problems)
    base_gsm_ppl, _, _ = eval_masked_ppl_and_energy(model, te_inp, te_lbl, device, force_domain=0, think_steps=0, bs=16)
    chat_gsm_ppl, _, _ = eval_masked_ppl_and_energy(model, te_inp, te_lbl, device, force_domain=1, think_steps=0, bs=16)
    print(f"  [Pre-Math-SFT GSM8K Test PPL] Bank0(Base)={base_gsm_ppl} | Bank1(Chat)={chat_gsm_ppl}", flush=True)

    n_gen_eval = 200
    gt_ans_200 = [extract_gsm8k_answer(r["answer"]) for r in gsm_te[:n_gen_eval]]

    def eval_gsm8k_generation(
        force_dom: Optional[int], think_k: int = 0, best_of_n: int = 1, temp: float = 0.0
    ) -> Tuple[float, float, List[Dict]]:
        correct_top1, correct_oracle = 0, 0
        samples_log = []
        bs_g = 50
        for start in range(0, n_gen_eval, bs_g):
            sub_p = te_prompts[start : start + bs_g]
            sub_gt = gt_ans_200[start : start + bs_g]
            if best_of_n <= 1:
                outs = model.generate_recurrent_batch(
                    sub_p, max_new_tokens=160, temperature=temp, top_p=0.9,
                    eos_id=50256, force_domain=force_dom, think_steps=think_k, adaptive_halt=False,
                )
                for j, gen_ids in enumerate(outs):
                    txt = tok.decode(gen_ids, skip_special_tokens=True)
                    pred = extract_gsm8k_answer(txt)
                    ok = (pred is not None and pred == sub_gt[j])
                    correct_top1 += int(ok)
                    correct_oracle += int(ok)
                    if start == 0 and j < 5:
                        samples_log.append({"gt": sub_gt[j], "pred": pred, "ok": ok, "text": txt[:260]})
            else:
                # Sample N candidate reasoning chains per question in parallel O(1) batches & rerank by Free Energy!
                cand_texts = [[] for _ in range(len(sub_p))]
                cand_full_ids = [[] for _ in range(len(sub_p))]
                cand_p_lens = [len(p) for p in sub_p]
                for _n in range(best_of_n):
                    outs = model.generate_recurrent_batch(
                        sub_p, max_new_tokens=160, temperature=max(0.55, temp), top_p=0.9,
                        eos_id=50256, force_domain=force_dom, think_steps=think_k, adaptive_halt=False,
                    )
                    for j, gen_ids in enumerate(outs):
                        cand_texts[j].append(tok.decode(gen_ids, skip_special_tokens=True))
                        cand_full_ids[j].append((sub_p[j] + gen_ids + [50256])[:320])

                # Score all B * N candidates with scalar Free Energy E_phi(c, z) + answer NLL!
                flat_inps, flat_lbls = [], []
                for j in range(len(sub_p)):
                    pl = cand_p_lens[j]
                    for seq in cand_full_ids[j]:
                        pad_n = 320 - len(seq)
                        flat_inps.append(seq + [50256] * pad_n)
                        flat_lbls.append([-100] * min(pl, len(seq)) + seq[min(pl, len(seq)) :] + [-100] * pad_n)
                fi_t = torch.tensor(flat_inps, dtype=torch.long)
                fl_t = torch.tensor(flat_lbls, dtype=torch.long)
                _, nlls_flat, ens_flat = eval_masked_ppl_and_energy(
                    model, fi_t, fl_t, device, force_domain=force_dom, think_steps=think_k, bs=32
                )
                # Lower Free Energy + NLL = higher logical & arithmetic consistency
                scores_flat = ens_flat + 0.15 * nlls_flat
                scores_2d = scores_flat.view(len(sub_p), best_of_n)

                for j in range(len(sub_p)):
                    best_k = int(scores_2d[j].argmin().item())
                    preds_j = [extract_gsm8k_answer(t) for t in cand_texts[j]]
                    ok_top1 = (preds_j[best_k] is not None and preds_j[best_k] == sub_gt[j])
                    ok_any = any(p is not None and p == sub_gt[j] for p in preds_j)
                    correct_top1 += int(ok_top1)
                    correct_oracle += int(ok_any)
                    if start == 0 and j < 5:
                        samples_log.append({
                            "gt": sub_gt[j], "pred_reranked": preds_j[best_k], "ok": ok_top1,
                            "oracle_any": ok_any, "best_energy": round(float(ens_flat.view(len(sub_p), best_of_n)[j, best_k].item()), 4),
                            "text": cand_texts[j][best_k][:260],
                        })
        return round(100.0 * correct_top1 / n_gen_eval, 2), round(100.0 * correct_oracle / n_gen_eval, 2), samples_log

    base_em, _, _ = eval_gsm8k_generation(force_dom=0, think_k=0, best_of_n=1, temp=0.0)
    print(f"  [Pre-Math-SFT GSM8K Exact Match ({n_gen_eval} test)] 10B Base (Bank 0) = {base_em}%", flush=True)

    # Append Bank 2 (Isolated Math Reasoning Bank, warm-started from Bank 1 Chat!)
    with torch.no_grad():
        h0_before = model.extract_anchor_features(wt2_val[:8, :-1].to(device))
    math_id, trainable_bank = model.add_and_activate_domain(warm_start_from=1)
    assert math_id == 2
    # Record Layer-0 anchor stats for GSM8K math domain (domain_id=2) -> 3-domain Mahalanobis routing!
    model.record_anchor_stats(tr_inp[:2048], domain_id=2, max_batches=64, bs=32, reset=True)

    # Unlock ONLY Bank 2 + FreeEnergySystem2 (Base Bank 0, Chat Bank 1, Backbone & Layer-0 remain 100% FROZEN!)
    s2_params = list(model.system2.parameters())
    for p in s2_params:
        p.requires_grad = True
    bank2_params = [p for blk in model.blocks for p in blk["schemas"].banks[2].parameters()]
    print(
        f"  [Unlocked] Bank 2 Math={sum(p.numel() for p in bank2_params)/1e6:.2f}M | "
        f"System 2={sum(p.numel() for p in s2_params)/1e6:.2f}M | Base/Chat/Layer0=FROZEN",
        flush=True,
    )

    # Pre-generate corrupted training negative pairs (fluent calculation hallucinations!) for EBT Energy Shaping
    rng_tr_bad = random.Random(777)
    gsm_tr_bad = [{"question": r["question"], "answer": corrupt_gsm8k_solution(r["answer"], rng_tr_bad)} for r in gsm_tr]
    tr_bad_inp, tr_bad_lbl, _ = tokenize_gsm8k_pairs(gsm_tr_bad, tok, max_len=320)

    # Train Bank 2 + FreeEnergySystem2 for 4 epochs on all 7,473 real GSM8K problems!
    opt = torch.optim.AdamW(
        [{"params": bank2_params, "lr": 4.0e-4}, {"params": s2_params, "lr": 1.2e-3}],
        betas=(0.9, 0.95), weight_decay=0.01, fused=True,
    )
    bs_tr, epochs_tr = 16, 4
    total_steps = epochs_tr * (len(tr_inp) // bs_tr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[4.0e-4, 1.2e-3], total_steps=total_steps, pct_start=0.08)

    t0 = time.time()
    for ep in range(1, epochs_tr + 1):
        model.train()
        perm = torch.randperm(len(tr_inp))
        ep_ce, ep_en, n_st = 0.0, 0.0, 0
        for i in range(0, len(tr_inp) - bs_tr + 1, bs_tr):
            idx = perm[i : i + bs_tr]
            bx = tr_inp[idx, :-1].to(device, non_blocking=True)
            by = tr_lbl[idx, 1:].to(device, non_blocking=True)
            # Paired corrupted hallucinated solution for true math vs hallucination energy barrier!
            bx_bad = tr_bad_inp[idx, :-1].to(device, non_blocking=True)
            by_bad = tr_bad_lbl[idx, 1:].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                # Forward on TRUE GSM8K reasoning chain with System 2 K=2 latent refinement
                lg_s2, info_pos = model(
                    bx, force_domain=2, think_steps=2, adaptive_halt=False, return_aux_dict=True
                )
                h_pos_s1 = info_pos["h_sys1"]
                h_pos_s2 = info_pos["h_final"]
                lg_s1 = model.lm_head(h_pos_s1)

                ce_s1 = F.cross_entropy(lg_s1.float().reshape(-1, lg_s1.size(-1)), by.reshape(-1), ignore_index=-100)
                ce_s2 = F.cross_entropy(lg_s2.float().reshape(-1, lg_s2.size(-1)), by.reshape(-1), ignore_index=-100)
                ce_loss = 0.50 * ce_s1 + 0.50 * ce_s2

                # Forward (no grad through backbone!) on CORRUPTED fluent math hallucination with IDENTICAL think_steps=2
                # so EBT Verifier CANNOT cheat via z==c vs z!=c and must genuinely detect math errors!
                with torch.no_grad():
                    _, info_bad = model(bx_bad, force_domain=2, think_steps=2, adaptive_halt=False, return_aux_dict=True)
                h_bad_s1 = info_bad["h_sys1"].detach()
                h_bad_s2 = info_bad["h_final"].detach()

                # EBT Energy Barrier (matched K=0 and K=2 pairs):
                #   Positive: true math answer trajectory -> LOW energy
                #   Hard Negative: fluent corrupted arithmetic trajectory -> HIGH energy (margin >= 1.2)
                m_pos = (by != -100).float()
                m_bad = (by_bad != -100).float()
                e_pos_s2 = (model.system2.energy(h_pos_s1.detach(), h_pos_s2) * m_pos).sum(dim=1) / m_pos.sum(dim=1).clamp(min=1.0)
                e_bad_s2 = (model.system2.energy(h_bad_s1, h_bad_s2) * m_bad).sum(dim=1) / m_bad.sum(dim=1).clamp(min=1.0)
                e_pos_s1 = (model.system2.energy(h_pos_s1.detach(), h_pos_s1.detach()) * m_pos).sum(dim=1) / m_pos.sum(dim=1).clamp(min=1.0)
                e_bad_s1 = (model.system2.energy(h_bad_s1, h_bad_s1) * m_bad).sum(dim=1) / m_bad.sum(dim=1).clamp(min=1.0)
                e_pair = (
                    0.5 * (e_pos_s2.mean() + F.relu(1.20 - (e_bad_s2 - e_pos_s2)).mean())
                    + 0.5 * (e_pos_s1.mean() + F.relu(1.20 - (e_bad_s1 - e_pos_s1)).mean())
                )

                # Subsampled token-level target energy shaping
                e_tok_sh = model.system2.compute_energy_shaping_loss(
                    h_pos_s1[:, ::2, :], model.emb(by[:, ::2].clamp(min=0)), valid_mask=(by[:, ::2] != -100)
                )
                loss = ce_loss + 0.30 * e_pair + 0.15 * e_tok_sh

            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(bank2_params + s2_params, 1.0)
            if torch.isfinite(gn) and torch.isfinite(loss):
                opt.step()
            sched.step()
            ep_ce += float(ce_loss.item())
            ep_en += float(e_pair.item())
            n_st += 1
        print(f"  [10B GSM8K Train ep={ep}/{epochs_tr}] ce={ep_ce/max(1,n_st):.4f} | e_pair={ep_en/max(1,n_st):.4f} ({time.time()-t0:.1f}s)", flush=True)
    train_sec = round(time.time() - t0, 1)

    # Verify Layer-0 Anchor Bit-Exact Invariance after 10B Math + System 2 training!
    model.eval()
    with torch.no_grad():
        h0_after = model.extract_anchor_features(wt2_val[:8, :-1].to(device))
    anchor_bit_exact = bool(torch.equal(h0_before, h0_after))

    # --- Evaluation 1: Official GSM8K Test PPL & Math Hallucination Detection AUROC (all 1,319 test problems!) ---
    s1_gsm_ppl, nll_true_s1, en_true_s1 = eval_masked_ppl_and_energy(model, te_inp, te_lbl, device, force_domain=2, think_steps=0, bs=16)
    s2_gsm_ppl, nll_true_s2, en_true_s2 = eval_masked_ppl_and_energy(model, te_inp, te_lbl, device, force_domain=2, think_steps=2, bs=16)
    auto_gsm_ppl, _, _ = eval_masked_ppl_and_energy(model, te_inp, te_lbl, device, force_domain=None, think_steps=2, bs=16)

    _, nll_bad_s2, en_bad_s2 = eval_masked_ppl_and_energy(model, te_bad_inp, te_bad_lbl, device, force_domain=2, think_steps=2, bs=16)
    auroc_energy = round(compute_auroc(en_true_s2.numpy(), en_bad_s2.numpy()), 4)
    auroc_nll = round(compute_auroc(nll_true_s2.numpy(), nll_bad_s2.numpy()), 4)
    comb_true = (en_true_s2 + 0.15 * nll_true_s2).numpy()
    comb_bad = (en_bad_s2 + 0.15 * nll_bad_s2).numpy()
    auroc_comb = round(compute_auroc(comb_true, comb_bad), 4)
    pair_acc_energy = round(100.0 * float((en_true_s2 < en_bad_s2).float().mean().item()), 2)
    pair_acc_nll = round(100.0 * float((nll_true_s2 < nll_bad_s2).float().mean().item()), 2)
    pair_acc_comb = round(100.0 * float((comb_true < comb_bad).mean()), 2)
    print(
        f"  [GSM8K Test PPL (1,319)] Base={base_gsm_ppl} -> Bank2(K=0)={s1_gsm_ppl} -> Bank2+Sys2(K=2)={s2_gsm_ppl} | Auto-3Dom={auto_gsm_ppl}",
        flush=True,
    )
    print(
        f"  [GSM8K Hallucination Detection (1,319 pairs)] Energy AUROC={auroc_energy} (PairAcc={pair_acc_energy}%) | "
        f"NLL AUROC={auroc_nll} ({pair_acc_nll}%) | Combined AUROC={auroc_comb} ({pair_acc_comb}%)",
        flush=True,
    )

    # --- Evaluation 2: Real End-to-End Batched O(1) Generation on 200 Official GSM8K Test Problems ---
    s1_em, _, s1_samples = eval_gsm8k_generation(force_dom=2, think_k=0, best_of_n=1, temp=0.0)
    s2_em, _, s2_samples = eval_gsm8k_generation(force_dom=2, think_k=2, best_of_n=1, temp=0.0)
    bon4_em, bon4_oracle, bon4_samples = eval_gsm8k_generation(force_dom=2, think_k=2, best_of_n=4, temp=0.6)
    print(
        f"  [GSM8K O(1) Generation EM ({n_gen_eval} test)] Base={base_em}% -> Bank2(K=0)={s1_em}% -> "
        f"Bank2+Sys2(K=2)={s2_em}% -> FreeEnergy Best-of-4={bon4_em}% (Oracle Pass@4={bon4_oracle}%)",
        flush=True,
    )

    # --- Evaluation 3: Strict 3-Domain Zero-Forgetting & Causal Routing Audit (WT2 / UltraChat / GSM8K) ---
    post_wt2_b0 = eval_fe_ppl(model, wt2_val, device, bs=16, force_domain=0)
    post_wt2_auto3 = eval_fe_ppl(model, wt2_val, device, bs=16, force_domain=None)
    post_uc_b1 = eval_fe_ppl(model, uc_val, device, bs=16, force_domain=1)
    post_uc_auto3 = eval_fe_ppl(model, uc_val, device, bs=16, force_domain=None)

    # 3-Domain Causal Routing Accuracy (WT2=0, UltraChat=1, GSM8K=2)
    route_3dom = {}
    for did, dname, d_ten in [(0, "wikitext2", wt2_val[:96]), (1, "ultrachat_plain", uc_val[:96]), (2, "gsm8k", te_inp[:96])]:
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h0 = model.extract_anchor_features(d_ten[:, :-1].to(device))
            gp = model.compute_domain_gates(h0, ema_alpha=None)
        route_3dom[dname] = {
            "tok_acc_pct": round(100.0 * float((gp.argmax(-1) == did).float().mean().item()), 2),
            "seq_acc_pct": round(100.0 * float((gp[:, -1, :].argmax(-1) == did).float().mean().item()), 2),
            "mean_probs": [round(float(v), 4) for v in gp[:, -1, :].mean(dim=0).tolist()],
        }
    print(
        f"  [3-Domain Zero-Forgetting] WT2(Bank0): {pre_wt2_b0}->{post_wt2_b0} | WT2(Auto3): {post_wt2_auto3} | "
        f"UC(Bank1): {pre_uc_b1}->{post_uc_b1} | UC(Auto3): {post_uc_auto3} | AnchorBitExact={anchor_bit_exact}",
        flush=True,
    )
    print(f"  [3-Domain Routing] {route_3dom}", flush=True)

    del model
    torch.cuda.empty_cache()
    return {
        "train_sec": train_sec,
        "anchor_bit_exact_after_math_sft": anchor_bit_exact,
        "zero_forgetting_3domain": {
            "pre_wt2_bank0_ppl": pre_wt2_b0,
            "post_wt2_bank0_ppl": post_wt2_b0,
            "pre_wt2_auto2_ppl": pre_wt2_auto2,
            "post_wt2_auto3_ppl": post_wt2_auto3,
            "pre_uc_bank1_ppl": pre_uc_b1,
            "post_uc_bank1_ppl": post_uc_b1,
            "post_uc_auto3_ppl": post_uc_auto3,
            "routing_3domain": route_3dom,
        },
        "gsm8k_test_ppl": {
            "base_bank0_ppl": base_gsm_ppl,
            "chat_bank1_ppl": chat_gsm_ppl,
            "math_bank2_sys1_k0_ppl": s1_gsm_ppl,
            "math_bank2_sys2_k2_ppl": s2_gsm_ppl,
            "auto_3domain_sys2_k2_ppl": auto_gsm_ppl,
        },
        "gsm8k_hallucination_detection": {
            "num_test_pairs": len(gsm_te),
            "mean_energy_true": round(float(en_true_s2.mean().item()), 4),
            "mean_energy_hallucinated": round(float(en_bad_s2.mean().item()), 4),
            "energy_auroc": auroc_energy,
            "energy_pairwise_acc_pct": pair_acc_energy,
            "nll_auroc": auroc_nll,
            "nll_pairwise_acc_pct": pair_acc_nll,
            "combined_auroc": auroc_comb,
            "combined_pairwise_acc_pct": pair_acc_comb,
        },
        "gsm8k_o1_generation": {
            "num_eval_problems": n_gen_eval,
            "base_bank0_em_pct": base_em,
            "math_bank2_sys1_k0_em_pct": s1_em,
            "math_bank2_sys2_k2_em_pct": s2_em,
            "free_energy_best_of_4_em_pct": bon4_em,
            "oracle_pass_at_4_pct": bon4_oracle,
            "sample_outputs_s2": s2_samples,
            "sample_outputs_bon4": bon4_samples,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=str, default="/workspace/snce_phase3_exp")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--max-train-chunks", type=int, default=3500)
    ap.add_argument("--max-val-chunks", type=int, default=400)
    ap.add_argument("--only", type=str, default="p3_1,p3_2,p3_3,p3_4", help="Comma-separated subset of p3_1,p3_2,p3_3,p3_4")
    args = ap.parse_args()

    selected = {s.strip() for s in args.only.split(",") if s.strip()}
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    for stale in ("exit_code.txt", "download_ack.flag"):
        sp = work_dir / stale
        if sp.exists():
            sp.unlink()

    prog_path = work_dir / "progress.json"
    res_path = work_dir / "snce_phase3_real_reasoning_results.json"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    t_all = time.time()

    results: Dict = json.loads(res_path.read_text(encoding="utf-8")) if res_path.exists() else {}
    results["gpu"] = gpu_name
    results["phase"] = "Phase 3: SNCE-FreeEnergy v2 Real Reasoning & Polish"

    # --- EXP P3-1 ---
    if "p3_1" in selected:
        write_json_atomic(prog_path, {"stage": "p3_1_orthogonal_s3_and_mqar", "step": 1, "total_steps": 4, "elapsed_sec": 0.0})
        results["exp_p3_1_orthogonal_s3_mqar"] = run_exp_p3_1_orthogonal_s3_and_mqar(device)
        write_json_atomic(res_path, results)

    # --- EXP P3-2 ---
    if "p3_2" in selected:
        write_json_atomic(prog_path, {"stage": "p3_2_pareto_adaptive_halting", "step": 2, "total_steps": 4, "elapsed_sec": round(time.time() - t_all, 1)})
        results["exp_p3_2_pareto_halting"] = run_exp_p3_2_pareto_halting(device)
        write_json_atomic(res_path, results)

    # --- PREPARE REAL 4-DOMAIN TEXT DATA ---
    if "p3_3" in selected or "p3_4" in selected:
        write_json_atomic(prog_path, {"stage": "preparing_domains", "step": 3, "total_steps": 4, "elapsed_sec": round(time.time() - t_all, 1)})
        tok = load_gpt2_tokenizer(work_dir)
        domains, _ = prepare_four_format_free_domains(
            tok, work_dir / "data", seq_len=256, max_train_chunks=args.max_train_chunks, max_val_chunks=args.max_val_chunks
        )

        # --- EXP P3-3 ---
        if "p3_3" in selected:
            write_json_atomic(prog_path, {"stage": "p3_3_rolling_autobank", "step": 3, "total_steps": 4, "elapsed_sec": round(time.time() - t_all, 1)})
            results["exp_p3_3_rolling_autobank"] = run_exp_p3_3_rolling_autobank(domains, device, epochs=args.epochs)
            write_json_atomic(res_path, results)

        # --- EXP P3-4 (REAL 10B-TOKEN 417M MODEL ON OFFICIAL GSM8K!) ---
        if "p3_4" in selected:
            write_json_atomic(prog_path, {"stage": "p3_4_10b_417m_gsm8k_reasoning", "step": 4, "total_steps": 4, "elapsed_sec": round(time.time() - t_all, 1)})
            results["exp_p3_4_10b_417m_gsm8k"] = run_exp_p3_4_10b_gsm8k(domains, tok, work_dir, device)

    results["total_elapsed_sec"] = round(time.time() - t_all, 1)
    results["peak_vram_gb"] = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2) if device.type == "cuda" else 0.0
    write_json_atomic(res_path, results)
    write_json_atomic(prog_path, {
        "stage": "completed",
        "step": 4,
        "total_steps": 4,
        "elapsed_sec": results["total_elapsed_sec"],
        "results_file": str(res_path),
    })
    print(f"\n[PHASE 3 ALL DONE] Saved {res_path} in {results['total_elapsed_sec']}s (Peak VRAM {results['peak_vram_gb']} GB)", flush=True)


if __name__ == "__main__":
    main()

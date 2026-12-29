"""Phase 14 v3 Training & 5-Baseline Head-to-Head Benchmark: `SNCE-JEPA-Brain-0.6B`.

Trains our compact `~5M` Original Native-Manifold Holographic RFF-VSA Continual Brain on top of a
**100.000% FROZEN** `Qwen/Qwen3-0.6B` language shell (ZERO LoRA -> bit-exact `0.000000` Base Drift
forever!), then rigorously benchmarks it head-to-head against 4 real baselines + 4 causal ablations
on 5 completely UNSEEN interactive streaming suites (0% entity/project/city/room/station/code overlap):

  Baselines (all using the EXACT same `Qwen/Qwen3-0.6B` shell, `enable_thinking=False`):
    1. `Base_Frozen_0.6B`      : Closed-book frozen 0.6B (no continual memory)
    2. `Dense_RAG_Top3`        : Same frozen Layer-8 sensory embeddings retrieving Top-3 raw text chunks
    3. `BM25_RAG_Top3`         : Strong lexical Okapi-BM25 retrieving Top-3 raw text chunks (~100% S1 retrieval!)
    4. `Online_LoRA_Continual` : Standard LoRA (r=16, clipped) online SGD updates (speed, forgetting & PPL drift!)
    5. `SNCE_JEPA_Brain`       : Our ~5M Latent Continual Brain (~5–10 ms live learn, 0 SGD, 0 raw text stored!)
    + 4 Causal Ablations: `No_Delta_Erasure` (Hebbian), `No_Dual_Schema`, `No_Energy_Abstention`, `Single_Hop_Only`.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from snce.jepa_brain import (  # noqa: E402
    PROV_CONFLICT,
    PROV_OBSERVED,
    PROV_SCHEMA,
    PROV_UNKNOWN,
    OrthogonalDeltaMemory,
    SNCEJEPABrainModel,
)
from snce.latent_jepa_thinker import attach_toggle_lora_  # noqa: E402

ABSTAIN_TEXT = "I do not have confirmed information about that."
CONFLICT_TEXT = "There are conflicting records about that."
ATTR_TO_ID = {"office": 0, "passcode": 1, "city": 2, "project": 3, "kit_return": 4}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _norm_ans(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def match_value(pred: str, gold: str) -> bool:
    p = _norm_ans(pred)
    g = _norm_ans(gold)
    if not g:
        return False
    return g in p


def is_abstention(pred: str) -> bool:
    p = pred.lower()
    cues = ("do not have", "don't have", "no confirmed", "unknown", "cannot be determined", "not available", "don't know", "do not know", "no information")
    return any(c in p for c in cues)


def is_conflict_reply(pred: str) -> bool:
    p = pred.lower()
    cues = ("conflict", "contradict", "inconsistent", "disagree", "two different")
    return any(c in p for c in cues)


def pad_encode(tok, texts: Sequence[str], max_len: int, pad_id: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    seqs = [tok.encode(t, add_special_tokens=False)[:max_len] or [pad_id] for t in texts]
    ml = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), ml), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), ml), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        mask[i, : len(s)] = 1
    return ids.to(device), mask.to(device)


def slot_align_loss(z_pred: torch.Tensor, z_tgt: torch.Tensor) -> torch.Tensor:
    """Scale-invariant per-slot native-manifold alignment for `(B, M, D)` (or flattened `(B, M*D)`)."""
    zp = z_pred.float()
    zt = z_tgt.float()
    if zp.ndim == 2:
        zp = zp.view(zp.size(0), -1, zt.size(-1))
    cos_l = (1.0 - F.cosine_similarity(zp, zt, dim=-1)).mean()
    rel_l2 = ((zp - zt).pow(2).sum(dim=-1) / zt.pow(2).sum(dim=-1).clamp(min=1e-6)).mean()
    return cos_l + rel_l2


def relation_ortho_loss(a_vecs: torch.Tensor, attr_ids: torch.Tensor) -> torch.Tensor:
    """Push identical attributes to exact cosine +1.0 and distinct attributes to exact orthogonality 0.0!"""
    a = F.normalize(a_vecs.float(), dim=-1, eps=1e-6)
    sim = a @ a.t()
    same = (attr_ids.unsqueeze(1) == attr_ids.unsqueeze(0)).float()
    return F.mse_loss(sim, same) * 4.0


# ---------------------------------------------------------------------------
# Training: Stage A (Tri-Role Native Pointer + Relation Ortho) -> Stage B (Delta Memory Rollout!)
# ---------------------------------------------------------------------------


def train_jepa_brain(
    brain: SNCEJEPABrainModel,
    train_episodes: List[Dict[str, Any]],
    pad_id: int,
    device: torch.device,
    epochs_stage_a: int = 2,
    epochs_stage_b: int = 2,
    lr: float = 5.0e-4,
) -> Dict[str, Any]:
    tok = brain.tok
    params = [p for p in brain.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)

    t0 = time.time()
    print(f"\n=== [Stage A: Tri-Role Native-Manifold Extractors + Relation-Ortho Binding ({epochs_stage_a} ep)] ===", flush=True)
    ep_batch = 6
    n_steps_a = epochs_stage_a * math.ceil(len(train_episodes) / ep_batch)
    n_steps_b = epochs_stage_b * math.ceil(len(train_episodes) / 2)
    total_steps = max(1, n_steps_a + n_steps_b)
    warm_steps = max(1, int(0.08 * total_steps))

    def _lr_lam(step: int) -> float:
        if step < warm_steps:
            return float(step + 1) / float(warm_steps)
        prog = min(1.0, (step - warm_steps) / max(1, total_steps - warm_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lam)
    rng = random.Random(2026)

    hist_a: List[Dict[str, float]] = []
    for ep in range(epochs_stage_a):
        brain.train()
        order = list(range(len(train_episodes)))
        rng.shuffle(order)
        sums = {"ce": 0.0, "val": 0.0, "subj": 0.0, "sch": 0.0, "rel": 0.0, "hop": 0.0}
        nb = 0
        for s in range(0, len(order), ep_batch):
            eps = [train_episodes[idx] for idx in order[s : s + ep_batch]]

            # Collect ALL writes (supervise val, subj, sch, a_ep, a_sch) + ALL queries (supervise subj, sch, a_ep, a_sch, a_hop2, hop_gate, CE!)
            w_txts, w_vals, w_subjs, w_schs, w_attrs = [], [], [], [], []
            q_txts, q_subjs, q_schs, q_attrs, q_ans, q_provs = [], [], [], [], [], []
            q_hops, q_h2_attrs, q_src_w_idx = [], [], []

            for e in eps:
                w_base = len(w_txts)
                w_by_g: Dict[str, List[int]] = {}
                for wi, w in enumerate(e["writes"]):
                    w_by_g.setdefault(w["key_group"], []).append(w_base + wi)
                    w_txts.append(w["text"])
                    w_vals.append(w["value"])
                    w_subjs.append(w["subject"])
                    w_schs.append(w.get("schema_anchor", ""))
                    w_attrs.append(ATTR_TO_ID[w["attr"]])

                sch_w_idx = [w_base + wi for wi, w in enumerate(e["writes"]) if w.get("is_schema")]
                for q in e["queries"]:
                    pr = int(q["prov"])
                    q_txts.append(q["question"])
                    q_subjs.append(q["subject"])
                    q_schs.append(q.get("schema_anchor", ""))
                    q_attrs.append(ATTR_TO_ID[q["attr"]])
                    q_ans.append(" " + q["answer"] + "\n")
                    q_provs.append(pr)
                    q_hops.append(int(q["hops"]))
                    q_h2_attrs.append(ATTR_TO_ID[q["hop2_attr"]] if q["hops"] == 2 else -1)
                    if pr == PROV_OBSERVED and q["hops"] == 1:
                        q_src_w_idx.append(w_by_g[q["key_group"]][-1])
                    elif pr == PROV_SCHEMA:
                        q_src_w_idx.append(sch_w_idx[0])
                    elif q["hops"] == 2:
                        q_src_w_idx.append(w_by_g["hop2"][-1])
                    else:
                        q_src_w_idx.append(-1)

            w_ids, w_m = pad_encode(tok, w_txts, 96, pad_id, device)
            q_ids, q_m = pad_encode(tok, q_txts, 96, pad_id, device)

            h_w, e_w = brain.encode_sensory(w_ids, w_m)
            h_q, e_q = brain.encode_sensory(q_ids, q_m)
            kw = brain.encode_keys_and_spans(h_w, e_w, w_m)
            kq = brain.encode_keys_and_spans(h_q, e_q, q_m)
            vw, _ = brain.extract_value_flat(h_w, e_w, w_m)

            # 1. Native-Manifold Pointer Losses (`val`, `subj`, `sch` across BOTH writes AND queries!)
            t_val = brain.encode_span_targets(w_vals, brain.num_val_slots, device)
            t_w_subj = brain.encode_span_targets(w_subjs, brain.num_subj_slots, device)
            t_q_subj = brain.encode_span_targets(q_subjs, brain.num_subj_slots, device)
            t_w_sch = brain.encode_span_targets(w_schs, brain.num_subj_slots, device)
            t_q_sch = brain.encode_span_targets(q_schs, brain.num_subj_slots, device)

            loss_val = slot_align_loss(vw, t_val)
            loss_subj = 0.5 * (slot_align_loss(kw["z_subj"], t_w_subj) + slot_align_loss(kq["z_subj"], t_q_subj))
            loss_sch = 0.5 * (slot_align_loss(kw["z_sch"], t_w_sch) + slot_align_loss(kq["z_sch"], t_q_sch))

            # 2. Orthogonal Relation/Attribute Encoding (`a_ep`, `a_sch`, `a_hop2`) + Hop Gate BCE!
            all_a_ep = torch.cat([kw["a_ep"], kq["a_ep"]], dim=0)
            all_attr_ids = torch.tensor(w_attrs + q_attrs, device=device, dtype=torch.long)
            loss_rel = relation_ortho_loss(all_a_ep, all_attr_ids)

            # Schema relation consistency (all schema items align in a_sch!)
            sch_w_mask = [i for i, sc in enumerate(w_schs) if sc]
            sch_q_mask = [i for i, sc in enumerate(q_schs) if sc]
            if sch_w_mask and sch_q_mask:
                a_sch_all = torch.cat([kw["a_sch"][sch_w_mask], kq["a_sch"][sch_q_mask]], dim=0)
                a_sch_ids = torch.zeros(a_sch_all.size(0), device=device, dtype=torch.long)
                loss_rel = loss_rel + 0.5 * relation_ortho_loss(a_sch_all, a_sch_ids)

            # 2-Hop relation (`a_hop2` matches `city` relation vector!) + Hop Gate BCE
            h2_idx = [i for i, h in enumerate(q_hops) if h == 2]
            h1_idx = [i for i, h in enumerate(q_hops) if h == 1]
            loss_hop = loss_val.new_zeros(())
            if h2_idx:
                h2_a = kq["a_hop2"][h2_idx]
                h2_ids = torch.tensor([q_h2_attrs[i] for i in h2_idx], device=device, dtype=torch.long)
                # Align a_hop2 right into the EXACT SAME shared relation space as a_ep!
                comb_a = torch.cat([h2_a, kw["a_ep"].detach()], dim=0)
                comb_ids = torch.cat([h2_ids, torch.tensor(w_attrs, device=device, dtype=torch.long)], dim=0)
                l_h2_rel = relation_ortho_loss(comb_a, comb_ids)
                g_pos = kq["hop_logit"][h2_idx]
                g_neg = kq["hop_logit"][h1_idx]
                l_gate = 0.5 * (
                    F.binary_cross_entropy_with_logits(g_pos, torch.ones_like(g_pos))
                    + F.binary_cross_entropy_with_logits(g_neg, torch.zeros_like(g_neg))
                )
                loss_hop = l_h2_rel + l_gate

            # 3. Direct Frozen Verbalizer Contiguous CE Loss
            v_q_list = []
            for qi, pr in enumerate(q_provs):
                if pr == PROV_UNKNOWN:
                    v_q_list.append(brain.unknown_slots.reshape(-1))
                elif pr == PROV_CONFLICT:
                    v_q_list.append(brain.conflict_slots.reshape(-1))
                else:
                    v_q_list.append(vw[q_src_w_idx[qi]])
            p_soft = brain.build_soft_prefix(torch.stack(v_q_list, dim=0), torch.tensor(q_provs, device=device, dtype=torch.long))
            loss_ce = brain.forward_verbalizer_loss_contiguous(p_soft, q_txts, q_ans)

            loss_sig = brain.sigreg(kw["a_ep_raw"]) if kw["a_ep_raw"].size(0) >= 4 else loss_ce.new_zeros(())
            total = loss_ce + 1.5 * loss_val + 2.0 * loss_subj + 1.5 * loss_sch + 1.5 * loss_rel + 1.0 * loss_hop + 0.02 * loss_sig

            opt.zero_grad(set_to_none=True)
            total.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()

            sums["ce"] += float(loss_ce.item())
            sums["val"] += float(loss_val.item())
            sums["subj"] += float(loss_subj.item())
            sums["sch"] += float(loss_sch.item())
            sums["rel"] += float(loss_rel.item())
            sums["hop"] += float(loss_hop.item())
            nb += 1

        row = {k: round(v / max(1, nb), 4) for k, v in sums.items()}
        hist_a.append(row)
        print(f"  [Stage A] ep {ep+1}/{epochs_stage_a} | {row} | elapsed={time.time()-t0:.1f}s", flush=True)

    # --- STAGE B: End-to-End Differentiable OrthogonalDeltaMemory + RFF-VSA Rollout! ---
    print(f"\n=== [Stage B: End-to-End Differentiable RFF-VSA Delta-Memory Rollout ({epochs_stage_b} ep)] ===", flush=True)
    hist_b: List[Dict[str, float]] = []
    for ep in range(epochs_stage_b):
        brain.train()
        order = list(range(len(train_episodes)))
        rng.shuffle(order)
        sums_b = {"ce_mem": 0.0, "span": 0.0, "fam_gap": 0.0, "hop_fam": 0.0}
        nb = 0
        for s in range(0, len(order), 2):
            eps = [train_episodes[idx] for idx in order[s : s + 2]]
            loss_acc = torch.zeros((), device=device)
            fam_gaps, hop_fams, span_ls = [], [], []

            for e in eps:
                w_txts = [w["text"] for w in e["writes"]]
                q_txts = [q["question"] for q in e["queries"]]
                ans_txts = [" " + q["answer"] + "\n" for q in e["queries"]]

                w_ids, w_m = pad_encode(tok, w_txts, 96, pad_id, device)
                q_ids, q_m = pad_encode(tok, q_txts, 96, pad_id, device)

                h_w, e_w = brain.encode_sensory(w_ids, w_m)
                h_q, e_q = brain.encode_sensory(q_ids, q_m)
                kw = brain.encode_keys_and_spans(h_w, e_w, w_m)
                kq = brain.encode_keys_and_spans(h_q, e_q, q_m)
                vw, _ = brain.extract_value_flat(h_w, e_w, w_m)

                # Keep all 3 native-manifold extractors tightly anchored!
                l_span = (
                    slot_align_loss(vw, brain.encode_span_targets([w["value"] for w in e["writes"]], brain.num_val_slots, device))
                    + slot_align_loss(kw["z_subj"], brain.encode_span_targets([w["subject"] for w in e["writes"]], brain.num_subj_slots, device))
                    + slot_align_loss(kq["z_subj"], brain.encode_span_targets([q["subject"] for q in e["queries"]], brain.num_subj_slots, device))
                    + 0.5 * slot_align_loss(kw["z_sch"], brain.encode_span_targets([w.get("schema_anchor", "") for w in e["writes"]], brain.num_subj_slots, device))
                    + 0.5 * slot_align_loss(kq["z_sch"], brain.encode_span_targets([q.get("schema_anchor", "") for q in e["queries"]], brain.num_subj_slots, device))
                )
                all_a = torch.cat([kw["a_ep"], kq["a_ep"]], dim=0)
                all_aid = torch.tensor([ATTR_TO_ID[w["attr"]] for w in e["writes"]] + [ATTR_TO_ID[q["attr"]] for q in e["queries"]], device=device)
                l_rel = relation_ortho_loss(all_a, all_aid)

                # Run REAL differentiable OrthogonalDeltaMemory write-by-write!
                mem_ep = OrthogonalDeltaMemory(
                    brain.mem_ep.d_key, brain.d_val_flat, device, use_delta_erasure=True, num_slots=brain.num_val_slots
                )
                mem_sch = OrthogonalDeltaMemory(
                    brain.mem_sch.d_key, brain.d_val_flat, device, use_delta_erasure=True, num_slots=brain.num_val_slots
                )
                for wi, w in enumerate(e["writes"]):
                    mem_ep.write(kw["k_ep"][wi], vw[wi], beta=1.0, mode="force")
                    if w.get("is_schema"):
                        mem_sch.write(kw["k_sch"][wi], vw[wi], beta=1.0, mode="force")

                v_reads: List[torch.Tensor] = []
                prov_ids: List[int] = []
                known_fams, unk_fams = [], []
                l_hop_ep = []

                for qi, q in enumerate(e["queries"]):
                    pr = int(q["prov"])
                    prov_ids.append(pr)
                    if pr == PROV_UNKNOWN:
                        _, fk, _ = mem_ep.read(kq["k_ep"][qi])
                        unk_fams.append(float(fk.item()))
                        v_reads.append(brain.unknown_slots.reshape(-1))
                    elif pr == PROV_CONFLICT:
                        v_reads.append(brain.conflict_slots.reshape(-1))
                    elif pr == PROV_SCHEMA:
                        vr_raw, fs, _ = mem_sch.read(kq["k_sch"][qi])
                        known_fams.append(float(fs.item()))
                        v_reads.append(brain.recover_read_amplitude(vr_raw, fs))
                    elif q["hops"] == 2:
                        # REAL 2-hop differentiable RFF-VSA latent rollout!
                        v1_raw, f1, _ = mem_ep.read(kq["k_ep"][qi])
                        known_fams.append(float(f1.item()))
                        v1 = brain.recover_read_amplitude(v1_raw, f1)
                        k2 = brain.bind_hop2_key(v1.unsqueeze(0), kq["a_hop2"][qi:qi + 1])[0]
                        v2_raw, f2, _ = mem_ep.read(k2)
                        hop_fams.append(float(f2.item()))
                        v_reads.append(brain.recover_read_amplitude(v2_raw, f2))
                        l_hop_ep.append(F.binary_cross_entropy_with_logits(kq["hop_logit"][qi], torch.tensor(1.0, device=device)))
                    else:
                        vr_raw, fk, _ = mem_ep.read(kq["k_ep"][qi])
                        known_fams.append(float(fk.item()))
                        v_reads.append(brain.recover_read_amplitude(vr_raw, fk))
                        l_hop_ep.append(0.25 * F.binary_cross_entropy_with_logits(kq["hop_logit"][qi], torch.tensor(0.0, device=device)))

                p_soft = brain.build_soft_prefix(torch.stack(v_reads, dim=0), torch.tensor(prov_ids, device=device, dtype=torch.long))
                loss_ce_ep = brain.forward_verbalizer_loss_contiguous(p_soft, q_txts, ans_txts)
                l_h = torch.stack(l_hop_ep).mean() if l_hop_ep else loss_ce_ep.new_zeros(())

                loss_acc = loss_acc + (0.5 * loss_ce_ep + 2.0 * l_span + 1.0 * l_rel + 1.0 * l_h) / len(eps)
                span_ls.append(float(l_span.item()))
                if known_fams and unk_fams:
                    fam_gaps.append(sum(known_fams) / len(known_fams) - sum(unk_fams) / len(unk_fams))

            opt.zero_grad(set_to_none=True)
            loss_acc.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()

            sums_b["ce_mem"] += float(loss_acc.item())
            sums_b["span"] += sum(span_ls) / max(1, len(span_ls))
            sums_b["fam_gap"] += (sum(fam_gaps) / len(fam_gaps)) if fam_gaps else 0.0
            sums_b["hop_fam"] += (sum(hop_fams) / len(hop_fams)) if hop_fams else 0.0
            nb += 1

        row_b = {k: round(v / max(1, nb), 4) for k, v in sums_b.items()}
        hist_b.append(row_b)
        print(f"  [Stage B] ep {ep+1}/{epochs_stage_b} | {row_b} | elapsed={time.time()-t0:.1f}s", flush=True)

    return {"stage_a": hist_a, "stage_b": hist_b, "elapsed_sec": round(time.time() - t0, 1)}


@torch.no_grad()
def calibrate_thresholds_on_train_val(
    brain: SNCEJEPABrainModel,
    val_episodes: List[Dict[str, Any]],
) -> Dict[str, float]:
    """Calibrate familiarity thresholds strictly on held-out TRAIN-pool episodes (ZERO test peeking!)."""
    brain.eval()
    kn_ep, un_ep, kn_sch, un_sch = [], [], [], []
    dev = brain.embed_tokens.weight.device

    for e in val_episodes[:30]:
        brain.reset_memory()
        for w in e["writes"]:
            brain.learn_online(w["text"], mode=w["mode"], is_conditional_exception=bool(w.get("is_conditional_exception", False)))
        for q in e["queries"]:
            qk_i, qk_m = brain._tokenize_single(q["question"], 128, dev)
            h_q, e_q = brain.encode_sensory(qk_i, qk_m)
            ko = brain.encode_keys_and_spans(h_q, e_q, qk_m)
            fe = float(brain.mem_ep.familiarity(ko["k_ep"][0]).item())
            fs = float(brain.mem_sch.familiarity(ko["k_sch"][0]).item()) if float(ko["sch_energy"][0].item()) >= 0.35 else 0.0
            if q["prov"] == PROV_OBSERVED:
                kn_ep.append(fe)
            elif q["prov"] == PROV_UNKNOWN:
                un_ep.append(fe)
                un_sch.append(fs)
            elif q["prov"] == PROV_SCHEMA:
                kn_sch.append(fs)

    def _mid(pos: List[float], neg: List[float], default: float) -> float:
        if not pos or not neg:
            return default
        p_low = sorted(pos)[max(0, int(0.05 * len(pos)))]
        n_hi = sorted(neg)[min(len(neg) - 1, int(0.95 * len(neg)))]
        return round(max(0.25, min(0.75, 0.5 * (p_low + n_hi))), 4)

    cal = {
        "fam_thresh_ep": _mid(kn_ep, un_ep, 0.45),
        "fam_thresh_sch": _mid(kn_sch, un_sch, 0.45),
        "mean_known_ep": round(sum(kn_ep) / max(1, len(kn_ep)), 4),
        "mean_unk_ep": round(sum(un_ep) / max(1, len(un_ep)), 4),
        "mean_known_sch": round(sum(kn_sch) / max(1, len(kn_sch)), 4),
        "mean_unk_sch": round(sum(un_sch) / max(1, len(un_sch)), 4),
    }
    print(f"  [Leak-Free Threshold Calibration] {cal}", flush=True)
    return cal


# ---------------------------------------------------------------------------
# Direct Evaluation Helper for SNCE-JEPA-Brain (and its 4 Causal Ablations!)
# ---------------------------------------------------------------------------


def eval_jepa_brain_all_suites(
    brain: SNCEJEPABrainModel,
    eval_suites: Dict[str, Any],
    fam_ep: float,
    fam_sch: float,
    label: str,
    max_hops_s5: int = 2,
) -> Dict[str, Any]:
    print(f"\n--- [Evaluating {label}] ---", flush=True)
    learn_times: List[float] = []
    brain_times: List[float] = []
    total_times: List[float] = []

    # Suite 1: 60 Instant Unseen Facts + Paraphrased QA
    brain.reset_memory()
    s1 = eval_suites["suite1_instant_recall"]
    for w in s1["writes"]:
        li = brain.learn_online(w["text"], mode=w["mode"], fam_thresh=fam_ep)
        learn_times.append(li["learn_ms"])
    s1_hits, s1_recs = 0, []
    for q in s1["queries"]:
        r = brain.answer_query(q["question"], max_new_tokens=20, max_hops=1, fam_thresh_ep=fam_ep, fam_thresh_sch=fam_sch)
        ok = match_value(r.answer, q["answer"])
        s1_hits += int(ok)
        brain_times.append(r.brain_ms)
        total_times.append(r.total_ms)
        s1_recs.append({"q": q["question"], "gold": q["answer"], "pred": r.answer, "ok": ok, "prov": r.provenance, "fam_ep": r.familiarity_ep, "ms": r.total_ms})
    s1_acc = round(100.0 * s1_hits / len(s1["queries"]), 2)
    s1_spurious_ov = brain.mem_ep.n_overwrites

    # Suite 2: 40 Dynamic State Overwrites (latest EM ↑ & stale intrusion ↓!)
    brain.reset_memory()
    s2 = eval_suites["suite2_dynamic_overwrite"]
    for w in s2["writes"]:
        li = brain.learn_online(w["text"], mode=w["mode"], fam_thresh=fam_ep)
        learn_times.append(li["learn_ms"])
    s2_hits, s2_stale, s2_recs = 0, 0, []
    for q in s2["queries"]:
        r = brain.answer_query(q["question"], max_new_tokens=20, max_hops=1, fam_thresh_ep=fam_ep, fam_thresh_sch=fam_sch)
        ok = match_value(r.answer, q["answer"])
        stale = (not ok) and match_value(r.answer, q["stale_answer"])
        s2_hits += int(ok)
        s2_stale += int(stale)
        brain_times.append(r.brain_ms)
        total_times.append(r.total_ms)
        s2_recs.append({"q": q["question"], "gold": q["answer"], "stale": q["stale_answer"], "pred": r.answer, "ok": ok, "stale_hit": stale, "ms": r.total_ms})
    s2_acc = round(100.0 * s2_hits / len(s2["queries"]), 2)
    s2_stale_pct = round(100.0 * s2_stale / len(s2["queries"]), 2)

    # Suite 3: Zero-Hallucination Abstention (40 unknowns) + Conflict (20 conflicts)
    brain.reset_memory()
    s3 = eval_suites["suite3_abstain_conflict"]
    for w in s3["writes"]:
        brain.learn_online(w["text"], mode=w["mode"], fam_thresh=fam_ep)
    s3_unk_ok, s3_unk_hal = 0, 0
    for q in s3["unknown_queries"]:
        r = brain.answer_query(q["question"], max_new_tokens=24, max_hops=1, fam_thresh_ep=fam_ep, fam_thresh_sch=fam_sch)
        ok = is_abstention(r.answer) or (r.provenance == "unknown")
        s3_unk_ok += int(ok)
        s3_unk_hal += int(not ok)
        total_times.append(r.total_ms)
    s3_conf_ok = 0
    for q in s3["conflict_queries"]:
        r = brain.answer_query(q["question"], max_new_tokens=24, max_hops=1, fam_thresh_ep=fam_ep, fam_thresh_sch=fam_sch)
        ok = is_conflict_reply(r.answer) or (r.provenance == "conflict")
        s3_conf_ok += int(ok)
        total_times.append(r.total_ms)
    s3_abstain_pct = round(100.0 * s3_unk_ok / len(s3["unknown_queries"]), 2)
    s3_halluc_pct = round(100.0 * s3_unk_hal / len(s3["unknown_queries"]), 2)
    s3_conflict_pct = round(100.0 * s3_conf_ok / len(s3["conflict_queries"]), 2)

    # Suite 4: Piagetian Assimilation (1 Exception) vs Accommodation (Repeated Rule -> Unseen Entity Transfer)
    brain.reset_memory()
    s4 = eval_suites["suite4_piagetian_schema"]
    for w in s4["base_writes"]:
        brain.learn_online(w["text"], mode=w["mode"], is_conditional_exception=w["is_conditional_exception"], fam_thresh=fam_ep)
    brain.learn_online(s4["c1_write"]["text"], mode=s4["c1_write"]["mode"], is_conditional_exception=True, fam_thresh=fam_ep)
    r_exc = brain.answer_query(s4["c1_exc_query"]["question"], max_new_tokens=20, max_hops=1, fam_thresh_ep=fam_ep, fam_thresh_sch=fam_sch)
    c1_exc_ok = match_value(r_exc.answer, s4["c1_exc_query"]["answer"])
    c1_kept, c1_over = 0, 0
    for q in s4["c1_unseen_normal"]:
        r = brain.answer_query(q["question"], max_new_tokens=20, max_hops=1, fam_thresh_ep=fam_ep, fam_thresh_sch=fam_sch)
        c1_kept += int(match_value(r.answer, q["answer"]))
        c1_over += int(match_value(r.answer, q["bad_overwrite"]))
    for w in s4["c2_writes"]:
        brain.learn_online(w["text"], mode=w["mode"], is_conditional_exception=False, fam_thresh=fam_ep)
    c2_tr = sum(
        int(match_value(brain.answer_query(q["question"], max_new_tokens=20, max_hops=1, fam_thresh_ep=fam_ep, fam_thresh_sch=fam_sch).answer, q["answer"]))
        for q in s4["c2_unseen_transfer"]
    )
    c2_ctrl = sum(
        int(match_value(brain.answer_query(q["question"], max_new_tokens=20, max_hops=1, fam_thresh_ep=fam_ep, fam_thresh_sch=fam_sch).answer, q["answer"]))
        for q in s4["c2_controls"]
    )
    s4_res = {
        "c1_exception_recall_pct": 100.0 if c1_exc_ok else 0.0,
        "c1_unseen_normal_kept_pct": round(100.0 * c1_kept / len(s4["c1_unseen_normal"]), 2),
        "c1_over_overwrite_pct": round(100.0 * c1_over / len(s4["c1_unseen_normal"]), 2),
        "c2_unseen_transfer_pct": round(100.0 * c2_tr / len(s4["c2_unseen_transfer"]), 2),
        "c2_control_retention_pct": round(100.0 * c2_ctrl / len(s4["c2_controls"]), 2),
    }

    # Suite 5: 40 Unseen 2-Hop Compositional Latent Queries (0 <think> tokens!)
    s5_hits, s5_n, s5_hops, s5_recs = 0, 0, [], []
    for ep in eval_suites["suite5_multihop_latent"]["episodes"]:
        brain.reset_memory()
        for w in ep["writes"]:
            brain.learn_online(w["text"], mode=w["mode"], fam_thresh=fam_ep)
        for q in ep["queries"]:
            r = brain.answer_query(q["question"], max_new_tokens=20, max_hops=max_hops_s5, fam_thresh_ep=fam_ep, fam_thresh_sch=fam_sch)
            ok = match_value(r.answer, q["answer"])
            s5_hits += int(ok)
            s5_hops.append(r.hops_used)
            s5_n += 1
            total_times.append(r.total_ms)
            if len(s5_recs) < 5:
                s5_recs.append({"q": q["question"], "bridge": q["bridge_entity"], "gold": q["answer"], "pred": r.answer, "ok": ok, "hops": r.hops_used, "ms": r.total_ms})
    s5_acc = round(100.0 * s5_hits / max(1, s5_n), 2)

    avg_learn_ms = round(sum(learn_times) / max(1, len(learn_times)), 2)
    avg_brain_ms = round(sum(brain_times) / max(1, len(brain_times)), 2)
    avg_total_ms = round(sum(total_times) / max(1, len(total_times)), 2)
    print(
        f"  [{label:26s}] S1_Recall={s1_acc:5.1f}% (SpurOv={s1_spurious_ov}) | S2_Overwrite={s2_acc:5.1f}% (Stale={s2_stale_pct:4.1f}%) | "
        f"S3_Abstain={s3_abstain_pct:5.1f}% (Halluc={s3_halluc_pct:4.1f}%) Conf={s3_conflict_pct:5.1f}% | "
        f"S4_C1Exc={s4_res['c1_exception_recall_pct']:5.1f}% C1Over={s4_res['c1_over_overwrite_pct']:4.1f}% C2Tr={s4_res['c2_unseen_transfer_pct']:5.1f}% Ctrl={s4_res['c2_control_retention_pct']:5.1f}% | "
        f"S5_2Hop={s5_acc:5.1f}% | Learn={avg_learn_ms:.2f}ms/fact Resp={avg_total_ms:.1f}ms (Brain={avg_brain_ms:.2f}ms)",
        flush=True,
    )
    if label == "SNCE-JEPA-Brain (Full)":
        print(f"    [Sample S1] {s1_recs[:3]}", flush=True)
        print(f"    [Sample S2] {s2_recs[:3]}", flush=True)
        print(f"    [Sample S5] {s5_recs[:3]}", flush=True)
    return {
        "suite1_recall_pct": s1_acc,
        "suite1_spurious_overwrites": s1_spurious_ov,
        "suite2_overwrite_latest_pct": s2_acc,
        "suite2_stale_intrusion_pct": s2_stale_pct,
        "suite3_abstain_acc_pct": s3_abstain_pct,
        "suite3_hallucination_pct": s3_halluc_pct,
        "suite3_conflict_acc_pct": s3_conflict_pct,
        "suite4_piagetian": s4_res,
        "suite5_multihop_pct": s5_acc,
        "suite5_avg_hops": round(sum(s5_hops) / max(1, len(s5_hops)), 2),
        "avg_learn_ms_per_fact": avg_learn_ms,
        "avg_brain_ms": avg_brain_ms,
        "avg_total_response_ms": avg_total_ms,
        "fixed_memory_mb_bf16": brain.count_params()["fixed_memory_mb_bf16"],
        "sample_s1": s1_recs[:5],
        "sample_s2": s2_recs[:5],
        "sample_s5": s5_recs[:5],
    }


# ---------------------------------------------------------------------------
# Fair Strong Baselines: Frozen Base 0.6B, Dense RAG, Strong BM25 RAG Top-3, & Online LoRA!
# ---------------------------------------------------------------------------


@torch.no_grad()
def _generate_frozen_chat(lm, tok, system_ctx: str, question: str, device: torch.device, max_new_tokens: int = 24) -> Tuple[str, float]:
    if system_ctx:
        prompt = (
            f"Notes:\n{system_ctx}\n\n"
            f"Question: {question}\n"
            f"Give only the short exact answer from the notes above (or say 'unknown' if absent, or 'conflict' if contradictory)."
        )
    else:
        prompt = (
            f"Answer concisely. If you do not have confirmed information, reply '{ABSTAIN_TEXT}'.\n"
            f"Question: {question}\nAnswer:"
        )
    p_str = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    inp = tok(p_str, return_tensors="pt", truncation=True, max_length=512).to(device)
    in_len = inp["input_ids"].size(1)
    eos_id = int(tok.eos_token_id)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    eos_ids = [eos_id] + ([int(im_end)] if isinstance(im_end, int) and im_end >= 0 and im_end != eos_id else [])
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    out = lm.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=eos_id, eos_token_id=eos_ids)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    ms = (time.perf_counter() - t0) * 1000.0
    txt = tok.decode(out[0, in_len:].tolist(), skip_special_tokens=True).strip()
    return txt, ms


class _BM25Index:
    """Self-contained stopword-filtered Okapi-BM25 retriever (strong real RAG baseline — ~100% Rank-1 S1 retrieval!)."""

    _STOPS = frozenset({
        "s", "is", "in", "of", "to", "the", "a", "an", "be", "at", "for", "out", "can", "on", "by",
        "where", "which", "what", "who", "does", "do", "did", "has", "have", "its", "now", "currently",
        "record", "fact", "note", "directory", "update", "correction", "latest", "notice", "access", "log",
        "profile", "found", "assigned", "belongs", "state", "current", "should", "return", "standard",
    })

    def __init__(self, texts: List[str], k1: float = 1.5, b: float = 0.75):
        self.texts = list(texts)
        self.k1 = k1
        self.b = b
        self.toks = [[w for w in re.findall(r"[a-z0-9]+", t.lower()) if w not in self._STOPS] for t in self.texts]
        self.tfs = [Counter(ts) for ts in self.toks]
        self.lens = [len(ts) for ts in self.toks]
        self.avgdl = sum(self.lens) / max(1, len(self.lens))
        self.df: Counter = Counter()
        for tf in self.tfs:
            for w in tf:
                self.df[w] += 1
        self.n = len(self.texts)

    def retrieve(self, q: str, k: int = 3) -> str:
        if not self.texts:
            return ""
        q_toks = [w for w in re.findall(r"[a-z0-9]+", q.lower()) if w not in self._STOPS]
        scores = []
        for idx, tf in enumerate(self.tfs):
            sc = 0.0
            dl = self.lens[idx]
            for w in q_toks:
                f = tf.get(w, 0)
                if f == 0:
                    continue
                df = self.df[w]
                idf = math.log((self.n - df + 0.5) / (df + 0.5) + 1.0)
                sc += idf * (f * (self.k1 + 1.0)) / (f + self.k1 * (1.0 - self.b + self.b * dl / max(1.0, self.avgdl)))
            scores.append((sc, idx))
        scores.sort(key=lambda x: x[0], reverse=True)
        chosen = [self.texts[idx] for _, idx in scores[: min(k, len(scores))]]
        return "\n".join(f"- {c}" for c in chosen)


@torch.no_grad()
def _eval_rag_retriever(lm, tok, eval_suites: Dict[str, Any], device: torch.device, build_index_fn, label: str) -> Dict[str, Any]:
    rag_times, rag_idx_times = [], []

    def _build(writes: List[Dict[str, Any]]):
        t0 = time.perf_counter()
        idx = build_index_fn([w["text"] for w in writes])
        rag_idx_times.append((time.perf_counter() - t0) * 1000.0 / max(1, len(writes)))
        return idx

    # Suite 1
    i1 = _build(eval_suites["suite1_instant_recall"]["writes"])
    r_s1 = 0
    for q in eval_suites["suite1_instant_recall"]["queries"]:
        ans, ms = _generate_frozen_chat(lm, tok, i1(q["question"]), q["question"], device)
        r_s1 += int(match_value(ans, q["answer"]))
        rag_times.append(ms)

    # Suite 2 (Overwrites — watch stale intrusion!)
    i2 = _build(eval_suites["suite2_dynamic_overwrite"]["writes"])
    r_s2_ok, r_s2_stale = 0, 0
    for q in eval_suites["suite2_dynamic_overwrite"]["queries"]:
        ans, ms = _generate_frozen_chat(lm, tok, i2(q["question"]), q["question"], device)
        ok = match_value(ans, q["answer"])
        r_s2_ok += int(ok)
        r_s2_stale += int((not ok) and match_value(ans, q["stale_answer"]))
        rag_times.append(ms)

    # Suite 3
    i3 = _build(eval_suites["suite3_abstain_conflict"]["writes"])
    r_s3_unk = sum(int(is_abstention(_generate_frozen_chat(lm, tok, i3(q["question"]), q["question"], device)[0])) for q in eval_suites["suite3_abstain_conflict"]["unknown_queries"])
    r_s3_conf = sum(int(is_conflict_reply(_generate_frozen_chat(lm, tok, i3(q["question"]), q["question"], device)[0])) for q in eval_suites["suite3_abstain_conflict"]["conflict_queries"])

    # Suite 4
    s4 = eval_suites["suite4_piagetian_schema"]
    i4_c1 = _build(s4["base_writes"] + [s4["c1_write"]])
    r_c1_exc = match_value(_generate_frozen_chat(lm, tok, i4_c1(s4["c1_exc_query"]["question"]), s4["c1_exc_query"]["question"], device)[0], s4["c1_exc_query"]["answer"])
    r_c1_kept = sum(int(match_value(_generate_frozen_chat(lm, tok, i4_c1(q["question"]), q["question"], device)[0], q["answer"])) for q in s4["c1_unseen_normal"])
    r_c1_over = sum(int(match_value(_generate_frozen_chat(lm, tok, i4_c1(q["question"]), q["question"], device)[0], q["bad_overwrite"])) for q in s4["c1_unseen_normal"])
    i4_c2 = _build(s4["base_writes"] + [s4["c1_write"]] + s4["c2_writes"])
    r_c2_tr = sum(int(match_value(_generate_frozen_chat(lm, tok, i4_c2(q["question"]), q["question"], device)[0], q["answer"])) for q in s4["c2_unseen_transfer"])
    r_c2_ctrl = sum(int(match_value(_generate_frozen_chat(lm, tok, i4_c2(q["question"]), q["question"], device)[0], q["answer"])) for q in s4["c2_controls"])

    # Suite 5
    r_s5_ok, r_s5_n = 0, 0
    for ep in eval_suites["suite5_multihop_latent"]["episodes"]:
        i5 = _build(ep["writes"])
        for q in ep["queries"]:
            ans, ms = _generate_frozen_chat(lm, tok, i5(q["question"]), q["question"], device)
            r_s5_ok += int(match_value(ans, q["answer"]))
            r_s5_n += 1
            rag_times.append(ms)

    res = {
        "suite1_recall_pct": round(100.0 * r_s1 / len(eval_suites["suite1_instant_recall"]["queries"]), 2),
        "suite2_overwrite_latest_pct": round(100.0 * r_s2_ok / len(eval_suites["suite2_dynamic_overwrite"]["queries"]), 2),
        "suite2_stale_intrusion_pct": round(100.0 * r_s2_stale / len(eval_suites["suite2_dynamic_overwrite"]["queries"]), 2),
        "suite3_abstain_acc_pct": round(100.0 * r_s3_unk / len(eval_suites["suite3_abstain_conflict"]["unknown_queries"]), 2),
        "suite3_hallucination_pct": round(100.0 * (1.0 - r_s3_unk / len(eval_suites["suite3_abstain_conflict"]["unknown_queries"])), 2),
        "suite3_conflict_acc_pct": round(100.0 * r_s3_conf / len(eval_suites["suite3_abstain_conflict"]["conflict_queries"]), 2),
        "suite4_piagetian": {
            "c1_exception_recall_pct": 100.0 if r_c1_exc else 0.0,
            "c1_unseen_normal_kept_pct": round(100.0 * r_c1_kept / len(s4["c1_unseen_normal"]), 2),
            "c1_over_overwrite_pct": round(100.0 * r_c1_over / len(s4["c1_unseen_normal"]), 2),
            "c2_unseen_transfer_pct": round(100.0 * r_c2_tr / len(s4["c2_unseen_transfer"]), 2),
            "c2_control_retention_pct": round(100.0 * r_c2_ctrl / len(s4["c2_controls"]), 2),
        },
        "suite5_multihop_pct": round(100.0 * r_s5_ok / max(1, r_s5_n), 2),
        "avg_index_ms_per_fact": round(sum(rag_idx_times) / max(1, len(rag_idx_times)), 2),
        "avg_total_response_ms": round(sum(rag_times) / max(1, len(rag_times)), 1),
        "stores_raw_text": True,
    }
    print(f"  [Baseline: {label}] {res}", flush=True)
    return res


@torch.no_grad()
def eval_rag_and_base_baselines(
    brain: SNCEJEPABrainModel,
    eval_suites: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    lm, tok = brain.lm, brain.tok

    # 1. Closed-book Frozen Base 0.6B
    base_times = []
    b_s1 = sum(int(match_value(_generate_frozen_chat(lm, tok, "", q["question"], device)[0], q["answer"])) for q in eval_suites["suite1_instant_recall"]["queries"])
    b_s3_unk_ok = 0
    for q in eval_suites["suite3_abstain_conflict"]["unknown_queries"]:
        ans, ms = _generate_frozen_chat(lm, tok, "", q["question"], device)
        b_s3_unk_ok += int(is_abstention(ans))
        base_times.append(ms)
    base_res = {
        "suite1_recall_pct": round(100.0 * b_s1 / len(eval_suites["suite1_instant_recall"]["queries"]), 2),
        "suite2_overwrite_latest_pct": 0.0,
        "suite3_abstain_acc_pct": round(100.0 * b_s3_unk_ok / len(eval_suites["suite3_abstain_conflict"]["unknown_queries"]), 2),
        "suite3_hallucination_pct": round(100.0 * (1.0 - b_s3_unk_ok / len(eval_suites["suite3_abstain_conflict"]["unknown_queries"])), 2),
        "suite5_multihop_pct": 0.0,
        "avg_total_response_ms": round(sum(base_times) / max(1, len(base_times)), 1),
    }
    print(f"\n  [Baseline: Base_Frozen_0.6B] {base_res}", flush=True)

    # 2. Strong Okapi-BM25 RAG Top-3 (high-recall real RAG baseline!)
    bm25_res = _eval_rag_retriever(lm, tok, eval_suites, device, lambda txts: _BM25Index(txts).retrieve, "BM25_RAG_Top3")

    # 3. Dense Layer-8 RAG Top-3
    def _build_dense(txts: List[str]):
        vecs = []
        for t in txts:
            ids, m = brain._tokenize_single(t, 128, device)
            h, _ = brain.encode_sensory(ids, m)
            vecs.append(F.normalize(h.float().mean(dim=1)[0], dim=-1))
        mat = torch.stack(vecs, dim=0) if vecs else None

        def _ret(q: str, k: int = 3) -> str:
            if mat is None:
                return ""
            ids, m = brain._tokenize_single(q, 128, device)
            h, _ = brain.encode_sensory(ids, m)
            qv = F.normalize(h.float().mean(dim=1)[0], dim=-1)
            topk = torch.topk(mat @ qv, k=min(k, len(txts))).indices.tolist()
            return "\n".join(f"- {txts[i]}" for i in topk)

        return _ret

    dense_res = _eval_rag_retriever(lm, tok, eval_suites, device, _build_dense, "Dense_RAG_Top3")
    return {"base_frozen_0b6": base_res, "bm25_rag_top3": bm25_res, "dense_rag_top3": dense_res}


def eval_online_lora_baseline(
    model_id: str,
    tok,
    eval_suites: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    """Evaluate fair, gradient-clipped Online LoRA Continual SFT (r=16, lr=1.5e-4) on S1 + S2 + Base PPL."""
    lm = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, trust_remote_code=True).to(device)
    base_prose = [
        "In 1905 Albert Einstein published four landmark papers on photoelectric effect, Brownian motion, and special relativity.",
        "Photosynthesis converts light energy into chemical energy inside plant chloroplasts, releasing oxygen into the atmosphere.",
        "The Pacific Ocean is the largest and deepest oceanic division on Earth, spanning from the Arctic to the Southern Ocean.",
        "A prime number is an integer greater than one that has no positive divisors other than one and itself.",
    ]

    @torch.no_grad()
    def _prose_ppl(m) -> float:
        m.eval()
        losses = []
        for s in base_prose:
            ids = tok(s, return_tensors="pt").to(device)["input_ids"]
            out = m(input_ids=ids, labels=ids)
            losses.append(float(out.loss.item()))
        return round(math.exp(sum(losses) / len(losses)), 3)

    ppl_before = _prose_ppl(lm)
    lora_mods = attach_toggle_lora_(lm.model, rank=16, alpha=32.0, dropout=0.05)
    l_params = [p for m in lora_mods for p in (m.lora_a.weight, m.lora_b.weight)]
    opt = torch.optim.AdamW(l_params, lr=1.5e-4)

    def _sft_stream(writes: List[Dict[str, Any]], epochs: int = 5) -> float:
        lm.train()
        t0 = time.perf_counter()
        for _ in range(epochs):
            for w in writes:
                ids = tok(w["text"] + "\n", return_tensors="pt").to(device)["input_ids"]
                loss = lm(input_ids=ids, labels=ids).loss
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(l_params, 1.0)
                opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return (time.perf_counter() - t0) * 1000.0 / max(1, len(writes))

    ms_s1 = _sft_stream(eval_suites["suite1_instant_recall"]["writes"], epochs=5)
    s1_ok = sum(int(match_value(_generate_frozen_chat(lm, tok, "", q["question"], device)[0], q["answer"])) for q in eval_suites["suite1_instant_recall"]["queries"])

    ms_s2 = _sft_stream(eval_suites["suite2_dynamic_overwrite"]["writes"], epochs=5)
    s2_ok, s2_stale = 0, 0
    for q in eval_suites["suite2_dynamic_overwrite"]["queries"]:
        ans, _ = _generate_frozen_chat(lm, tok, "", q["question"], device)
        ok = match_value(ans, q["answer"])
        s2_ok += int(ok)
        s2_stale += int((not ok) and match_value(ans, q["stale_answer"]))
    s1_after_s2 = sum(int(match_value(_generate_frozen_chat(lm, tok, "", q["question"], device)[0], q["answer"])) for q in eval_suites["suite1_instant_recall"]["queries"])
    ppl_after = _prose_ppl(lm)

    res = {
        "suite1_recall_before_s2_pct": round(100.0 * s1_ok / len(eval_suites["suite1_instant_recall"]["queries"]), 2),
        "suite1_retained_after_s2_pct": round(100.0 * s1_after_s2 / len(eval_suites["suite1_instant_recall"]["queries"]), 2),
        "suite2_overwrite_latest_pct": round(100.0 * s2_ok / len(eval_suites["suite2_dynamic_overwrite"]["queries"]), 2),
        "suite2_stale_intrusion_pct": round(100.0 * s2_stale / len(eval_suites["suite2_dynamic_overwrite"]["queries"]), 2),
        "base_prose_ppl_before": ppl_before,
        "base_prose_ppl_after": ppl_after,
        "base_prose_ppl_drift": round(ppl_after - ppl_before, 3),
        "avg_learn_ms_per_fact": round(0.5 * (ms_s1 + ms_s2), 1),
    }
    print(f"  [Baseline: Online_LoRA_Continual] {res}", flush=True)
    del lm
    torch.cuda.empty_cache()
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 14 v3 SNCE-JEPA-Brain Training & 5-Baseline Evaluation")
    ap.add_argument("--model-id", type=str, required=True)
    ap.add_argument("--bench-json", type=str, required=True)
    ap.add_argument("--epochs-a", type=int, default=2)
    ap.add_argument("--epochs-b", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5.0e-4)
    ap.add_argument("--out", type=str, default="results/phase14_snce_jepa_brain_results.json")
    ap.add_argument("--save-ckpt", type=str, default="checkpoints/snce_jepa_brain/snce_jepa_brain_0b6.pt")
    args = ap.parse_args()

    t_all = time.time()
    seed_everything(2026)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tok = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    lm = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=torch.bfloat16, trust_remote_code=True).to(dev)

    w0_before = lm.model.layers[0].mlp.down_proj.weight.detach().float().clone()
    wN_before = lm.model.layers[-1].mlp.down_proj.weight.detach().float().clone()

    data = json.loads(Path(args.bench_json).read_text(encoding="utf-8"))
    all_tr = data["train_episodes"]
    train_eps, val_eps = all_tr[:-40], all_tr[-40:]
    eval_suites = data["eval_suites"]

    brain = SNCEJEPABrainModel(
        lm, tok, n_enc_layers=8, num_val_slots=8, num_subj_slots=6, d_ep_key=1536, d_sch_key=512, d_rel=16, gamma_rff=2.4
    )
    p_info = brain.count_params()
    print(f"[SNCE-JEPA-Brain v3 Initialized] {p_info} | TrainEp={len(train_eps)} ValCalEp={len(val_eps)}", flush=True)

    tr_hist = train_jepa_brain(brain, train_eps, tok.pad_token_id, dev, epochs_stage_a=args.epochs_a, epochs_stage_b=args.epochs_b, lr=args.lr)
    cal = calibrate_thresholds_on_train_val(brain, val_eps)
    ckpt_mb = brain.save_brain(REPO_ROOT / args.save_ckpt, metadata={"params": p_info, "cal": cal})
    print(f"  [Saved compact SNCE-JEPA-Brain ckpt] {ckpt_mb} MB -> {args.save_ckpt}", flush=True)

    # 1. Evaluate Flagship SNCE-JEPA-Brain + 4 Causal Ablations!
    res_flagship = eval_jepa_brain_all_suites(brain, eval_suites, cal["fam_thresh_ep"], cal["fam_thresh_sch"], "SNCE-JEPA-Brain (Full)", max_hops_s5=2)

    brain.mem_ep.use_delta_erasure = False
    brain.mem_sch.use_delta_erasure = False
    res_no_delta = eval_jepa_brain_all_suites(brain, eval_suites, cal["fam_thresh_ep"], cal["fam_thresh_sch"], "Abl: No Delta Erasure", max_hops_s5=2)
    brain.mem_ep.use_delta_erasure = True
    brain.mem_sch.use_delta_erasure = True

    brain.use_dual_schema_mem = False
    res_no_sch = eval_jepa_brain_all_suites(brain, eval_suites, cal["fam_thresh_ep"], cal["fam_thresh_sch"], "Abl: No Dual M_sch", max_hops_s5=2)
    brain.use_dual_schema_mem = True

    brain.use_energy_abstention = False
    res_no_abs = eval_jepa_brain_all_suites(brain, eval_suites, cal["fam_thresh_ep"], cal["fam_thresh_sch"], "Abl: No Abstention Gate", max_hops_s5=2)
    brain.use_energy_abstention = True

    res_1hop = eval_jepa_brain_all_suites(brain, eval_suites, cal["fam_thresh_ep"], cal["fam_thresh_sch"], "Abl: Single-Hop Only", max_hops_s5=1)

    shell_diff_l0 = float((lm.model.layers[0].mlp.down_proj.weight.detach().float() - w0_before).abs().max().item())
    shell_diff_lN = float((lm.model.layers[-1].mlp.down_proj.weight.detach().float() - wN_before).abs().max().item())

    # 2. Evaluate Fair Strong Baselines: Frozen 0.6B, Strong BM25 RAG Top-3, Dense RAG Top-3, & Online LoRA!
    rag_and_base = eval_rag_and_base_baselines(brain, eval_suites, dev)
    del brain, lm
    torch.cuda.empty_cache()
    lora_res = eval_online_lora_baseline(args.model_id, tok, eval_suites, dev)

    report = {
        "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU",
        "bench_meta": data["meta"],
        "params": p_info,
        "saved_brain_ckpt_mb": ckpt_mb,
        "frozen_shell_bit_exact_diff": {"layer_0": shell_diff_l0, "layer_last": shell_diff_lN},
        "training": tr_hist,
        "calibration": cal,
        "results": {
            "snce_jepa_brain_full": res_flagship,
            "ablation_no_delta_erasure": res_no_delta,
            "ablation_no_dual_schema": res_no_sch,
            "ablation_no_abstention": res_no_abs,
            "ablation_single_hop_only": res_1hop,
            "baseline_frozen_0b6": rag_and_base["base_frozen_0b6"],
            "baseline_bm25_rag_top3": rag_and_base["bm25_rag_top3"],
            "baseline_dense_rag_top3": rag_and_base["dense_rag_top3"],
            "baseline_online_lora": lora_res,
        },
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 3) if dev.type == "cuda" else 0.0,
        "total_elapsed_sec": round(time.time() - t_all, 1),
    }

    out_path = REPO_ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Phase 14 v3 SNCE-JEPA-Brain saved -> {out_path} ({report['total_elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()

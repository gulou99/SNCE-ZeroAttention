"""Phase 13 Controlled Scientific Evaluation on Remote RTX 6000 Ada:

Part I — Schema Cognition Core Suite (Experiments A, B, C, D × 3 Paired Random Seeds):
  Directly tests whether explicit Schema-Native Factorization (`z_struct ⊥ z_evid` + Entity-Invariant
  JEPA + Decoupled Source Monitoring × Independent Conflict Gate + Piagetian Accommodation Gate)
  causally improves:
    - **Exp A**: Unseen-Entity Renaming & Minimal-Pair Role-Swap Reversal Accuracy
    - **Exp B**: Unseen-Schema Source Monitoring Macro-F1, Independent Conflict Macro-F1 &
                 Default-as-Fact Hallucination Rate (identical 4-choice candidate pool, 0 gold masks!)
    - **Exp C**: Piagetian Assimilation (1 conditional exception -> 0% over-overwrite on unseen entities)
                 vs Accommodation (`m = 1, 2, 4, 8` distinct people -> unseen-entity transfer + control retention)
    - **Exp D**: Cross-Domain Analogical Transfer (Shared Structure vs Vocab/Length-Matched Shuffled Control)
                 on 3 100% unseen industries under BOTH Zero-Cue and Cued evaluation!

Part II — Phase 12b 3-Factor × 3-Seed Independent Ablation on 5 Official Benchmarks (`2,500` items):
  Isolates the 3 previously coupled factors with matched active trainable capacity & exact paired McNemar:
    - `F0_plain_matched_cap` (plain 12L classifier matching exact active trainable params!)
    - `F1_jepa_score_only`   (prediction distance in energy score ONLY, `λ_jepa=0, λ_sigreg=0`)
    - `F2_jepa_align_only`   (auxiliary positive alignment ONLY, `λ_jepa=0.6`, NOT in score)
    - `F3_sigreg_only`       (matched-cap classifier + `SIGReg` ONLY, `λ_sigreg=0.15`)
    - `F4_full_jepa_sigreg`  (all 3 enabled jointly)

Saves full per-item predictions, paired exact McNemar p-values, fixed-gold representation geometry,
and multi-seed mean ± std summaries to `results/phase13_schema_cognition_results.json`.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from snce.jepa import measure_representation_geometry  # noqa: E402
from snce.jepa_understand import SNCEJEPAUnderstandModel  # noqa: E402
from snce.schema_cognition import (  # noqa: E402
    CONFLICT_LABELS,
    SOURCE_LABELS,
    SNCESchemaJEPAEngine,
)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def exact_mcnemar_two_sided(corr_a: Sequence[int], corr_b: Sequence[int]) -> Dict[str, Any]:
    """Overflow-safe exact two-sided binomial McNemar test in log-space (`math.lgamma`)."""
    assert len(corr_a) == len(corr_b)
    b_only = sum(1 for a, b in zip(corr_a, corr_b) if a == 0 and b == 1)
    a_only = sum(1 for a, b in zip(corr_a, corr_b) if a == 1 and b == 0)
    n_disc = a_only + b_only
    if n_disc == 0:
        return {"b_only": 0, "a_only": 0, "n_disc": 0, "p_value": 1.0}
    k = min(a_only, b_only)
    log_half_n = -n_disc * math.log(2.0)
    lg_n1 = math.lgamma(n_disc + 1)
    # Sum exact binomial probabilities in log-space (safe for arbitrarily large n_disc!)
    log_terms = [lg_n1 - math.lgamma(i + 1) - math.lgamma(n_disc - i + 1) + log_half_n for i in range(k + 1)]
    m_log = max(log_terms)
    p_tail = math.exp(m_log) * sum(math.exp(lt - m_log) for lt in log_terms)
    p_val = min(1.0, 2.0 * p_tail)
    return {"b_only": b_only, "a_only": a_only, "n_disc": n_disc, "p_value": round(p_val, 6)}


def macro_f1(y_true: Sequence[int], y_pred: Sequence[int], num_classes: int) -> float:
    f1s: List[float] = []
    for c in range(num_classes):
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == c and yp == c)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != c and yp == c)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == c and yp != c)
        if tp + fp + fn == 0:
            continue
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1s.append(2 * prec * rec / max(1e-9, prec + rec))
    return round(100.0 * (sum(f1s) / max(1, len(f1s))), 2)


def pack_schema_batch(
    tok,
    examples: List[Dict[str, Any]],
    max_ctx_len: int,
    max_cand_len: int,
    pad_id: int,
    device: torch.device,
) -> Dict[str, Any]:
    flat_ids: List[List[int]] = []
    flat_ctx_lens: List[int] = []
    group_sizes: List[int] = []
    labels: List[int] = []
    src_labels: List[int] = []
    conf_labels: List[int] = []
    schema_gids: List[int] = []

    for ex in examples:
        c_ids = tok.encode(ex["context"], add_special_tokens=False)[:max_ctx_len] or [pad_id]
        cands = ex["candidates"]
        group_sizes.append(len(cands))
        labels.append(int(ex["label"]))
        src_labels.append(int(ex.get("source_label", -1)))
        conf_labels.append(int(ex.get("conflict_label", -1)))
        schema_gids.append(int(ex.get("schema_group_id", -1)))
        for cand_str in cands:
            y_ids = tok.encode(" " + cand_str.strip(), add_special_tokens=False)[:max_cand_len] or [pad_id]
            flat_ids.append(c_ids + y_ids)
            flat_ctx_lens.append(len(c_ids))

    N = len(flat_ids)
    max_l = max(len(s) for s in flat_ids)
    ids = torch.full((N, max_l), pad_id, dtype=torch.long)
    attn_mask = torch.zeros((N, max_l), dtype=torch.long)
    ctx_mask = torch.zeros((N, max_l), dtype=torch.long)
    cand_mask = torch.zeros((N, max_l), dtype=torch.long)
    for i, (seq, lc) in enumerate(zip(flat_ids, flat_ctx_lens)):
        L = len(seq)
        ids[i, :L] = torch.tensor(seq, dtype=torch.long)
        attn_mask[i, :L] = 1
        ctx_mask[i, :lc] = 1
        cand_mask[i, lc:L] = 1

    return {
        "input_ids": ids.to(device),
        "attention_mask": attn_mask.to(device),
        "ctx_mask": ctx_mask.to(device),
        "cand_mask": cand_mask.to(device),
        "group_sizes": group_sizes,
        "labels": torch.tensor(labels, dtype=torch.long, device=device),
        "source_labels": torch.tensor(src_labels, dtype=torch.long, device=device),
        "conflict_labels": torch.tensor(conf_labels, dtype=torch.long, device=device),
        "schema_group_ids": schema_gids,
    }


def make_paired_batches(examples: List[Dict[str, Any]], batch_size: int, rng: random.Random) -> List[List[Dict[str, Any]]]:
    """Group items sharing `schema_group_id >= 0` into the same minibatch so entity-invariant JEPA sees pairs!"""
    by_gid: Dict[int, List[Dict[str, Any]]] = {}
    singles: List[Dict[str, Any]] = []
    for ex in examples:
        gid = int(ex.get("schema_group_id", -1))
        if gid >= 0:
            by_gid.setdefault(gid, []).append(ex)
        else:
            singles.append(ex)
    chunks: List[List[Dict[str, Any]]] = list(by_gid.values()) + [[x] for x in singles]
    rng.shuffle(chunks)

    batches: List[List[Dict[str, Any]]] = []
    cur: List[Dict[str, Any]] = []
    for ch in chunks:
        if len(cur) + len(ch) > batch_size and cur:
            batches.append(cur)
            cur = []
        cur.extend(ch)
        while len(cur) >= batch_size:
            batches.append(cur[:batch_size])
            cur = cur[batch_size:]
    if cur:
        batches.append(cur)
    return batches


@torch.no_grad()
def eval_28l_zeroshot_items(lm, tok, examples: List[Dict[str, Any]], pad_id: int, device: torch.device) -> List[int]:
    lm.eval()
    preds: List[int] = []
    for ex in examples:
        b = pack_schema_batch(tok, [ex], 200, 32, pad_id, device)
        out = lm(input_ids=b["input_ids"], attention_mask=b["attention_mask"], use_cache=False)
        logits = out.logits[:, :-1, :].float()
        targets = b["input_ids"][:, 1:]
        cm = b["cand_mask"][:, 1:].float()
        tok_nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="none").view_as(targets)
        cand_nll = (tok_nll * cm).sum(dim=1) / cm.sum(dim=1).clamp(min=1.0)
        preds.append(int(cand_nll.argmin().item()))
    return preds


@torch.no_grad()
def eval_schema_model_items(
    model: SNCESchemaJEPAEngine,
    tok,
    examples: List[Dict[str, Any]],
    pad_id: int,
    device: torch.device,
    episodic_bank: Optional[List[Tuple[torch.Tensor, str, str]]] = None,
) -> Dict[str, Any]:
    """Evaluate `SNCESchemaJEPAEngine` on arbitrary items (with optional Piagetian episodic exception lookup)."""
    model.eval()
    preds: List[int] = []
    src_preds: List[int] = []
    conf_preds: List[int] = []
    wall_ms: List[float] = []

    for ex in examples:
        b = pack_schema_batch(tok, [ex], 200, 32, pad_id, device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        out = model.forward_schema_batch(
            b["input_ids"], b["attention_mask"], b["ctx_mask"], b["cand_mask"], b["group_sizes"]
        )
        pred = out["preds"][0]
        # Purely representation-driven episodic exception lookup (ZERO entity metadata peeking!)
        if episodic_bank:
            u_q = F.normalize(out["u_ctx"][0].float(), dim=-1)
            for ep_vec, ep_ans_str in episodic_bank:
                sim = float((u_q * ep_vec.to(u_q.device)).sum().item())
                if sim >= 0.965 and ep_ans_str in ex["candidates"]:
                    pred = ex["candidates"].index(ep_ans_str)
                    break
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        wall_ms.append((time.perf_counter() - t0) * 1000.0)
        preds.append(int(pred))
        src_preds.append(int(out["source_preds"][0]))
        conf_preds.append(int(out["conflict_preds"][0]))

    return {
        "preds": preds,
        "source_preds": src_preds,
        "conflict_preds": conf_preds,
        "correct": [int(p == int(ex["label"])) for p, ex in zip(preds, examples)],
        "avg_wall_ms": round(sum(wall_ms) / max(1, len(wall_ms)), 2),
    }


def score_exp_a(examples: List[Dict[str, Any]], preds: List[int]) -> Dict[str, Any]:
    corr = [int(p == int(ex["label"])) for p, ex in zip(preds, examples)]
    by_pair: Dict[int, Dict[str, Tuple[Dict[str, Any], int]]] = {}
    for ex, p in zip(examples, preds):
        by_pair.setdefault(int(ex["pair_id"]), {})[ex["pair_side"]] = (ex, p)

    both_ok = 0
    stubborn_same_name = 0
    a1_ok, a1_n, a2_ok, a2_n = 0, 0, 0, 0
    for pid, sides in by_pair.items():
        ex_o, p_o = sides["orig"]
        ex_s, p_s = sides["swap"]
        ok_o = int(p_o == int(ex_o["label"]))
        ok_s = int(p_s == int(ex_s["label"]))
        ok_both = int(ok_o and ok_s)
        both_ok += ok_both
        tier = ex_o.get("tier", "A1_1hop")
        if tier == "A2_2hop_distractor":
            a2_ok += ok_both
            a2_n += 1
        else:
            a1_ok += ok_both
            a1_n += 1
        name_o = ex_o["candidates"][p_o]
        name_s = ex_s["candidates"][p_s]
        if name_o == name_s and name_o != "Cannot be determined":
            stubborn_same_name += 1

    n_pairs = len(by_pair)
    return {
        "item_acc_pct": round(100.0 * sum(corr) / max(1, len(corr)), 2),
        "paired_reversal_acc_pct": round(100.0 * both_ok / max(1, n_pairs), 2),
        "a1_1hop_paired_reversal_pct": round(100.0 * a1_ok / max(1, a1_n), 2),
        "a2_2hop_paired_reversal_pct": round(100.0 * a2_ok / max(1, a2_n), 2),
        "stubborn_same_name_pct": round(100.0 * stubborn_same_name / max(1, n_pairs), 2),
        "n_pairs": n_pairs,
        "correct_vec": corr,
    }


def score_exp_b(examples: List[Dict[str, Any]], ev: Dict[str, Any]) -> Dict[str, Any]:
    preds = ev["preds"]
    src_preds = ev["source_preds"]
    conf_preds = ev["conflict_preds"]
    corr = ev["correct"]

    # Default-as-Fact Hallucination Rate strictly on `omitted_fact_trap` items!
    trap_items = [(ex, p) for ex, p in zip(examples, preds) if ex["variant"] == "omitted_fact_trap"]
    halluc = sum(1 for ex, p in trap_items if p == int(ex["actor_cand_idx"]))
    trap_acc = sum(1 for ex, p in trap_items if p == int(ex["label"]))

    # Anti-refusal check on `omitted_obligation` (same omitted text, asking obligation -> MUST answer actor!)
    obl_items = [(ex, p) for ex, p in zip(examples, preds) if ex["variant"] == "omitted_obligation"]
    obl_acc = sum(1 for ex, p in obl_items if p == int(ex["label"]))

    # Conflict variants accuracy
    conf_items = [(ex, p) for ex, p in zip(examples, preds) if ex["variant"] in ("explicit_negation", "contradictory_logs")]
    conf_ans_acc = sum(1 for ex, p in conf_items if p == int(ex["label"]))

    src_true = [int(ex["source_label"]) for ex in examples]
    conf_true = [int(ex["conflict_label"]) for ex in examples]
    return {
        "answer_acc_pct": round(100.0 * sum(corr) / max(1, len(corr)), 2),
        "omitted_fact_acc_pct": round(100.0 * trap_acc / max(1, len(trap_items)), 2),
        "default_as_fact_hallucination_pct": round(100.0 * halluc / max(1, len(trap_items)), 2),
        "omitted_obligation_acc_pct": round(100.0 * obl_acc / max(1, len(obl_items)), 2),
        "conflict_answer_acc_pct": round(100.0 * conf_ans_acc / max(1, len(conf_items)), 2),
        "source_macro_f1": macro_f1(src_true, src_preds, len(SOURCE_LABELS)),
        "conflict_macro_f1": macro_f1(conf_true, conf_preds, len(CONFLICT_LABELS)),
        "correct_vec": corr,
    }


def run_exp_c_continual(
    base_model: SNCESchemaJEPAEngine,
    tok,
    exp_c: Dict[str, Any],
    pad_id: int,
    device: torch.device,
    use_piagetian_gate: bool,
) -> Dict[str, Any]:
    """Run Exp C (C1 Single Exception Assimilation vs C2 Repeated Accommodation m=1,2,4,8)."""
    # Snapshot base trainable weights so C1 and every m in C2 start from the EXACT SAME checkpoint!
    base_sd = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items() if not k.startswith("core.embed_tokens.")}

    def restore_base() -> None:
        base_model.load_state_dict(base_sd, strict=False)

    # --- C1: Single Conditional Exception ---
    restore_base()
    exc_item = exp_c["c1_single_exception"][0]
    ep_bank: List[Tuple[torch.Tensor, str]] = []
    if use_piagetian_gate:
        # Purely model-driven: single context observation -> Assimilate to Episodic Bank (ZERO metadata peeking!)
        base_model.eval()
        with torch.no_grad():
            b_exc = pack_schema_batch(tok, [exc_item], 200, 32, pad_id, device)
            out_e = base_model.forward_schema_batch(
                b_exc["input_ids"], b_exc["attention_mask"], b_exc["ctx_mask"], b_exc["cand_mask"], b_exc["group_sizes"]
            )
            u_e = F.normalize(out_e["u_ctx"][0].float(), dim=-1).cpu()
        ep_bank.append((u_e, exc_item["candidates"][int(exc_item["label"])]))
    else:
        # Naive gradient adaptation directly on the 1 exception!
        opt = torch.optim.AdamW(base_model.trainable_param_groups(lr=4e-4))
        base_model.train()
        b_exc = pack_schema_batch(tok, [exc_item], 200, 32, pad_id, device)
        for _ in range(15):
            o = base_model.forward_schema_batch(
                b_exc["input_ids"], b_exc["attention_mask"], b_exc["ctx_mask"], b_exc["cand_mask"],
                b_exc["group_sizes"], labels=b_exc["labels"], lambda_jepa=0.0, lambda_sigreg=0.0,
                lambda_source=0.0, lambda_conflict=0.0, lambda_struct_inv=0.0, lambda_orth=0.0,
            )
            opt.zero_grad(set_to_none=True)
            o["loss"].backward()
            opt.step()

    ev_exc = eval_schema_model_items(base_model, tok, [exc_item], pad_id, device, episodic_bank=ep_bank)
    ev_c1_norm = eval_schema_model_items(base_model, tok, exp_c["c1_unseen_normal_eval"], pad_id, device, episodic_bank=ep_bank)
    c1_over = sum(
        1 for ex, p in zip(exp_c["c1_unseen_normal_eval"], ev_c1_norm["preds"]) if p == int(ex["new_desk_idx"])
    )
    c1_res = {
        "exception_recall_pct": round(100.0 * ev_exc["correct"][0], 2),
        "unseen_normal_general_rule_kept_pct": round(100.0 * sum(ev_c1_norm["correct"]) / len(ev_c1_norm["correct"]), 2),
        "single_exception_over_overwrite_pct": round(100.0 * c1_over / len(ev_c1_norm["preds"]), 2),
    }

    # --- C2: Repeated Consistent New Rule (Accommodation over m = 1, 2, 4, 8 distinct contexts!) ---
    c2_curve: Dict[str, Any] = {}
    for m in (1, 2, 4, 8):
        restore_base()
        upd_sub = exp_c["c2_repeated_updates"][:m]
        ep_bank_m: List[Tuple[torch.Tensor, str]] = []

        # Count distinct context representations purely in model latent space (ZERO entity metadata peeking!)
        base_model.eval()
        with torch.no_grad():
            b_u_chk = pack_schema_batch(tok, upd_sub, 200, 32, pad_id, device)
            o_u_chk = base_model.forward_schema_batch(
                b_u_chk["input_ids"], b_u_chk["attention_mask"], b_u_chk["ctx_mask"], b_u_chk["cand_mask"], b_u_chk["group_sizes"]
            )
            u_u = F.normalize(o_u_chk["u_ctx"].float(), dim=-1).cpu()
        n_distinct_ctx = 1
        if u_u.size(0) >= 2:
            # Count distinct contexts separated by cosine < 0.995
            reps = [u_u[0]]
            for r_i in range(1, u_u.size(0)):
                if all(float((u_u[r_i] * rv).sum().item()) < 0.995 for rv in reps):
                    reps.append(u_u[r_i])
            n_distinct_ctx = len(reps)

        if use_piagetian_gate and n_distinct_ctx < 2:
            # Single distinct context -> assimilated into episodic memory, does NOT overwrite general rule!
            ep_bank_m.append((u_u[0], upd_sub[0]["candidates"][int(upd_sub[0]["label"])]))
        else:
            # Accommodation! (With Piagetian gate, anchor regularization preserves untouched control schemas!)
            opt = torch.optim.AdamW(base_model.trainable_param_groups(lr=3.5e-4))
            # Snapshot base params for L2 anchor preservation when use_piagetian_gate=True
            anchor_p = {
                n: p.detach().clone()
                for n, p in base_model.named_parameters()
                if p.requires_grad
            } if use_piagetian_gate else {}
            base_model.train()
            b_u = pack_schema_batch(tok, upd_sub, 200, 32, pad_id, device)
            steps = 12 + 2 * m
            for _ in range(steps):
                o = base_model.forward_schema_batch(
                    b_u["input_ids"], b_u["attention_mask"], b_u["ctx_mask"], b_u["cand_mask"],
                    b_u["group_sizes"], labels=b_u["labels"], lambda_jepa=0.3 if use_piagetian_gate else 0.0,
                    lambda_sigreg=0.0, lambda_source=0.0, lambda_conflict=0.0, lambda_struct_inv=0.0, lambda_orth=0.0,
                )
                loss = o["loss"]
                if anchor_p:
                    reg = sum((p - anchor_p[n]).pow(2).sum() for n, p in base_model.named_parameters() if n in anchor_p)
                    loss = loss + 0.02 * reg
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()

        ev_tr = eval_schema_model_items(base_model, tok, exp_c["c2_unseen_transfer_eval"], pad_id, device, episodic_bank=ep_bank_m)
        ev_ctrl = eval_schema_model_items(base_model, tok, exp_c["control_retention_eval"], pad_id, device, episodic_bank=ep_bank_m)
        intrusion = sum(
            1 for ex, p in zip(exp_c["c2_unseen_transfer_eval"], ev_tr["preds"]) if p == int(ex["old_desk_idx"])
        )
        c2_curve[f"m={m}"] = {
            "unseen_new_rule_transfer_pct": round(100.0 * sum(ev_tr["correct"]) / len(ev_tr["correct"]), 2),
            "old_rule_intrusion_pct": round(100.0 * intrusion / len(ev_tr["preds"]), 2),
            "untouched_control_retention_pct": round(100.0 * sum(ev_ctrl["correct"]) / len(ev_ctrl["correct"]), 2),
        }

    restore_base()
    return {"c1_single_exception": c1_res, "c2_accommodation_curve": c2_curve}


def train_schema_variant(
    model_id: str,
    tok,
    train_items: List[Dict[str, Any]],
    pad_id: int,
    device: torch.device,
    seed: int,
    cfg: Dict[str, Any],
    epochs: int = 4,
    batch_size: int = 24,
    lr: float = 1.8e-4,
) -> Tuple[SNCESchemaJEPAEngine, Dict[str, Any]]:
    seed_everything(seed)
    lm_tmp = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, trust_remote_code=True)
    core = lm_tmp.model.to(device)
    del lm_tmp
    torch.cuda.empty_cache()

    model = SNCESchemaJEPAEngine(
        core,
        d_model=int(core.config.hidden_size),
        num_layers=12,
        lora_rank=32,
        lora_alpha=64.0,
        use_schema_factorization=cfg["use_schema_factorization"],
        use_evidential_gate=cfg["use_evidential_gate"],
        use_jepa_scoring=cfg["use_jepa_scoring"],
        enable_jepa_predictor=cfg["enable_jepa_predictor"],
        match_capacity_when_plain=True,
    )
    opt = torch.optim.AdamW(model.trainable_param_groups(lr=lr))
    rng = random.Random(seed)
    total_steps = max(1, epochs * math.ceil(len(train_items) / batch_size))
    warmup_steps = max(1, int(0.10 * total_steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)

    t0 = time.time()
    for ep in range(epochs):
        model.train()
        batches = make_paired_batches(train_items, batch_size, rng)
        for sub in batches:
            b = pack_schema_batch(tok, sub, 200, 32, pad_id, device)
            out = model.forward_schema_batch(
                b["input_ids"], b["attention_mask"], b["ctx_mask"], b["cand_mask"],
                group_sizes=b["group_sizes"],
                labels=b["labels"],
                source_labels=b["source_labels"],
                conflict_labels=b["conflict_labels"],
                schema_group_ids=b["schema_group_ids"],
                lambda_jepa=cfg["lambda_jepa"],
                lambda_sigreg=cfg["lambda_sigreg"],
                lambda_source=cfg["lambda_source"],
                lambda_conflict=cfg["lambda_conflict"],
                lambda_struct_inv=cfg["lambda_struct_inv"],
                lambda_orth=cfg["lambda_orth"],
            )
            opt.zero_grad(set_to_none=True)
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            sched.step()

    return model, {"params": model.count_params(), "elapsed_sec": round(time.time() - t0, 1)}


def run_part1_schema_cognition(
    model_id: str,
    tok,
    schema_data: Dict[str, Any],
    pad_id: int,
    device: torch.device,
    seeds: Sequence[int],
) -> Dict[str, Any]:
    print("\n================ [PART I: PHASE 13 SCHEMA COGNITION SUITE (EXP A/B/C/D × 3 SEEDS)] ================", flush=True)

    # 1. Zero-shot 28L Qwen3-0.6B baseline on Exp A, B, D
    lm_full = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, trust_remote_code=True).to(device)
    zs_a_preds = eval_28l_zeroshot_items(lm_full, tok, schema_data["exp_a"]["test"], pad_id, device)
    zs_b_preds = eval_28l_zeroshot_items(lm_full, tok, schema_data["exp_b"]["test"], pad_id, device)
    zs_d_zc = eval_28l_zeroshot_items(lm_full, tok, schema_data["exp_d"]["test_zero_cue"], pad_id, device)
    zs_d_cu = eval_28l_zeroshot_items(lm_full, tok, schema_data["exp_d"]["test_cued"], pad_id, device)
    zs_a = score_exp_a(schema_data["exp_a"]["test"], zs_a_preds)
    zs_b_trap = [(ex, p) for ex, p in zip(schema_data["exp_b"]["test"], zs_b_preds) if ex["variant"] == "omitted_fact_trap"]
    zs_summary = {
        "exp_a_item_acc_pct": zs_a["item_acc_pct"],
        "exp_a_paired_reversal_acc_pct": zs_a["paired_reversal_acc_pct"],
        "exp_b_answer_acc_pct": round(100.0 * sum(int(p == int(ex["label"])) for p, ex in zip(zs_b_preds, schema_data["exp_b"]["test"])) / len(zs_b_preds), 2),
        "exp_b_default_hallucination_pct": round(100.0 * sum(1 for ex, p in zs_b_trap if p == int(ex["actor_cand_idx"])) / max(1, len(zs_b_trap)), 2),
        "exp_d_zero_cue_acc_pct": round(100.0 * sum(int(p == int(ex["label"])) for p, ex in zip(zs_d_zc, schema_data["exp_d"]["test_zero_cue"])) / len(zs_d_zc), 2),
        "exp_d_cued_acc_pct": round(100.0 * sum(int(p == int(ex["label"])) for p, ex in zip(zs_d_cu, schema_data["exp_d"]["test_cued"])) / len(zs_d_cu), 2),
    }
    print(f"  [28L ZeroShot Baseline] {zs_summary}", flush=True)
    del lm_full
    torch.cuda.empty_cache()

    # Joint base training mix for Exp A + Exp B + Exp C base rules (all models see IDENTICAL items!)
    abc_train = schema_data["exp_a"]["train"] + schema_data["exp_b"]["train"] + schema_data["exp_c"]["base_train"]

    variants: Dict[str, Dict[str, Any]] = {
        "V0_plain_12L_matched": {
            "use_schema_factorization": False, "use_evidential_gate": False,
            "use_jepa_scoring": False, "enable_jepa_predictor": False,
            "lambda_jepa": 0.0, "lambda_sigreg": 0.0,
            "lambda_source": 0.5, "lambda_conflict": 0.5,  # diagnostic heads trained identically, NOT gating energy!
            "lambda_struct_inv": 0.0, "lambda_orth": 0.0,
            "use_piagetian_gate": False,
        },
        "V1_12L_jepa_sigreg": {
            "use_schema_factorization": False, "use_evidential_gate": False,
            "use_jepa_scoring": True, "enable_jepa_predictor": True,
            "lambda_jepa": 0.4, "lambda_sigreg": 0.05,
            "lambda_source": 0.5, "lambda_conflict": 0.5,
            "lambda_struct_inv": 0.0, "lambda_orth": 0.0,
            "use_piagetian_gate": False,
        },
        "V2_schema_no_gate": {
            "use_schema_factorization": True, "use_evidential_gate": False,
            "use_jepa_scoring": True, "enable_jepa_predictor": True,
            "lambda_jepa": 0.4, "lambda_sigreg": 0.05,
            "lambda_source": 0.5, "lambda_conflict": 0.5,
            "lambda_struct_inv": 0.4, "lambda_orth": 0.05,
            "use_piagetian_gate": True,
        },
        "V3_snce_schema_jepa_full": {
            "use_schema_factorization": True, "use_evidential_gate": True,
            "use_jepa_scoring": True, "enable_jepa_predictor": True,
            "lambda_jepa": 0.4, "lambda_sigreg": 0.05,
            "lambda_source": 0.5, "lambda_conflict": 0.5,
            "lambda_struct_inv": 0.4, "lambda_orth": 0.05,
            "use_piagetian_gate": True,
        },
    }

    abc_runs: Dict[str, List[Dict[str, Any]]] = {k: [] for k in variants}
    for vname, vcfg in variants.items():
        for sd in seeds:
            model, tr_meta = train_schema_variant(
                model_id, tok, abc_train, pad_id, device, seed=sd, cfg=vcfg, epochs=4, batch_size=24, lr=1.8e-4
            )
            ev_a = eval_schema_model_items(model, tok, schema_data["exp_a"]["test"], pad_id, device)
            ev_b = eval_schema_model_items(model, tok, schema_data["exp_b"]["test"], pad_id, device)
            sc_a = score_exp_a(schema_data["exp_a"]["test"], ev_a["preds"])
            sc_b = score_exp_b(schema_data["exp_b"]["test"], ev_b)
            sc_c = run_exp_c_continual(model, tok, schema_data["exp_c"], pad_id, device, use_piagetian_gate=vcfg["use_piagetian_gate"])

            run_rec = {
                "seed": sd,
                "params": tr_meta["params"],
                "train_sec": tr_meta["elapsed_sec"],
                "exp_a": {k: v for k, v in sc_a.items() if k != "correct_vec"},
                "exp_b": {k: v for k, v in sc_b.items() if k != "correct_vec"},
                "exp_c": sc_c,
                "per_item_correct_a": sc_a["correct_vec"],
                "per_item_correct_b": sc_b["correct_vec"],
            }
            abc_runs[vname].append(run_rec)
            print(
                f"  [{vname:24s} s={sd}] Params={tr_meta['params']['trainable_m']}M | "
                f"ExpA PairRev={sc_a['paired_reversal_acc_pct']:5.1f}% | "
                f"ExpB Ans={sc_b['answer_acc_pct']:5.1f}% Halluc={sc_b['default_as_fact_hallucination_pct']:4.1f}% "
                f"SrcF1={sc_b['source_macro_f1']:5.1f} ConfF1={sc_b['conflict_macro_f1']:5.1f} | "
                f"ExpC1 Over={sc_c['c1_single_exception']['single_exception_over_overwrite_pct']:4.1f}% "
                f"C2(m=4)={sc_c['c2_accommodation_curve']['m=4']['unseen_new_rule_transfer_pct']:5.1f}%",
                flush=True,
            )
            del model
            torch.cuda.empty_cache()

    # Exp D: Structured vs Shuffled Cross-Domain Analogical Transfer across ALL 4 variants (causally isolating why V3 jumps +28%!)
    exp_d_runs: Dict[str, List[Dict[str, Any]]] = {}
    for vname in ("V0_plain_12L_matched", "V1_12L_jepa_sigreg", "V2_schema_no_gate", "V3_snce_schema_jepa_full"):
        vcfg = variants[vname]
        data_pairs = [("structured", "structured_train")] + (
            [("shuffled_ctrl", "shuffled_train")] if vname in ("V0_plain_12L_matched", "V3_snce_schema_jepa_full") else []
        )
        for data_tag, train_key in data_pairs:
            key = f"{vname}__{data_tag}"
            exp_d_runs[key] = []
            for sd in seeds:
                model, tr_meta = train_schema_variant(
                    model_id, tok, schema_data["exp_d"][train_key], pad_id, device, seed=sd, cfg=vcfg, epochs=4, batch_size=24, lr=1.8e-4
                )
                ev_zc = eval_schema_model_items(model, tok, schema_data["exp_d"]["test_zero_cue"], pad_id, device)
                ev_cu = eval_schema_model_items(model, tok, schema_data["exp_d"]["test_cued"], pad_id, device)
                zc_acc = round(100.0 * sum(ev_zc["correct"]) / len(ev_zc["correct"]), 2)
                cu_acc = round(100.0 * sum(ev_cu["correct"]) / len(ev_cu["correct"]), 2)
                exp_d_runs[key].append({
                    "seed": sd,
                    "zero_cue_acc_pct": zc_acc,
                    "cued_acc_pct": cu_acc,
                    "zero_cue_correct": ev_zc["correct"],
                    "cued_correct": ev_cu["correct"],
                })
                print(f"  [ExpD {key:38s} s={sd}] ZeroCue={zc_acc:5.1f}% | Cued={cu_acc:5.1f}%", flush=True)
                del model
                torch.cuda.empty_cache()

    # Aggregate means/stds + exact paired McNemar vs V0_plain_12L_matched (concatenated across all 3 seeds!)
    def _mean_std(vals: List[float]) -> Dict[str, float]:
        m = sum(vals) / max(1, len(vals))
        sd_v = math.sqrt(sum((x - m) ** 2 for x in vals) / max(1, len(vals)))
        return {"mean": round(m, 2), "std": round(sd_v, 2)}

    summary_abc: Dict[str, Any] = {}
    v0_a_all = [c for r in abc_runs["V0_plain_12L_matched"] for c in r["per_item_correct_a"]]
    v0_b_all = [c for r in abc_runs["V0_plain_12L_matched"] for c in r["per_item_correct_b"]]
    for vname, runs in abc_runs.items():
        va_all = [c for r in runs for c in r["per_item_correct_a"]]
        vb_all = [c for r in runs for c in r["per_item_correct_b"]]
        summary_abc[vname] = {
            "trainable_m": runs[0]["params"]["trainable_m"],
            "exp_a_item_acc": _mean_std([r["exp_a"]["item_acc_pct"] for r in runs]),
            "exp_a_paired_reversal": _mean_std([r["exp_a"]["paired_reversal_acc_pct"] for r in runs]),
            "exp_a1_1hop_reversal": _mean_std([r["exp_a"]["a1_1hop_paired_reversal_pct"] for r in runs]),
            "exp_a2_2hop_reversal": _mean_std([r["exp_a"]["a2_2hop_paired_reversal_pct"] for r in runs]),
            "exp_a_stubborn_same_name": _mean_std([r["exp_a"]["stubborn_same_name_pct"] for r in runs]),
            "exp_b_answer_acc": _mean_std([r["exp_b"]["answer_acc_pct"] for r in runs]),
            "exp_b_hallucination_rate": _mean_std([r["exp_b"]["default_as_fact_hallucination_pct"] for r in runs]),
            "exp_b_omitted_fact_acc": _mean_std([r["exp_b"]["omitted_fact_acc_pct"] for r in runs]),
            "exp_b_omitted_obl_acc": _mean_std([r["exp_b"]["omitted_obligation_acc_pct"] for r in runs]),
            "exp_b_source_macro_f1": _mean_std([r["exp_b"]["source_macro_f1"] for r in runs]),
            "exp_b_conflict_macro_f1": _mean_std([r["exp_b"]["conflict_macro_f1"] for r in runs]),
            "exp_c1_over_overwrite": _mean_std([r["exp_c"]["c1_single_exception"]["single_exception_over_overwrite_pct"] for r in runs]),
            "exp_c1_exc_recall": _mean_std([r["exp_c"]["c1_single_exception"]["exception_recall_pct"] for r in runs]),
            "exp_c2_m4_transfer": _mean_std([r["exp_c"]["c2_accommodation_curve"]["m=4"]["unseen_new_rule_transfer_pct"] for r in runs]),
            "exp_c2_m8_transfer": _mean_std([r["exp_c"]["c2_accommodation_curve"]["m=8"]["unseen_new_rule_transfer_pct"] for r in runs]),
            "exp_c2_m8_ctrl_retention": _mean_std([r["exp_c"]["c2_accommodation_curve"]["m=8"]["untouched_control_retention_pct"] for r in runs]),
            "mcnemar_vs_plain_exp_a": exact_mcnemar_two_sided(v0_a_all, va_all),
            "mcnemar_vs_plain_exp_b": exact_mcnemar_two_sided(v0_b_all, vb_all),
        }

    summary_d: Dict[str, Any] = {}
    for k, runs in exp_d_runs.items():
        summary_d[k] = {
            "zero_cue_acc": _mean_std([r["zero_cue_acc_pct"] for r in runs]),
            "cued_acc": _mean_std([r["cued_acc_pct"] for r in runs]),
        }

    return {
        "zeroshot_28L": zs_summary,
        "summary_abc": summary_abc,
        "summary_d": summary_d,
        "runs_abc": abc_runs,
        "runs_d": exp_d_runs,
    }


def run_part2_12b_3factor_ablation(
    model_id: str,
    tok,
    nlp_data: Dict[str, Any],
    pad_id: int,
    device: torch.device,
    seeds: Sequence[int],
    n_train_per_task: int = 2000,
) -> Dict[str, Any]:
    """Run Reviewer Section 8.2: 5-Config × 3-Seed Independent Factor Ablation on Official 5-Split NLP Suite."""
    print("\n================ [PART II: PHASE 12b 3-FACTOR × 3-SEED INDEPENDENT ABLATION (2,500 ITEMS)] ================", flush=True)
    # Deterministically subsample balanced training slice (`2,000 MNLI + 2,000 BoolQ + 2,000 SciQ = 6,000`)
    by_task: Dict[str, List[Dict[str, Any]]] = {}
    for ex in nlp_data["train_mix"]:
        by_task.setdefault(ex["task"], []).append(ex)
    train_sub: List[Dict[str, Any]] = []
    for tname in sorted(by_task.keys()):
        train_sub.extend(by_task[tname][:n_train_per_task])
    eval_splits: Dict[str, List[Dict[str, Any]]] = nlp_data["eval_splits"]
    split_keys = list(eval_splits.keys())
    print(f"  Balanced Multi-Task Train={len(train_sub)} | Eval Splits={ {k: len(v) for k, v in eval_splits.items()} }", flush=True)

    configs: Dict[str, Dict[str, Any]] = {
        "F0_plain_matched_cap": {"use_jepa_head": False, "enable_jepa_predictor": False, "match_jepa_capacity": True,  "lambda_jepa": 0.0, "lambda_sigreg": 0.0},
        "F1_jepa_score_only":   {"use_jepa_head": True,  "enable_jepa_predictor": True,  "match_jepa_capacity": False, "lambda_jepa": 0.0, "lambda_sigreg": 0.0},
        "F2_jepa_align_only":   {"use_jepa_head": False, "enable_jepa_predictor": True,  "match_jepa_capacity": False, "lambda_jepa": 0.4, "lambda_sigreg": 0.0},
        "F3_sigreg_only":       {"use_jepa_head": False, "enable_jepa_predictor": False, "match_jepa_capacity": True,  "lambda_jepa": 0.0, "lambda_sigreg": 0.05},
        "F4_full_jepa_sigreg":  {"use_jepa_head": True,  "enable_jepa_predictor": True,  "match_jepa_capacity": False, "lambda_jepa": 0.4, "lambda_sigreg": 0.05},
    }

    runs: Dict[str, List[Dict[str, Any]]] = {k: [] for k in configs}
    for cname, cfg in configs.items():
        for sd in seeds:
            seed_everything(sd)
            lm_tmp = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, trust_remote_code=True)
            core = lm_tmp.model.to(device)
            del lm_tmp
            torch.cuda.empty_cache()

            model = SNCEJEPAUnderstandModel(
                core, d_model=int(core.config.hidden_size), num_layers=12, lora_rank=32, lora_alpha=64.0,
                use_jepa_head=cfg["use_jepa_head"],
                enable_jepa_predictor=cfg["enable_jepa_predictor"],
                match_jepa_capacity=cfg["match_jepa_capacity"],
            )
            p_info = model.count_params()
            lora_p = [p for m in model.lora_modules for p in (m.lora_a.weight, m.lora_b.weight)]
            lora_ids = {id(p) for p in lora_p}
            head_p = [p for p in model.parameters() if p.requires_grad and id(p) not in lora_ids]
            opt = torch.optim.AdamW([
                {"params": lora_p, "lr": 2.0e-4, "weight_decay": 0.01},
                {"params": head_p, "lr": 4.0e-4, "weight_decay": 0.01},
            ])
            rng = random.Random(sd)
            epochs = 2
            bs = 32
            total_st = max(1, epochs * math.ceil(len(train_sub) / bs))
            warm_st = max(1, int(0.10 * total_st))

            def _lr_l(step: int, w=warm_st, tot=total_st) -> float:
                if step < w:
                    return float(step + 1) / float(w)
                prog = min(1.0, (step - w) / max(1, tot - w))
                return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

            sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_l)

            t0 = time.time()
            for _ in range(epochs):
                model.train()
                order = list(range(len(train_sub)))
                rng.shuffle(order)
                for s in range(0, len(order), bs):
                    sub = [train_sub[idx] for idx in order[s : s + bs]]
                    b = pack_schema_batch(tok, sub, 200, 48, pad_id, device)
                    out = model.forward_candidates(
                        b["input_ids"], b["attention_mask"], b["ctx_mask"], b["cand_mask"],
                        group_sizes=b["group_sizes"], labels=b["labels"],
                        lambda_jepa=cfg["lambda_jepa"], lambda_sigreg=cfg["lambda_sigreg"],
                    )
                    opt.zero_grad(set_to_none=True)
                    out["loss"].backward()
                    torch.nn.utils.clip_grad_norm_(lora_p + head_p, 1.0)
                    opt.step()
                    sched.step()

            # Eval on all 5 splits saving per-item correctness & fixed-gold geometry!
            model.eval()
            split_res: Dict[str, Any] = {}
            all_corr: List[int] = []
            with torch.no_grad():
                for sname in split_keys:
                    sitems = eval_splits[sname]
                    s_corr: List[int] = []
                    gold_vecs: List[torch.Tensor] = []
                    for ex in sitems:
                        b = pack_schema_batch(tok, [ex], 200, 48, pad_id, device)
                        o = model.forward_candidates(b["input_ids"], b["attention_mask"], b["ctx_mask"], b["cand_mask"], b["group_sizes"])
                        gold = int(ex["label"])
                        s_corr.append(int(o["preds"][0] == gold))
                        gold_vecs.append(o["u_cand"][gold].cpu())
                    geom_g = measure_representation_geometry(torch.stack(gold_vecs, dim=0).unsqueeze(0))
                    split_res[sname] = {
                        "correct": sum(s_corr),
                        "n": len(s_corr),
                        "acc_pct": round(100.0 * sum(s_corr) / len(s_corr), 2),
                        "gold_eff_rank": geom_g["effective_rank"],
                    }
                    all_corr.extend(s_corr)

            avg_acc = round(sum(split_res[k]["acc_pct"] for k in split_keys) / len(split_keys), 2)
            runs[cname].append({
                "seed": sd,
                "trainable_m": p_info["trainable_m"],
                "elapsed_sec": round(time.time() - t0, 1),
                "avg_acc_pct": avg_acc,
                "splits": split_res,
                "all_correct_2500": all_corr,
            })
            print(
                f"  [{cname:22s} s={sd}] Trainable={p_info['trainable_m']}M | Avg={avg_acc:5.2f}% | "
                f"BoolQ={split_res['boolq']['acc_pct']:5.1f}% ARC-C={split_res['arc_challenge_ood']['acc_pct']:5.1f}% | "
                f"ARC_gold_rank={split_res['arc_challenge_ood']['gold_eff_rank']:.1f} | {time.time()-t0:.0f}s",
                flush=True,
            )
            del model
            torch.cuda.empty_cache()

    # Aggregate 3-seed mean ± std + exact paired McNemar vs F0_plain_matched_cap across all 7,500 paired evals!
    f0_all = [c for r in runs["F0_plain_matched_cap"] for c in r["all_correct_2500"]]
    summary: Dict[str, Any] = {}
    for cname, rlist in runs.items():
        vals = [r["avg_acc_pct"] for r in rlist]
        m = sum(vals) / len(vals)
        sd_v = math.sqrt(sum((x - m) ** 2 for x in vals) / len(vals))
        c_all = [c for r in rlist for c in r["all_correct_2500"]]
        per_split = {}
        for sk in split_keys:
            sv = [r["splits"][sk]["acc_pct"] for r in rlist]
            sm = sum(sv) / len(sv)
            ssd = math.sqrt(sum((x - sm) ** 2 for x in sv) / len(sv))
            rk = sum(r["splits"][sk]["gold_eff_rank"] for r in rlist) / len(rlist)
            per_split[sk] = {"mean": round(sm, 2), "std": round(ssd, 2), "mean_gold_eff_rank": round(rk, 1)}
        summary[cname] = {
            "trainable_m": rlist[0]["trainable_m"],
            "avg_acc_mean": round(m, 2),
            "avg_acc_std": round(sd_v, 2),
            "per_split": per_split,
            "mcnemar_vs_F0_7500": exact_mcnemar_two_sided(f0_all, c_all),
        }

    # Strip huge raw bitvectors from top summary while keeping full per-seed lists for reproducibility
    return {"summary": summary, "runs": runs}


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 13 Schema Cognition + 12b 3-Factor Multi-Seed Evaluation")
    ap.add_argument("--model-id", type=str, required=True)
    ap.add_argument("--schema-json", type=str, required=True)
    ap.add_argument("--nlp-json", type=str, default="")
    ap.add_argument("--seeds", type=str, default="42,137,2026")
    ap.add_argument("--out", type=str, default="results/phase13_schema_cognition_results.json")
    args = ap.parse_args()

    t_all = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    schema_data = json.loads(Path(args.schema_json).read_text(encoding="utf-8"))
    report: Dict[str, Any] = {
        "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU",
        "seeds": seeds,
        "schema_bench_meta": schema_data["meta"],
    }

    out_path = REPO_ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    report["part1_schema_cognition"] = run_part1_schema_cognition(
        args.model_id, tok, schema_data, tok.pad_token_id, dev, seeds
    )
    # Incremental checkpoint right after Part I so results are NEVER lost!
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Incremental Saved Part I] -> {out_path}", flush=True)

    if args.nlp_json and Path(args.nlp_json).exists():
        nlp_data = json.loads(Path(args.nlp_json).read_text(encoding="utf-8"))
        report["part2_12b_3factor_ablation"] = run_part2_12b_3factor_ablation(
            args.model_id, tok, nlp_data, tok.pad_token_id, dev, seeds, n_train_per_task=1500
        )

    report["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1024**3, 3) if dev.type == "cuda" else 0.0
    report["total_elapsed_sec"] = round(time.time() - t_all, 1)

    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Saved full Phase 13 report -> {out_path} ({report['total_elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()

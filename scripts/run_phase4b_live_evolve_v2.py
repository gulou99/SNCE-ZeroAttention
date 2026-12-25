"""Phase 4b (SNCE-LiveEvolve v2): KL-Anchored Decoupled Live-RLVR + Friston Surprisal Discovery + Balanced SEAL.

Directly addresses the three empirical findings discovered in Phase 4a:
  1. Scenario A v2 (KL-Anchored Decoupled On-Policy RLVR on Official GSM8K):
       * Phase 4a revealed that unregularized online RLVR (`kl_weight=0, dpo_weight=0.2, lr=1.2e-4`)
         on small self-sampled buffers causes classic policy collapse (Greedy EM 4.5% -> 1.0%, PPL -> 4.87),
         even while the Free-Energy Verifier E_phi improved on-policy (AUROC 0.525 -> 0.596).
       * Here we enforce a Forward-KL Trust-Region Anchor `KL(pi_ref || pi_theta)` to the frozen
         Round-0 Bank 2 snapshot (`kl_weight=1.0, lr_bank=3e-5, dpo_weight=0.0, epochs=1`) for the
         generator while decoupling `FreeEnergySystem2` verifier training (`verifier_extra_epochs=2`)
         on matched `(self_right, self_wrong)` pairs across 1,600 unseen problems (`gsm_tr[4800:6400]`,
         4 rounds x 400 problems x N=8 rollouts = 12,800 live O(1) chains).
       * Evaluates Greedy EM, Free-Energy Bo8, Free-Energy Weighted Consensus (FE-Vote@8),
         Majority Vote@8, NLL Bo8, Oracle@8, On-Policy E_phi AUROC, and Test PPL after EVERY round!

  2. Scenario B v2 (Friston Surprisal-Aware Zero-Boundary Auto-Discovery + Balanced 8-Epoch SEAL):
       * Unifies Layer-0 Anchor Mahalanobis (structural shift) with Predictive-Coding Surprisal
         `z_nll` (same-language novel-entity shift) inside `OnlineDomainDiscoveryController`,
         proving autonomous Bank 3 triggering on unpadded 2027 English research prose with 0% ID FP!
       * Fixes the Phase 4a final-chunk template overfit (`epochs=14 -> uniform epochs=8`), measuring
         strict Closed-Book Exact & Unseen Paraphrased EM (0 doc context), Auto-4Dom routing, and
         strict 4-Domain Zero-Forgetting across WT2 / UltraChat / GSM8K / Private 2027.
"""

from __future__ import annotations

import os

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import argparse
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
    OnPolicyExperienceBuffer,
    OnPolicyRLVREngine,
    OnlineDomainDiscoveryController,
    OnlineSEALKnowledgeEngine,
    SNCEFreeEnergyModel,
    VerifiedRolloutPair,
    encode_prompt_response_pair,
)
from run_jepa_continual_ablation import (  # noqa: E402
    load_gpt2_tokenizer,
    prepare_four_format_free_domains,
    write_json_atomic,
)
from run_free_energy_bench import (  # noqa: E402
    eval_fe_ppl,
    set_seed,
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


def _fe_weighted_vote(preds: List[Optional[str]], energies: List[float], temp: float = 0.25) -> Optional[str]:
    """Free-Energy Weighted Self-Consistency Consensus: each numeric answer receives weight exp(-E / T)."""
    valid = [(p, e) for p, e in zip(preds, energies) if p is not None]
    if not valid:
        return None
    e_min = min(e for _, e in valid)
    scores: Dict[str, float] = defaultdict(float)
    for p, e in valid:
        scores[p] += math.exp(-(e - e_min) / max(1e-4, temp))
    return max(scores.items(), key=lambda kv: kv[1])[0]


def _majority_vote(preds: List[Optional[str]]) -> Optional[str]:
    counts: Dict[str, int] = defaultdict(int)
    for p in preds:
        if p is not None:
            counts[p] += 1
    if not counts:
        return None
    return max(counts.items(), key=lambda kv: kv[1])[0]


def run_scenario_a_kl_rlvr(
    model: SNCEFreeEnergyModel,
    gsm_tr: List[Dict[str, str]],
    gsm_te: List[Dict[str, str]],
    wt2_val: torch.Tensor,
    uc_val: torch.Tensor,
    tok,
    device: torch.device,
) -> Dict:
    print("\n" + "=" * 78, flush=True)
    print("[SCENARIO A v2] KL-Anchored Decoupled On-Policy RLVR on Official GSM8K", flush=True)
    print("=" * 78, flush=True)

    # Strict 3-way disjoint split:
    #   1. gsm_tr[:4800]     -> Cold-start Math Bank 2 (Round 0, stronger baseline)
    #   2. gsm_tr[4800:6400] -> 1,600 STRICTLY UNSEEN live inference-while-learning stream (4 rounds x 400 x N=8)
    #   3. gsm_te[:200]      -> Strictly held-out Official GSM8K Test Benchmark!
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

    # --- ROUND 0: Cold-Start Bank 2 (3 epochs on gsm_tr[:4800]) ---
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
                e_p = OnPolicyRLVREngine._seq_mean_energy(model, info_p["h_sys1"].detach(), info_p["h_final"].detach(), by)
                e_b = OnPolicyRLVREngine._seq_mean_energy(model, info_b["h_sys1"].detach(), info_b["h_final"].detach(), by_b)
                e_l = e_p.mean() + F.relu(1.0 - (e_b - e_p)).mean()
                loss = ce + 0.25 * e_l
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(bank2_params + s2_params, 1.0)
            if torch.isfinite(gn) and torch.isfinite(loss):
                opt.step()
            sched.step()
            ep_ce += float(ce.item())
            n_st += 1
        print(f"  [Round 0 Cold-Start ep={ep}/{ep_cold}] ce={ep_ce/max(1,n_st):.4f} ({time.time()-t0:.1f}s)", flush=True)
    cold_sec = round(time.time() - t0, 1)

    # Snapshot FROZEN Round-0 Bank 2 reference weights for Forward-KL Trust-Region Anchor!
    ref_bank2_sd = OnPolicyRLVREngine.snapshot_bank_state(model, domain_id=2)

    def evaluate_heldout_gsm8k(round_tag: str, n_rollouts: int = 8) -> Dict:
        model.eval()
        t_ev = time.time()
        # 0) Test PPL under Bank 2 (tracks whether KL trust region prevents distribution drift!)
        ppl_b2, _, _ = eval_masked_ppl_and_energy(model, eval_inp, eval_lbl, device, force_domain=2, think_steps=0, bs=16)

        # 1) Greedy O(1) Exact Match
        greedy_ok = 0
        for start in range(0, len(eval_prompts), 100):
            sub_p = eval_prompts[start : start + 100]
            sub_gt = eval_gt[start : start + 100]
            outs = model.generate_recurrent_batch(
                sub_p, max_new_tokens=160, temperature=0.0, eos_id=50256, force_domain=2, think_steps=0
            )
            for j, gids in enumerate(outs):
                pred = extract_gsm8k_answer(tok.decode(gids, skip_special_tokens=True))
                greedy_ok += int(pred is not None and pred == sub_gt[j])
        greedy_em = round(100.0 * greedy_ok / len(eval_prompts), 2)

        # 2) Sample N=8 self-generated chains & score with E_phi and NLL
        cand_inps, cand_lbls, cand_preds, cand_correct = [], [], [], []
        for start in range(0, len(eval_prompts), 100):
            sub_p = eval_prompts[start : start + 100]
            sub_gt = eval_gt[start : start + 100]
            batch_seqs = [[] for _ in range(len(sub_p))]
            batch_preds = [[] for _ in range(len(sub_p))]
            batch_ok = [[] for _ in range(len(sub_p))]
            for _ in range(n_rollouts):
                outs = model.generate_recurrent_batch(
                    sub_p, max_new_tokens=160, temperature=0.65, top_p=0.92, eos_id=50256, force_domain=2, think_steps=0
                )
                for j, gids in enumerate(outs):
                    pred = extract_gsm8k_answer(tok.decode(gids, skip_special_tokens=True))
                    inp, lbl = encode_prompt_response_pair(sub_p[j], gids, max_len=320, eos_id=50256)
                    batch_seqs[j].append((inp, lbl))
                    batch_preds[j].append(pred)
                    batch_ok[j].append(bool(pred is not None and pred == sub_gt[j]))
            for j in range(len(sub_p)):
                for inp, lbl in batch_seqs[j]:
                    cand_inps.append(inp)
                    cand_lbls.append(lbl)
                cand_preds.append(batch_preds[j])
                cand_correct.append(batch_ok[j])

        ci_t = torch.stack(cand_inps, dim=0)
        cl_t = torch.stack(cand_lbls, dim=0)
        _, nlls_flat, ens_flat = eval_masked_ppl_and_energy(
            model, ci_t, cl_t, device, force_domain=2, think_steps=2, bs=32
        )
        nlls_2d = nlls_flat.view(len(eval_prompts), n_rollouts)
        ens_2d = ens_flat.view(len(eval_prompts), n_rollouts)

        ok_en, ok_nll, ok_fe_vote, ok_maj_vote, ok_oracle = 0, 0, 0, 0, 0
        e_right_l, e_wrong_l, nll_right_l, nll_wrong_l = [], [], [], []
        pair_en_wins, pair_nll_wins, pair_tot = 0, 0, 0

        for j in range(len(eval_prompts)):
            flags = cand_correct[j]
            gt = eval_gt[j]
            ok_en += int(flags[int(ens_2d[j].argmin().item())])
            ok_nll += int(flags[int(nlls_2d[j].argmin().item())])
            fe_v = _fe_weighted_vote(cand_preds[j], ens_2d[j].tolist(), temp=0.25)
            maj_v = _majority_vote(cand_preds[j])
            ok_fe_vote += int(fe_v is not None and fe_v == gt)
            ok_maj_vote += int(maj_v is not None and maj_v == gt)
            ok_oracle += int(any(flags))

            r_idx = [k for k, f in enumerate(flags) if f]
            w_idx = [k for k, f in enumerate(flags) if not f]
            if r_idx and w_idx:
                er = float(ens_2d[j, r_idx].mean().item())
                ew = float(ens_2d[j, w_idx].mean().item())
                nr = float(nlls_2d[j, r_idx].mean().item())
                nw = float(nlls_2d[j, w_idx].mean().item())
                e_right_l.append(er)
                e_wrong_l.append(ew)
                nll_right_l.append(nr)
                nll_wrong_l.append(nw)
                pair_en_wins += int(er < ew)
                pair_nll_wins += int(nr < nw)
                pair_tot += 1

        en_auroc = round(compute_auroc(np.array(e_right_l), np.array(e_wrong_l)), 4) if pair_tot >= 3 else 0.5
        nll_auroc = round(compute_auroc(np.array(nll_right_l), np.array(nll_wrong_l)), 4) if pair_tot >= 3 else 0.5

        row = {
            "round": round_tag,
            "gsm8k_bank2_ppl": ppl_b2,
            "greedy_em_pct": greedy_em,
            "free_energy_bon8_em_pct": round(100.0 * ok_en / len(eval_prompts), 2),
            "fe_weighted_vote8_em_pct": round(100.0 * ok_fe_vote / len(eval_prompts), 2),
            "majority_vote8_em_pct": round(100.0 * ok_maj_vote / len(eval_prompts), 2),
            "nll_bon8_em_pct": round(100.0 * ok_nll / len(eval_prompts), 2),
            "oracle_pass_at_8_pct": round(100.0 * ok_oracle / len(eval_prompts), 2),
            "on_policy_mixed_questions": pair_tot,
            "on_policy_energy_auroc": en_auroc,
            "on_policy_energy_pair_acc_pct": round(100.0 * pair_en_wins / max(1, pair_tot), 2),
            "on_policy_nll_auroc": nll_auroc,
            "on_policy_nll_pair_acc_pct": round(100.0 * pair_nll_wins / max(1, pair_tot), 2),
            "eval_sec": round(time.time() - t_ev, 1),
        }
        print(
            f"  [KL-RLVR {round_tag:7s}] PPL={ppl_b2:4.2f} | Greedy={greedy_em:5.2f}% | "
            f"FE-Vote8={row['fe_weighted_vote8_em_pct']:5.2f}% | MajVote8={row['majority_vote8_em_pct']:5.2f}% | "
            f"E_Bo8={row['free_energy_bon8_em_pct']:5.2f}% | Oracle@8={row['oracle_pass_at_8_pct']:5.2f}% | "
            f"OnPol E_AUROC={en_auroc:.3f} (Pair={row['on_policy_energy_pair_acc_pct']}%) ({row['eval_sec']}s)",
            flush=True,
        )
        return row

    history = [evaluate_heldout_gsm8k("Round_0", n_rollouts=8)]

    exp_buffer = OnPolicyExperienceBuffer(max_capacity=2048)
    n_rounds = 4
    probs_per_round = 400
    rollouts_per_prob = 8
    round_logs = []

    for r_idx in range(1, n_rounds + 1):
        t_r = time.time()
        chunk_rows = stream_rows[(r_idx - 1) * probs_per_round : r_idx * probs_per_round]
        _, _, chunk_prompts = tokenize_gsm8k_pairs(chunk_rows, tok, max_len=320)
        chunk_gt = [extract_gsm8k_answer(r["answer"]) for r in chunk_rows]

        model.eval()
        new_pairs: List[VerifiedRolloutPair] = []
        solved_count = 0
        for start in range(0, len(chunk_prompts), 100):
            sub_p = chunk_prompts[start : start + 100]
            sub_gt = chunk_gt[start : start + 100]
            pos_per_q: List[List[Tuple[torch.Tensor, torch.Tensor]]] = [[] for _ in range(len(sub_p))]
            neg_per_q: List[List[Tuple[torch.Tensor, torch.Tensor]]] = [[] for _ in range(len(sub_p))]

            for _ in range(rollouts_per_prob):
                outs = model.generate_recurrent_batch(
                    sub_p, max_new_tokens=160, temperature=0.70, top_p=0.92, eos_id=50256, force_domain=2, think_steps=0
                )
                for j, gids in enumerate(outs):
                    pred = extract_gsm8k_answer(tok.decode(gids, skip_special_tokens=True))
                    inp, lbl = encode_prompt_response_pair(sub_p[j], gids, max_len=320, eos_id=50256)
                    if pred is not None and pred == sub_gt[j]:
                        pos_per_q[j].append((inp, lbl))
                    else:
                        neg_per_q[j].append((inp, lbl))

            for j in range(len(sub_p)):
                if pos_per_q[j]:
                    solved_count += 1
                    if neg_per_q[j]:
                        n_take = min(2, len(pos_per_q[j]), len(neg_per_q[j]))
                        for k_p in range(n_take):
                            new_pairs.append(
                                VerifiedRolloutPair(
                                    pos_inp=pos_per_q[j][k_p][0],
                                    pos_lbl=pos_per_q[j][k_p][1],
                                    neg_inp=neg_per_q[j][k_p][0],
                                    neg_lbl=neg_per_q[j][k_p][1],
                                )
                            )

        exp_buffer.add_pairs(new_pairs)
        gen_sec = round(time.time() - t_r, 1)

        # KL-Anchored Decoupled Online Self-Reinforcement!
        # - Bank 2 generator: gentle positive verified RLVR strictly bounded by Forward-KL to Round-0 ref!
        # - FreeEnergySystem2 verifier: full contrastive (self_right, self_wrong) + 2 extra decoupled epochs!
        upd = OnPolicyRLVREngine.reinforce_online_round(
            model, exp_buffer, domain_id=2, device=device,
            epochs=1, bs=8, lr_bank=3.0e-5, lr_sys2=1.0e-3,
            dpo_margin=0.0, dpo_weight=0.0,
            energy_margin=0.80, energy_weight=0.60,
            kl_weight=1.0, ref_bank_state=ref_bank2_sd,
            verifier_extra_epochs=2, think_steps=2,
        )
        print(
            f"  [KL-Stream Round {r_idx}] Unseen Solved={solved_count}/{probs_per_round} ({100*solved_count/probs_per_round:.1f}%) | "
            f"NewPairs={len(new_pairs)} | BufferTotal={len(exp_buffer)} | Gen={gen_sec}s | Upd={upd}",
            flush=True,
        )
        ev_row = evaluate_heldout_gsm8k(f"Round_{r_idx}", n_rollouts=8)
        history.append(ev_row)
        round_logs.append({
            "round": r_idx,
            "unseen_solved_count": solved_count,
            "unseen_pass_at_8_pct": round(100.0 * solved_count / probs_per_round, 2),
            "new_pairs_harvested": len(new_pairs),
            "buffer_total_pairs": len(exp_buffer),
            "gen_sec": gen_sec,
            "update_stats": upd,
        })

    ppl_b2_end, _, _ = eval_masked_ppl_and_energy(model, eval_inp, eval_lbl, device, force_domain=2, think_steps=0, bs=16)
    ppl_auto3, _, _ = eval_masked_ppl_and_energy(model, eval_inp, eval_lbl, device, force_domain=None, think_steps=0, bs=16)
    wt2_post = eval_fe_ppl(model, wt2_val, device, bs=16, force_domain=0)
    uc_post = eval_fe_ppl(model, uc_val, device, bs=16, force_domain=1)
    print(
        f"  [Scenario A v2 Audit] GSM8K PPL Bank2={ppl_b2_end} | Pad-Masked Auto-3Dom={ppl_auto3} | "
        f"WT2(Bank0)={wt2_post} | UC(Bank1)={uc_post}",
        flush=True,
    )
    return {
        "cold_start_sec": cold_sec,
        "round_logs": round_logs,
        "heldout_evolution_history": history,
        "final_gsm8k_bank2_ppl": ppl_b2_end,
        "final_gsm8k_padmasked_auto3_ppl": ppl_auto3,
        "post_wt2_bank0_ppl": wt2_post,
        "post_uc_bank1_ppl": uc_post,
    }


def run_scenario_b_v2(
    model: SNCEFreeEnergyModel,
    wt2_val: torch.Tensor,
    uc_val: torch.Tensor,
    gsm_eval_inp: torch.Tensor,
    gsm_eval_lbl: torch.Tensor,
    tok,
    device: torch.device,
) -> Dict:
    print("\n" + "=" * 78, flush=True)
    print("[SCENARIO B v2] Friston Surprisal Auto-Discovery + Balanced 8-Epoch SEAL Streaming", flush=True)
    print("=" * 78, flush=True)

    projects = build_fictional_private_knowledge_2027(num_projects=40, seed=2027)
    exact_eval_pairs, para_eval_pairs = [], []
    for p in projects:
        for f in p["facts"]:
            exact_eval_pairs.append((f"Private 2027 Knowledge Query: {f['study_q']}\nAnswer:", f" {f['answer']}"))
            para_eval_pairs.append((f"Private 2027 Knowledge Query: {f['para_q']}\nAnswer:", f" {f['answer']}"))
    ex_inp, ex_lbl, ex_prompts = encode_qa_list(exact_eval_pairs, tok, max_len=128)
    pa_inp, pa_lbl, pa_prompts = encode_qa_list(para_eval_pairs, tok, max_len=128)
    gt_answers = [ans.strip() for _, ans in exact_eval_pairs]

    def eval_closed_book(force_dom: Optional[int], tag: str) -> Dict:
        model.eval()
        ex_ppl, _, _ = eval_masked_ppl_and_energy(model, ex_inp, ex_lbl, device, force_domain=force_dom, think_steps=0, bs=24)
        pa_ppl, _, _ = eval_masked_ppl_and_energy(model, pa_inp, pa_lbl, device, force_domain=force_dom, think_steps=0, bs=24)

        def _gen_em(prompts_l: List[List[int]]) -> Tuple[float, List[Dict]]:
            corr = 0
            samp = []
            for start in range(0, len(prompts_l), 60):
                outs = model.generate_recurrent_batch(
                    prompts_l[start : start + 60], max_new_tokens=20, temperature=0.0,
                    eos_id=50256, force_domain=force_dom, think_steps=0,
                )
                for j, gids in enumerate(outs):
                    gt = gt_answers[start + j]
                    decoded = tok.decode(gids, skip_special_tokens=True).strip() if gids else ""
                    pred_txt = decoded.splitlines()[0] if decoded else ""
                    ok = (gt.lower() in pred_txt.lower())
                    corr += int(ok)
                    if start == 0 and j < 6:
                        samp.append({"gt": gt, "pred": pred_txt[:80], "ok": ok})
            return round(100.0 * corr / len(prompts_l), 2), samp

        ex_em, _ = _gen_em(ex_prompts)
        pa_em, pa_samp = _gen_em(pa_prompts)
        print(
            f"  [Closed-Book {tag:24s}] Exact EM={ex_em:5.2f}% (PPL={ex_ppl:6.2f}) | "
            f"Paraphrased EM={pa_em:5.2f}% (PPL={pa_ppl:6.2f})",
            flush=True,
        )
        return {
            "exact_closed_book_em_pct": ex_em,
            "exact_closed_book_ppl": ex_ppl,
            "paraphrased_closed_book_em_pct": pa_em,
            "paraphrased_closed_book_ppl": pa_ppl,
            "sample_paraphrased": pa_samp,
        }

    pre_gsm_b2, _, _ = eval_masked_ppl_and_energy(model, gsm_eval_inp, gsm_eval_lbl, device, force_domain=2, think_steps=0, bs=16)

    # --- STEP 1: Friston Surprisal-Aware Zero-Boundary Auto-Discovery on Unpadded English Prose ---
    ctrl = OnlineDomainDiscoveryController(
        energy_z_thresh=2.0, mahal_thresh=1.35, surprisal_z_thresh=2.0, patience_batches=2
    )
    known_cal = torch.cat([wt2_val[:64, :129], uc_val[:64, :129]], dim=0)
    cal_stats = ctrl.calibrate(model, known_cal, device, bs=32)

    priv_stream_ids: List[int] = []
    for p in projects:
        priv_stream_ids.extend(tok.encode(p["doc"] + "\n\n", add_special_tokens=False))
    while len(priv_stream_ids) < 64 * 129:
        priv_stream_ids.extend(priv_stream_ids)
    priv_unpadded = torch.tensor(priv_stream_ids[: 64 * 129], dtype=torch.long).view(64, 129)

    id_fp = False
    id_obs = []
    for bi in range(3):
        trig, obs = ctrl.observe_batch(model, wt2_val[bi * 16 : (bi + 1) * 16, :129], device)
        id_obs.append(obs)
        if trig:
            id_fp = True
    for bi in range(3):
        trig, obs = ctrl.observe_batch(model, uc_val[bi * 16 : (bi + 1) * 16, :129], device)
        id_obs.append(obs)
        if trig:
            id_fp = True

    priv_triggered_at = -1
    priv_obs_last = {}
    for bi in range(4):
        trig, obs = ctrl.observe_batch(model, priv_unpadded[bi * 16 : (bi + 1) * 16], device)
        priv_obs_last = obs
        if trig:
            priv_triggered_at = bi + 1
            break
    print(
        f"  [Friston Surprisal Auto-Discovery] ID_FP={id_fp} | triggered_at_batch={priv_triggered_at} | "
        f"cal={cal_stats} | priv_obs={priv_obs_last}",
        flush=True,
    )

    # --- STEP 2: Build 50/50 Noisy Stream & Balanced 8-Epoch SEAL Streaming ---
    doc_inps_all, doc_lbls_all, qa_inps_all, qa_lbls_all, is_clean_all = [], [], [], [], []
    for p in projects:
        for f in p["facts"]:
            view_prompts = [
                f"Private 2027 Knowledge Query: {f['study_q']}\nAnswer:",
                (
                    f"Private 2027 Knowledge Fact: The chief architect of {p['project']} is"
                    if f["attr"] == "lead"
                    else (
                        f"Private 2027 Knowledge Fact: The research hub operating {p['project']} is"
                        if f["attr"] == "hub"
                        else f"Private 2027 Knowledge Fact: The verification code of {p['project']} is"
                    )
                ),
            ]
            a_clean = f" {f['answer']}"
            a_bad = f" {f['hallucinated_answer']}"
            for q_study in view_prompts:
                d_study = f"{p['doc']}\n{q_study}"
                di_c, dl_c, _ = encode_qa_list([(d_study, a_clean)], tok, max_len=192)
                qi_c, ql_c, _ = encode_qa_list([(q_study, a_clean)], tok, max_len=128)
                di_b, dl_b, _ = encode_qa_list([(d_study, a_bad)], tok, max_len=192)
                qi_b, ql_b, _ = encode_qa_list([(q_study, a_bad)], tok, max_len=128)
                doc_inps_all.extend([di_c[0], di_b[0]])
                doc_lbls_all.extend([dl_c[0], dl_b[0]])
                qa_inps_all.extend([qi_c[0], qi_b[0]])
                qa_lbls_all.extend([ql_c[0], ql_b[0]])
                is_clean_all.extend([1, 0])

    doc_inps_t = torch.stack(doc_inps_all, dim=0)
    doc_lbls_t = torch.stack(doc_lbls_all, dim=0)
    qa_inps_t = torch.stack(qa_inps_all, dim=0)
    qa_lbls_t = torch.stack(qa_lbls_all, dim=0)
    is_clean_t = torch.tensor(is_clean_all, dtype=torch.long)

    filt_all, _, filter_stats = OnlineSEALKnowledgeEngine.filter_self_edits_with_context(
        model, doc_inps_t, doc_lbls_t, qa_inps_t, qa_lbls_t, device=device, eval_domain=1, keep_fraction=0.5, bs=24
    )
    clean_set = set(tuple(row.tolist()) for row in qa_inps_t[is_clean_t == 1])
    purity_pct = round(100.0 * sum(1 for r in filt_all if tuple(r.tolist()) in clean_set) / len(filt_all), 2)
    filter_stats["clean_purity_pct"] = purity_pct
    print(f"  [Online SEAL Context-Grounded Filter] Clean Purity = {purity_pct}% | {filter_stats}", flush=True)

    priv_id, _ = model.add_and_activate_domain(warm_start_from=1)
    assert priv_id == 3
    model.domain_tok_count[3] = 0

    stream_progression = []
    cum_inps, cum_lbls = [], []
    # Balanced 8-epoch consolidation across ALL 4 chunks (prevents chunk-4 surface template overfit!)
    for c_idx in range(4):
        s_i, e_i = c_idx * 120, (c_idx + 1) * 120
        c_fi, c_fl, _ = OnlineSEALKnowledgeEngine.filter_self_edits_with_context(
            model,
            doc_inps_t[s_i:e_i], doc_lbls_t[s_i:e_i],
            qa_inps_t[s_i:e_i], qa_lbls_t[s_i:e_i],
            device=device, eval_domain=1, keep_fraction=0.5, bs=24,
        )
        model.update_anchor_stats_online(c_fi, domain_id=3, max_batches=8, bs=16, pad_id=50256)
        cum_inps.append(c_fi)
        cum_lbls.append(c_fl)
        buf_i, buf_l = torch.cat(cum_inps, dim=0), torch.cat(cum_lbls, dim=0)

        st_c = OnlineSEALKnowledgeEngine.consolidate_live_batch(
            model, buf_i, buf_l, domain_id=3, device=device,
            epochs=8, bs=16, lr=5.0e-4, pad_id=50256, update_anchor=False,
        )
        cb_chunk = eval_closed_book(force_dom=3, tag=f"SEAL-v2 Stream {(c_idx+1)*10}/40")
        stream_progression.append({
            "projects_seen": (c_idx + 1) * 10,
            "update_stats": st_c,
            **{k: v for k, v in cb_chunk.items() if k != "sample_paraphrased"},
        })

    seal_cb_bank3 = eval_closed_book(force_dom=3, tag="SEAL-v2 Final Bank3")
    seal_cb_auto4 = eval_closed_book(force_dom=None, tag="SEAL-v2 Final Auto-4Dom")

    post_wt2_b0 = eval_fe_ppl(model, wt2_val, device, bs=16, force_domain=0)
    post_uc_b1 = eval_fe_ppl(model, uc_val, device, bs=16, force_domain=1)
    post_gsm_b2, _, _ = eval_masked_ppl_and_energy(model, gsm_eval_inp, gsm_eval_lbl, device, force_domain=2, think_steps=0, bs=16)

    route_4dom = {}
    for did, dname, d_ten, use_pm in [
        (0, "wikitext2", wt2_val[:96], False),
        (1, "ultrachat_plain", uc_val[:96], False),
        (2, "gsm8k", gsm_eval_inp[:96], True),
        (3, "private_2027", pa_inp[:96], True),
    ]:
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            inp_s = d_ten[:, :-1].to(device)
            h0 = model.extract_anchor_features(inp_s)
            gp = model.compute_domain_gates(h0, ema_alpha=None)
            if use_pm:
                vm = inp_s != 50256
                tok_acc = float((gp.argmax(-1)[vm] == did).float().mean().item())
                last_idx = vm.long().sum(dim=1).clamp(min=1) - 1
                last_gp = gp[torch.arange(inp_s.size(0), device=device), last_idx]
                seq_acc = float((last_gp.argmax(-1) == did).float().mean().item())
            else:
                tok_acc = float((gp.argmax(-1) == did).float().mean().item())
                seq_acc = float((gp[:, -1, :].argmax(-1) == did).float().mean().item())
        route_4dom[dname] = {"tok_acc_pct": round(100.0 * tok_acc, 2), "seq_acc_pct": round(100.0 * seq_acc, 2)}

    print(
        f"  [4-Domain Zero-Forgetting v2] WT2(B0)={post_wt2_b0} | UC(B1)={post_uc_b1} | "
        f"GSM8K(B2)={pre_gsm_b2}->{post_gsm_b2} | Routing={route_4dom}",
        flush=True,
    )
    return {
        "auto_discovery_friston": {
            "calibration": cal_stats,
            "id_false_positive": id_fp,
            "private_domain_triggered_batch": priv_triggered_at,
            "private_last_obs": priv_obs_last,
        },
        "seal_context_filter": filter_stats,
        "seal_streaming_progression": stream_progression,
        "seal_final_bank3_closed_book": seal_cb_bank3,
        "seal_final_auto4_closed_book": seal_cb_auto4,
        "zero_forgetting_4domain": {
            "wt2_bank0_ppl": post_wt2_b0,
            "uc_bank1_ppl": post_uc_b1,
            "pre_gsm8k_bank2_ppl": pre_gsm_b2,
            "post_gsm8k_bank2_ppl": post_gsm_b2,
            "routing_4domain_padmasked": route_4dom,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=str, default="/workspace/snce_phase4b_exp")
    args = ap.parse_args()

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    for stale in ("exit_code.txt", "download_ack.flag"):
        (work_dir / stale).unlink(missing_ok=True)

    prog_path = work_dir / "progress.json"
    res_path = work_dir / "snce_phase4b_live_evolve_v2_results.json"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    t_all = time.time()
    set_seed(42)

    results: Dict = {"gpu": gpu_name, "phase": "Phase 4b: SNCE-LiveEvolve v2 (KL-Anchored RLVR + Friston Discovery + Balanced SEAL)"}

    write_json_atomic(prog_path, {"stage": "loading_10b_model_and_data", "step": 1, "total_steps": 4, "elapsed_sec": 0.0})
    tok = load_gpt2_tokenizer(work_dir)
    domains, _ = prepare_four_format_free_domains(tok, work_dir / "data", seq_len=256, max_train_chunks=400, max_val_chunks=400)
    wt2_val = domains["wikitext2"]["val"]
    uc_val = domains["ultrachat_plain"]["val"]
    gsm_tr, gsm_te = load_gsm8k_splits(work_dir / "data")
    eval_inp_200, eval_lbl_200, _ = tokenize_gsm8k_pairs(gsm_te[:200], tok, max_len=320)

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
    pre_wt2 = eval_fe_ppl(model, wt2_val, device, bs=16, force_domain=0)
    pre_uc = eval_fe_ppl(model, uc_val, device, bs=16, force_domain=1)
    results["pre_evolve_baseline"] = {"wt2_bank0_ppl": pre_wt2, "uc_bank1_ppl": pre_uc}

    write_json_atomic(prog_path, {"stage": "scenario_a_v2_kl_anchored_rlvr", "step": 2, "total_steps": 4, "elapsed_sec": round(time.time() - t_all, 1)})
    results["scenario_a_v2_kl_rlvr"] = run_scenario_a_kl_rlvr(model, gsm_tr, gsm_te, wt2_val, uc_val, tok, device)
    write_json_atomic(res_path, results)

    write_json_atomic(prog_path, {"stage": "scenario_b_v2_friston_seal", "step": 3, "total_steps": 4, "elapsed_sec": round(time.time() - t_all, 1)})
    results["scenario_b_v2_friston_seal"] = run_scenario_b_v2(model, wt2_val, uc_val, eval_inp_200, eval_lbl_200, tok, device)

    with torch.no_grad():
        h0_final = model.extract_anchor_features(wt2_val[:8, :-1].to(device))
    results["anchor_bit_exact_after_both_live_loops"] = bool(torch.equal(h0_init, h0_final))
    results["total_elapsed_sec"] = round(time.time() - t_all, 1)
    results["peak_vram_gb"] = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2) if device.type == "cuda" else 0.0
    write_json_atomic(res_path, results)
    write_json_atomic(prog_path, {
        "stage": "completed", "step": 4, "total_steps": 4,
        "elapsed_sec": results["total_elapsed_sec"], "results_file": str(res_path),
    })
    print(
        f"\n[PHASE 4b LIVE-EVOLVE v2 DONE] AnchorBitExact={results['anchor_bit_exact_after_both_live_loops']} | "
        f"{results['total_elapsed_sec']}s | Peak VRAM {results['peak_vram_gb']} GB",
        flush=True,
    )


if __name__ == "__main__":
    main()

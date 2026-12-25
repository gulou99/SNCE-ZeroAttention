"""Phase 4 (SNCE-LiveEvolve): Real-Time Inference-While-Learning & Self-Reinforcement on 417M 10B Model.

Empirically validates BOTH real-time inference-while-learning loops on the real 417M 10B-token
`SNCE-ZeroAttention-10B-Chat` checkpoint (zero-loss upgraded to `SNCE-FreeEnergy-10B-LiveEvolve`):

  - Scenario A (Live On-Policy RLVR Self-Reinforcement While Reasoning on Official GSM8K):
      * Cold-start isolated Bank 2 (Math) + FreeEnergySystem2 on `gsm_tr[:4000]` (Round 0).
      * Stream 1,400 STRICTLY UNSEEN GSM8K problems (`gsm_tr[4000:5400]`) across 4 live rounds
        (350 problems/round): model infers live via O(1) batched decoding (`N=6` rollouts),
        verifies final numeric answers, harvests matched `(self_right, self_wrong)` pairs
        (ZERO external ground-truth solutions used!), and reinforces ONLY Bank 2 + E_phi online.
      * Evaluates after EVERY round (0 -> 1 -> 2 -> 3 -> 4) on strictly held-out official GSM8K
        test set (`gsm_te[:200]`): Greedy EM, On-Policy Free-Energy Best-of-6 EM, NLL Best-of-6 EM,
        On-Policy Self-Sample AUROC, and strict Base/Chat Zero-Forgetting!

  - Scenario B (Live Private-Knowledge Acquisition While Chatting via Online SEAL + Pad-Masked Routing):
      * 40 completely fictional 2027 research projects (120 verifiable facts, 0% pretraining overlap).
      * Autonomous Zero-Boundary Detection (`OnlineDomainDiscoveryController`) triggers isolated Bank 3.
      * Mixes 50% clean self-edit Q&A notes with 50% fluent hallucinated attribute-swapped notes;
        `OnlineSEALKnowledgeEngine` filters notes using document-grounded Free-Energy consistency
        and streams clean notes into Bank 3 across 4 live chunks (10 -> 20 -> 30 -> 40 projects).
      * Evaluates STRICT CLOSED-BOOK recall (ZERO document context in prompt!) on BOTH exact
        and unseen paraphrased questions, compares Unfiltered Noisy vs SEAL-Filtered live learning,
        and audits 4-Domain Zero-Forgetting (Base WT2, Chat UC, Math GSM8K, Private2027) +
        Pad-Masked 4-Domain Causal Auto-Routing!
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


# ==============================================================================
# SCENARIO B DATA: 40 COMPLETELY FICTIONAL 2027 PRIVATE RESEARCH PROJECTS (120 FACTS)
# ==============================================================================

_PROJ_PREFIX = [
    "Solis", "Aethel", "Valkyr", "Cygnus", "Orpheus", "Nereid", "Hyperion", "Kestrel",
    "Zephyr", "Borealis", "Halcyon", "Vesper", "Lyra", "Tethys", "Chronos", "Aegis",
    "Caelum", "Myrmidon", "Sovereign", "Pyxis", "Thalassa", "Argonaut", "Vanguard", "Erebus",
    "Polaris", "Helios", "Cassiopeia", "Meridian", "Onyx", "Quasar", "Vortex", "Altair",
    "Draco", "Elysium", "Fenix", "Glacier", "Horizon", "Icarus", "Jovian", "Krypton",
]
_FIRST_NAMES = [
    "Kaelen", "Seraphina", "Orin", "Talia", "Marek", "Lyric", "Dorian", "Nadia",
    "Corvus", "Elowen", "Bastian", "Vespera", "Cyrus", "Aurelia", "Soren", "Linnea",
    "Gideon", "Isolde", "Ronan", "Freya", "Lucian", "Astrid", "Cassian", "Maeve",
    "Evander", "Sylvie", "Alaric", "Celine", "Theron", "Mireille", "Joren", "Elara",
    "Torin", "Sabine", "Darius", "Noemi", "Valen", "Yvette", "Kieran", "Zara",
]
_LAST_NAMES = [
    "Vorn", "Kovacs", "Halloway", "Sato", "Delacroix", "Lindqvist", "Moreau", "Okafor",
    "Bramwell", "Takahashi", "Vandenberg", "Castellano", "Nystrom", "Kessler", "Alverez", "Bouchard",
    "Calderon", "Hargreaves", "Ishikawa", "Kowalski", "Marchetti", "Pellegrini", "Rostova", "Solberg",
    "Toussaint", "Vermeer", "Whitaker", "Zelinski", "Ashford", "Beaumont", "Cromwell", "Davenport",
    "Edelstein", "Falkenberg", "Grimaldi", "Holmberg", "Ivanova", "Jorgensen", "Kallisto", "Lovelace",
]
_HUBS = [
    "Zephyria Station", "New Geneva Vault", "Svalbard Spire", "Atacama Array",
    "Kyoto Photon Hub", "Reykjavik Basin", "Zurich Cryo-Dome", "Oslo Fjord Lab",
    "Singapore Nexus", "Vancouver Reef Lab", "Munich Quantum Park", "Helsinki Boreal Center",
    "Denver High-Alt Lab", "Perth Southern Core", "Toronto Lakefront Hub", "Lyon Fusion Lab",
    "Stuttgart Optics Hall", "Graz Alpine Vault", "Aarhus Coastal Lab", "Delft Silicon Quay",
    "Lausanne Alpine Core", "Uppsala Polar Wing", "Bologna Grid Tower", "Porto Atlantic Lab",
    "Osaka Harbor Core", "Fukuoka Lattice Lab", "Daejeon Ion Park", "Taipei Nano Foundry",
    "Auckland Rift Lab", "Hobart Southern Pier", "Calgary Foothill Hub", "Montreal Cryo Tower",
    "Bristol Tidal Lab", "Edinburgh Firth Core", "Dresden Wafer Hall", "Ghent Biophoton Lab",
    "Toulouse Orbital Wing", "Bilbao Estuary Hub", "Brno Lattice Center", "Tallinn Baltic Vault",
]
_PARTNERS = [
    "Helios BioDynamics", "Aether Grid Corp", "Nordic Photonic", "Meridian Cryogenics",
    "Vanguard Synthetics", "Polaris Robotics", "Caelum Materials", "Cobalt MicroSystems",
    "Stratos Propulsion", "Aurora Superconductors", "Boreal NeuroTech", "Solstice Energy",
    "Apex Lattice Works", "Titan Optoelectronics", "Nautilus Oceanics", "Prism Quantum",
    "Orbital Forge Inc", "Kestrel Avionics", "Halcyon BioLabs", "Veritas Computing",
]


def build_fictional_private_knowledge_2027(num_projects: int = 40, seed: int = 2027) -> List[Dict]:
    """Generate 40 completely fictional 2027 private research projects (120 verifiable facts, 0% web overlap)."""
    rng = random.Random(seed)
    projects = []
    for i in range(num_projects):
        proj = f"Project {_PROJ_PREFIX[i]}-{10 + i}"
        lead = f"Dr. {_FIRST_NAMES[i]} {_LAST_NAMES[i]}"
        hub = _HUBS[i]
        code = f"{chr(65 + (i % 26))}{chr(65 + ((i * 7 + 3) % 26))}-{200 + i * 17}"
        partner = _PARTNERS[i % len(_PARTNERS)]
        doc = (
            f"Internal Technical Briefing (2027): {proj} is directed by chief architect {lead} "
            f"at {hub}. Its primary verification code is {code}, developed in partnership with {partner}."
        )
        # 3 verifiable facts per project, each with (study Q phrasing, unseen paraphrased eval Q, exact answer)
        facts = [
            {
                "attr": "lead",
                "study_q": f"Who is the chief architect directing {proj}?",
                "para_q": f"Name the lead scientist in charge of {proj}.",
                "answer": lead,
            },
            {
                "attr": "hub",
                "study_q": f"Where is {proj} located?",
                "para_q": f"At which research facility is {proj} operated?",
                "answer": hub,
            },
            {
                "attr": "code",
                "study_q": f"What is the verification code assigned to {proj}?",
                "para_q": f"Provide the primary access verification code for {proj}.",
                "answer": code,
            },
        ]
        projects.append({"id": i, "project": proj, "doc": doc, "facts": facts})

    # Attach realistic hallucinated (swapped-entity) distractors for SEAL 50/50 noise filtering!
    for i, p in enumerate(projects):
        other = projects[(i + 13) % num_projects]
        for f_idx, f in enumerate(p["facts"]):
            f["hallucinated_answer"] = other["facts"][f_idx]["answer"]
    return projects


def encode_qa_list(
    pairs: List[Tuple[str, str]], tok, max_len: int = 192, eos_id: int = 50256
) -> Tuple[torch.Tensor, torch.Tensor, List[List[int]]]:
    inps, lbls, p_ids_list = [], [], []
    for prompt, ans in pairs:
        p_ids = tok.encode(prompt, add_special_tokens=False)
        a_ids = tok.encode(ans, add_special_tokens=False)
        p_ids_list.append(p_ids[: max_len - 24])
        inp, lbl = encode_prompt_response_pair(p_ids, a_ids, max_len=max_len, eos_id=eos_id)
        inps.append(inp)
        lbls.append(lbl)
    return torch.stack(inps, dim=0), torch.stack(lbls, dim=0), p_ids_list


# ==============================================================================
# SCENARIO A: LIVE ON-POLICY RLVR SELF-REINFORCEMENT ON OFFICIAL GSM8K STREAM
# ==============================================================================

def run_scenario_a_live_rlvr(
    model: SNCEFreeEnergyModel,
    gsm_tr: List[Dict[str, str]],
    gsm_te: List[Dict[str, str]],
    wt2_val: torch.Tensor,
    uc_val: torch.Tensor,
    tok,
    device: torch.device,
) -> Dict:
    print("\n" + "=" * 78, flush=True)
    print("[SCENARIO A] Live Inference-While-Learning: On-Policy RLVR on Official GSM8K", flush=True)
    print("=" * 78, flush=True)

    # Strict 3-way disjoint split:
    #   1. gsm_tr[:4000]     -> Cold-start Math Bank 2 (Round 0)
    #   2. gsm_tr[4000:5400] -> 1,400 STRICTLY UNSEEN live inference-while-learning stream (4 rounds x 350)
    #   3. gsm_te[:200]      -> Strictly held-out Official GSM8K Test Benchmark!
    cold_rows = gsm_tr[:4000]
    stream_rows = gsm_tr[4000:5400]
    eval_rows = gsm_te[:200]

    cold_inp, cold_lbl, _ = tokenize_gsm8k_pairs(cold_rows, tok, max_len=320)
    eval_inp, eval_lbl, eval_prompts = tokenize_gsm8k_pairs(eval_rows, tok, max_len=320)
    eval_gt = [extract_gsm8k_answer(r["answer"]) for r in eval_rows]

    # Allocate Bank 2 (Isolated Math Bank, warm-started from Bank 1 Chat) & profile PAD-MASKED anchor stats!
    math_id, _ = model.add_and_activate_domain(warm_start_from=1)
    assert math_id == 2
    model.record_anchor_stats(cold_inp[:2048], domain_id=2, max_batches=64, bs=32, reset=True, pad_id=50256)

    # Unlock ONLY Bank 2 + FreeEnergySystem2 (Base Bank 0, Chat Bank 1, Backbone & Layer-0 100% FROZEN!)
    bank2_params = [p for blk in model.blocks for p in blk["schemas"].banks[2].parameters()]
    s2_params = list(model.system2.parameters())
    for p in bank2_params + s2_params:
        p.requires_grad = True

    # Pre-generate cold-start corrupted pairs for initial E_phi warm-start
    rng_cold = random.Random(101)
    cold_bad_rows = [{"question": r["question"], "answer": corrupt_gsm8k_solution(r["answer"], rng_cold)} for r in cold_rows]
    cold_bad_inp, cold_bad_lbl, _ = tokenize_gsm8k_pairs(cold_bad_rows, tok, max_len=320)

    # --- ROUND 0: Cold-Start Bank 2 (3 epochs on gsm_tr[:4000]) ---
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

    # Helper: comprehensive held-out evaluation on gsm_te[:200] (Greedy + N=6 Free-Energy Rerank + NLL Rerank + On-Policy AUROC!)
    def evaluate_heldout_gsm8k(round_tag: str, n_rollouts: int = 6) -> Dict:
        model.eval()
        t_ev = time.time()
        # 1) Greedy O(1) Exact Match (K=0 fast generator)
        greedy_ok = 0
        for start in range(0, len(eval_prompts), 100):
            sub_p = eval_prompts[start : start + 100]
            sub_gt = eval_gt[start : start + 100]
            outs = model.generate_recurrent_batch(
                sub_p, max_new_tokens=150, temperature=0.0, eos_id=50256, force_domain=2, think_steps=0
            )
            for j, gids in enumerate(outs):
                pred = extract_gsm8k_answer(tok.decode(gids, skip_special_tokens=True))
                greedy_ok += int(pred is not None and pred == sub_gt[j])
        greedy_em = round(100.0 * greedy_ok / len(eval_prompts), 2)

        # 2) Sample N=6 self-generated chains per question at temp=0.65 & score with E_phi and NLL
        cand_inps, cand_lbls, cand_correct = [], [], []
        for start in range(0, len(eval_prompts), 100):
            sub_p = eval_prompts[start : start + 100]
            sub_gt = eval_gt[start : start + 100]
            batch_seqs = [[] for _ in range(len(sub_p))]
            batch_ok = [[] for _ in range(len(sub_p))]
            for _ in range(n_rollouts):
                outs = model.generate_recurrent_batch(
                    sub_p, max_new_tokens=150, temperature=0.65, top_p=0.92, eos_id=50256, force_domain=2, think_steps=0
                )
                for j, gids in enumerate(outs):
                    pred = extract_gsm8k_answer(tok.decode(gids, skip_special_tokens=True))
                    inp, lbl = encode_prompt_response_pair(sub_p[j], gids, max_len=320, eos_id=50256)
                    batch_seqs[j].append((inp, lbl))
                    batch_ok[j].append(bool(pred is not None and pred == sub_gt[j]))
            for j in range(len(sub_p)):
                for inp, lbl in batch_seqs[j]:
                    cand_inps.append(inp)
                    cand_lbls.append(lbl)
                cand_correct.append(batch_ok[j])

        ci_t = torch.stack(cand_inps, dim=0)
        cl_t = torch.stack(cand_lbls, dim=0)
        _, nlls_flat, ens_flat = eval_masked_ppl_and_energy(
            model, ci_t, cl_t, device, force_domain=2, think_steps=2, bs=32
        )
        nlls_2d = nlls_flat.view(len(eval_prompts), n_rollouts)
        ens_2d = ens_flat.view(len(eval_prompts), n_rollouts)
        comb_2d = ens_2d + 0.15 * nlls_2d

        ok_en, ok_nll, ok_comb, ok_oracle = 0, 0, 0, 0
        e_right_list, e_wrong_list, nll_right_list, nll_wrong_list = [], [], [], []
        pair_en_wins, pair_nll_wins, pair_tot = 0, 0, 0
        for j in range(len(eval_prompts)):
            flags = cand_correct[j]
            ok_en += int(flags[int(ens_2d[j].argmin().item())])
            ok_nll += int(flags[int(nlls_2d[j].argmin().item())])
            ok_comb += int(flags[int(comb_2d[j].argmin().item())])
            ok_oracle += int(any(flags))

            # Collect genuine on-policy (self_right vs self_wrong) stats on mixed test questions!
            r_idx = [k for k, f in enumerate(flags) if f]
            w_idx = [k for k, f in enumerate(flags) if not f]
            if r_idx and w_idx:
                er = float(ens_2d[j, r_idx].mean().item())
                ew = float(ens_2d[j, w_idx].mean().item())
                nr = float(nlls_2d[j, r_idx].mean().item())
                nw = float(nlls_2d[j, w_idx].mean().item())
                e_right_list.append(er)
                e_wrong_list.append(ew)
                nll_right_list.append(nr)
                nll_wrong_list.append(nw)
                pair_en_wins += int(er < ew)
                pair_nll_wins += int(nr < nw)
                pair_tot += 1

        # Pad-masked 3-domain auto-routing check on GSM8K eval!
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            inp_g = eval_inp[:96, :-1].to(device)
            h0_g = model.extract_anchor_features(inp_g)
            gp_g = model.compute_domain_gates(h0_g, ema_alpha=None)
            valid_g = inp_g != 50256
            gsm_tok_route = round(100.0 * float((gp_g.argmax(-1)[valid_g] == 2).float().mean().item()), 2)
            last_idx_g = valid_g.long().sum(dim=1).clamp(min=1) - 1
            last_gp_g = gp_g[torch.arange(inp_g.size(0), device=device), last_idx_g]
            gsm_seq_route = round(100.0 * float((last_gp_g.argmax(-1) == 2).float().mean().item()), 2)

        en_auroc = round(compute_auroc(np.array(e_right_list), np.array(e_wrong_list)), 4) if pair_tot >= 3 else 0.5
        nll_auroc = round(compute_auroc(np.array(nll_right_list), np.array(nll_wrong_list)), 4) if pair_tot >= 3 else 0.5

        row = {
            "round": round_tag,
            "greedy_em_pct": greedy_em,
            "free_energy_bon6_em_pct": round(100.0 * ok_en / len(eval_prompts), 2),
            "nll_bon6_em_pct": round(100.0 * ok_nll / len(eval_prompts), 2),
            "combined_bon6_em_pct": round(100.0 * ok_comb / len(eval_prompts), 2),
            "oracle_pass_at_6_pct": round(100.0 * ok_oracle / len(eval_prompts), 2),
            "on_policy_mixed_questions": pair_tot,
            "on_policy_energy_auroc": en_auroc,
            "on_policy_energy_pair_acc_pct": round(100.0 * pair_en_wins / max(1, pair_tot), 2),
            "on_policy_nll_auroc": nll_auroc,
            "on_policy_nll_pair_acc_pct": round(100.0 * pair_nll_wins / max(1, pair_tot), 2),
            "gsm8k_nonpad_tok_route_acc_pct": gsm_tok_route,
            "gsm8k_seq_route_acc_pct": gsm_seq_route,
            "eval_sec": round(time.time() - t_ev, 1),
        }
        print(
            f"  [Live-RLVR {round_tag:7s}] Greedy={row['greedy_em_pct']:5.2f}% | "
            f"E_phi Bo6={row['free_energy_bon6_em_pct']:5.2f}% | NLL Bo6={row['nll_bon6_em_pct']:5.2f}% | "
            f"Comb Bo6={row['combined_bon6_em_pct']:5.2f}% | Oracle@6={row['oracle_pass_at_6_pct']:5.2f}% | "
            f"OnPol E_AUROC={en_auroc:.3f} (Pair={row['on_policy_energy_pair_acc_pct']}%) | "
            f"Route(nonpad)={gsm_tok_route}% ({row['eval_sec']}s)",
            flush=True,
        )
        return row

    history = [evaluate_heldout_gsm8k("Round_0", n_rollouts=6)]

    # --- LIVE ONLINE EVOLUTION ROUNDS 1..4 (350 STRICTLY UNSEEN PROBLEMS PER ROUND!) ---
    exp_buffer = OnPolicyExperienceBuffer(max_capacity=2048)
    n_rounds = 4
    probs_per_round = 350
    rollouts_per_prob = 6
    round_logs = []

    for r_idx in range(1, n_rounds + 1):
        t_r = time.time()
        chunk_rows = stream_rows[(r_idx - 1) * probs_per_round : r_idx * probs_per_round]
        _, _, chunk_prompts = tokenize_gsm8k_pairs(chunk_rows, tok, max_len=320)
        chunk_gt = [extract_gsm8k_answer(r["answer"]) for r in chunk_rows]

        # 1) Live O(1) Batched Inference on 350 unseen problems (N=6 rollouts each = 2,100 chains!)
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
                    sub_p, max_new_tokens=150, temperature=0.70, top_p=0.92, eos_id=50256, force_domain=2, think_steps=0
                )
                for j, gids in enumerate(outs):
                    pred = extract_gsm8k_answer(tok.decode(gids, skip_special_tokens=True))
                    inp, lbl = encode_prompt_response_pair(sub_p[j], gids, max_len=320, eos_id=50256)
                    if pred is not None and pred == sub_gt[j]:
                        pos_per_q[j].append((inp, lbl))
                    else:
                        neg_per_q[j].append((inp, lbl))

            # Harvest up to 2 matched (self_right, self_wrong) pairs per solved unseen problem!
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

        # 2) Live On-Policy Self-Reinforcement Update (ONLY Bank 2 + FreeEnergySystem2!)
        upd = OnPolicyRLVREngine.reinforce_online_round(
            model, exp_buffer, domain_id=2, device=device,
            epochs=2, bs=8, lr_bank=1.2e-4, lr_sys2=8.0e-4,
            dpo_margin=0.25, dpo_weight=0.20, energy_margin=0.80, energy_weight=0.60,
            think_steps=2,
        )
        print(
            f"  [Stream Round {r_idx}] Unseen Solved={solved_count}/{probs_per_round} ({100*solved_count/probs_per_round:.1f}%) | "
            f"NewPairs={len(new_pairs)} | BufferTotal={len(exp_buffer)} | Gen={gen_sec}s | Upd={upd}",
            flush=True,
        )
        ev_row = evaluate_heldout_gsm8k(f"Round_{r_idx}", n_rollouts=6)
        history.append(ev_row)
        round_logs.append({
            "round": r_idx,
            "unseen_solved_count": solved_count,
            "unseen_pass_at_6_pct": round(100.0 * solved_count / probs_per_round, 2),
            "new_pairs_harvested": len(new_pairs),
            "buffer_total_pairs": len(exp_buffer),
            "gen_sec": gen_sec,
            "update_stats": upd,
        })

    # Verify GSM8K Test PPL after live evolution (both Bank 2 and Pad-Masked Auto-3Dom!)
    ppl_b2_s1, _, _ = eval_masked_ppl_and_energy(model, eval_inp, eval_lbl, device, force_domain=2, think_steps=0, bs=16)
    ppl_auto3, _, _ = eval_masked_ppl_and_energy(model, eval_inp, eval_lbl, device, force_domain=None, think_steps=0, bs=16)
    wt2_post_a = eval_fe_ppl(model, wt2_val, device, bs=16, force_domain=0)
    uc_post_a = eval_fe_ppl(model, uc_val, device, bs=16, force_domain=1)
    print(
        f"  [Scenario A End Audit] GSM8K PPL Bank2={ppl_b2_s1} | Pad-Masked Auto-3Dom={ppl_auto3} | "
        f"WT2(Bank0)={wt2_post_a} | UC(Bank1)={uc_post_a}",
        flush=True,
    )
    return {
        "cold_start_sec": cold_sec,
        "round_logs": round_logs,
        "heldout_evolution_history": history,
        "final_gsm8k_bank2_ppl": ppl_b2_s1,
        "final_gsm8k_padmasked_auto3_ppl": ppl_auto3,
        "post_wt2_bank0_ppl": wt2_post_a,
        "post_uc_bank1_ppl": uc_post_a,
    }


# ==============================================================================
# SCENARIO B: LIVE PRIVATE-KNOWLEDGE ACQUISITION WHILE CHATTING (ONLINE SEAL)
# ==============================================================================

def run_scenario_b_live_seal_knowledge(
    model: SNCEFreeEnergyModel,
    wt2_val: torch.Tensor,
    uc_val: torch.Tensor,
    gsm_eval_inp: torch.Tensor,
    gsm_eval_lbl: torch.Tensor,
    tok,
    device: torch.device,
) -> Dict:
    print("\n" + "=" * 78, flush=True)
    print("[SCENARIO B] Live Private-Knowledge Acquisition While Chatting (40 Fictional 2027 Projects)", flush=True)
    print("=" * 78, flush=True)

    projects = build_fictional_private_knowledge_2027(num_projects=40, seed=2027)

    # Build strict CLOSED-BOOK evaluation sets (ZERO document context in prompt!)
    exact_eval_pairs: List[Tuple[str, str]] = []
    para_eval_pairs: List[Tuple[str, str]] = []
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

        ex_em, ex_samp = _gen_em(ex_prompts)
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

    # --- STEP 0: Pre-Learning Closed-Book Baseline (Zero Exposure -> should be ~0%!) ---
    pre_cb = eval_closed_book(force_dom=1, tag="Pre-Learn (Chat Bank1)")

    # Snapshot Bank 2 GSM8K PPL BEFORE Bank 3 private-knowledge learning (for 4-domain zero-forgetting proof!)
    pre_gsm_b2_ppl, _, _ = eval_masked_ppl_and_energy(model, gsm_eval_inp, gsm_eval_lbl, device, force_domain=2, think_steps=0, bs=16)

    # --- STEP 1: Zero-Boundary Autonomous Domain Discovery on Incoming Private 2027 Docs ---
    ctrl = OnlineDomainDiscoveryController(energy_z_thresh=1.5, mahal_thresh=1.20, patience_batches=2)
    known_cal = torch.cat([wt2_val[:64, :128], uc_val[:64, :128]], dim=0)
    cal_stats = ctrl.calibrate(model, known_cal, device, bs=32)

    # Build 50/50 Noisy Stream of Multi-View SEAL Self-Edit Study Notes
    # (2 study views/fact x 120 facts = 240 clean + 240 fluent hallucinated attribute-swapped notes!)
    # View 1: Structured Q&A study card; View 2: Natural declarative fact note (distinct from unseen para_q!).
    # Format for grounded filtering: "[Doc] \n [Study Prompt] [Answer]"
    # Format for closed-book training: "[Study Prompt] [Answer]" (ZERO doc context!)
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

    # Build unpadded 128-token continuous document stream for ZERO-SHORTCUT autonomous domain discovery!
    priv_stream_ids: List[int] = []
    for p in projects:
        priv_stream_ids.extend(tok.encode(p["doc"] + "\n\n", add_special_tokens=False))
    # Repeat slightly if needed to form >= 48 unpadded 128-token chunks (identical format to WT2/UC!)
    while len(priv_stream_ids) < 64 * 129:
        priv_stream_ids.extend(priv_stream_ids)
    priv_unpadded_chunks = torch.tensor(priv_stream_ids[: 64 * 129], dtype=torch.long).view(64, 129)

    # Test autonomous trigger: 3 ID batches (WT2 -> no trigger) then unpadded incoming private-doc stream!
    id_fp = False
    for bi in range(3):
        trig, _ = ctrl.observe_batch(model, wt2_val[bi * 16 : (bi + 1) * 16, :129], device)
        if trig:
            id_fp = True
    priv_triggered_at = -1
    last_mahal = 0.0
    for bi in range(4):
        trig, obs = ctrl.observe_batch(model, priv_unpadded_chunks[bi * 16 : (bi + 1) * 16], device)
        last_mahal = obs["mahal_ratio"]
        if trig:
            priv_triggered_at = bi + 1
            break
    print(f"  [Auto-Discovery Bank 3 (Unpadded Prose)] ID_FP={id_fp} | Private2027 triggered_at_batch={priv_triggered_at} (mahal_ratio={last_mahal})", flush=True)

    # --- STEP 2: Document-Grounded SEAL Noise Filtering (50% clean + 50% fluent hallucinated swaps) ---
    # Also evaluate exact clean purity of OnlineSEALKnowledgeEngine!
    filt_qa_inps, filt_qa_lbls, filter_stats = OnlineSEALKnowledgeEngine.filter_self_edits_with_context(
        model, doc_inps_t, doc_lbls_t, qa_inps_t, qa_lbls_t, device=device, eval_domain=1, keep_fraction=0.5, bs=24
    )
    # Exact purity check via matching against clean qa_inps_t rows
    clean_set = set(tuple(row.tolist()) for row in qa_inps_t[is_clean_t == 1])
    clean_hits = sum(1 for row in filt_qa_inps if tuple(row.tolist()) in clean_set)
    purity_pct = round(100.0 * clean_hits / len(filt_qa_inps), 2)
    filter_stats["clean_purity_pct"] = purity_pct
    print(f"  [Online SEAL Context-Grounded Filter] Clean Purity = {purity_pct}% (random = 50.0%) | {filter_stats}", flush=True)

    # --- STEP 3A (Control Ablation): Unfiltered 50/50 Noisy Live Learning into a temporary Bank 3 ---
    priv_id, _ = model.add_and_activate_domain(warm_start_from=1)
    assert priv_id == 3
    # Save clean warm-start Bank 3 weights so we can cleanly compare Unfiltered Noisy vs SEAL-Filtered!
    bank3_init_sd = [
        {k: v.detach().cpu().clone() for k, v in blk["schemas"].banks[3].state_dict().items()}
        for blk in model.blocks
    ]

    # Run Unfiltered Noisy Live Learning (100% of noisy pool)
    model.record_anchor_stats(qa_inps_t, domain_id=3, max_batches=16, bs=24, reset=True, pad_id=50256)
    noisy_stats = OnlineSEALKnowledgeEngine.consolidate_live_batch(
        model, qa_inps_t, qa_lbls_t, domain_id=3, device=device, epochs=10, bs=16, lr=5.0e-4, pad_id=50256, update_anchor=False
    )
    noisy_cb = eval_closed_book(force_dom=3, tag="Unfiltered Noisy Bank3")

    # Reset Bank 3 to warm-start & run TRUE 4-Chunk Streaming SEAL-Filtered Live Learning (10 -> 20 -> 30 -> 40 projects)!
    with torch.no_grad():
        for blk, sd_b in zip(model.blocks, bank3_init_sd):
            blk["schemas"].banks[3].load_state_dict({k: v.to(device) for k, v in sd_b.items()})
    model.domain_tok_count[3] = 0

    stream_progression = []
    cum_inps, cum_lbls = [], []
    # Partition projects into 4 sequential live chunks of 10 projects (120 noisy notes/chunk -> 60 SEAL-filtered/chunk!)
    for c_idx in range(4):
        s_i = c_idx * 120
        e_i = (c_idx + 1) * 120
        c_fi, c_fl, _ = OnlineSEALKnowledgeEngine.filter_self_edits_with_context(
            model,
            doc_inps_t[s_i:e_i], doc_lbls_t[s_i:e_i],
            qa_inps_t[s_i:e_i], qa_lbls_t[s_i:e_i],
            device=device, eval_domain=1, keep_fraction=0.5, bs=24,
        )
        # Online rolling anchor merge on the new chunk ONLY (zero stored raw text for anchor stats!)
        model.update_anchor_stats_online(c_fi, domain_id=3, max_batches=8, bs=16, pad_id=50256)
        cum_inps.append(c_fi)
        cum_lbls.append(c_fl)
        buf_i = torch.cat(cum_inps, dim=0)
        buf_l = torch.cat(cum_lbls, dim=0)

        # Online micro-consolidation on Bank 3
        st_c = OnlineSEALKnowledgeEngine.consolidate_live_batch(
            model, buf_i, buf_l, domain_id=3, device=device,
            epochs=(8 if c_idx < 3 else 14), bs=16, lr=5.0e-4, pad_id=50256, update_anchor=False,
        )
        # Measure closed-book recall on ALL 40 projects as chunks arrive (10 -> 20 -> 30 -> 40!)
        cb_chunk = eval_closed_book(force_dom=3, tag=f"SEAL Stream {(c_idx+1)*10}/40")
        stream_progression.append({
            "projects_seen": (c_idx + 1) * 10,
            "update_stats": st_c,
            **{k: v for k, v in cb_chunk.items() if k != "sample_paraphrased"},
        })

    seal_cb_bank3 = eval_closed_book(force_dom=3, tag="SEAL Final Bank3")
    seal_cb_auto4 = eval_closed_book(force_dom=None, tag="SEAL Final Auto-4Dom")

    # --- STEP 4: Full 4-Domain Zero-Forgetting & Pad-Masked Causal Routing Audit ---
    post_wt2_b0 = eval_fe_ppl(model, wt2_val, device, bs=16, force_domain=0)
    post_wt2_auto4 = eval_fe_ppl(model, wt2_val, device, bs=16, force_domain=None)
    post_uc_b1 = eval_fe_ppl(model, uc_val, device, bs=16, force_domain=1)
    post_uc_auto4 = eval_fe_ppl(model, uc_val, device, bs=16, force_domain=None)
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
                # Measure at last NON-PAD token position for variable-length QA!
                last_idx = vm.long().sum(dim=1).clamp(min=1) - 1
                last_gp = gp[torch.arange(inp_s.size(0), device=device), last_idx]
                seq_acc = float((last_gp.argmax(-1) == did).float().mean().item())
                m_probs = [round(float(v), 4) for v in last_gp.mean(dim=0).tolist()]
            else:
                tok_acc = float((gp.argmax(-1) == did).float().mean().item())
                seq_acc = float((gp[:, -1, :].argmax(-1) == did).float().mean().item())
                m_probs = [round(float(v), 4) for v in gp[:, -1, :].mean(dim=0).tolist()]
        route_4dom[dname] = {
            "tok_acc_pct": round(100.0 * tok_acc, 2),
            "seq_acc_pct": round(100.0 * seq_acc, 2),
            "mean_probs": m_probs,
        }
    print(
        f"  [4-Domain Zero-Forgetting] WT2(B0)={post_wt2_b0} (Auto4={post_wt2_auto4}) | "
        f"UC(B1)={post_uc_b1} (Auto4={post_uc_auto4}) | GSM8K(B2)={pre_gsm_b2_ppl}->{post_gsm_b2}",
        flush=True,
    )
    print(f"  [4-Domain Pad-Masked Routing] {route_4dom}", flush=True)

    return {
        "auto_discovery": {
            "calibration": cal_stats,
            "id_false_positive": id_fp,
            "private_domain_triggered_batch": priv_triggered_at,
            "last_mahal_ratio": last_mahal,
        },
        "seal_context_filter": filter_stats,
        "pre_learning_closed_book": pre_cb,
        "unfiltered_noisy_live": {"train_stats": noisy_stats, **noisy_cb},
        "seal_streaming_progression": stream_progression,
        "seal_final_bank3_closed_book": seal_cb_bank3,
        "seal_final_auto4_closed_book": seal_cb_auto4,
        "zero_forgetting_4domain": {
            "wt2_bank0_ppl": post_wt2_b0,
            "wt2_auto4_ppl": post_wt2_auto4,
            "uc_bank1_ppl": post_uc_b1,
            "uc_auto4_ppl": post_uc_auto4,
            "pre_gsm8k_bank2_ppl": pre_gsm_b2_ppl,
            "post_gsm8k_bank2_ppl": post_gsm_b2,
            "routing_4domain_padmasked": route_4dom,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=str, default="/workspace/snce_phase4_live_evolve")
    args = ap.parse_args()

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    for stale in ("exit_code.txt", "download_ack.flag"):
        sp = work_dir / stale
        if sp.exists():
            sp.unlink()

    prog_path = work_dir / "progress.json"
    res_path = work_dir / "snce_phase4_live_evolve_results.json"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    t_all = time.time()
    set_seed(42)

    results: Dict = {"gpu": gpu_name, "phase": "Phase 4: SNCE-LiveEvolve (Real 417M 10B Inference-While-Learning)"}

    # --- STEP 1: Load 10B Checkpoint + Data ---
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
    pre_wt2_b0 = eval_fe_ppl(model, wt2_val, device, bs=16, force_domain=0)
    pre_uc_b1 = eval_fe_ppl(model, uc_val, device, bs=16, force_domain=1)
    results["pre_evolve_baseline"] = {"wt2_bank0_ppl": pre_wt2_b0, "uc_bank1_ppl": pre_uc_b1}
    print(f"[Loaded 417M 10B] Pre-Evolve WT2(Bank0)={pre_wt2_b0} | UC(Bank1)={pre_uc_b1}", flush=True)

    # --- STEP 2: SCENARIO A (Live On-Policy RLVR on Unseen Official GSM8K Stream) ---
    write_json_atomic(prog_path, {"stage": "scenario_a_live_onpolicy_rlvr_gsm8k", "step": 2, "total_steps": 4, "elapsed_sec": round(time.time() - t_all, 1)})
    results["scenario_a_live_onpolicy_rlvr"] = run_scenario_a_live_rlvr(
        model, gsm_tr, gsm_te, wt2_val, uc_val, tok, device
    )
    write_json_atomic(res_path, results)

    # --- STEP 3: SCENARIO B (Live Private-Knowledge Acquisition While Chatting via Online SEAL) ---
    write_json_atomic(prog_path, {"stage": "scenario_b_live_seal_private_knowledge", "step": 3, "total_steps": 4, "elapsed_sec": round(time.time() - t_all, 1)})
    results["scenario_b_live_seal_knowledge"] = run_scenario_b_live_seal_knowledge(
        model, wt2_val, uc_val, eval_inp_200, eval_lbl_200, tok, device
    )

    with torch.no_grad():
        h0_final = model.extract_anchor_features(wt2_val[:8, :-1].to(device))
    results["anchor_bit_exact_after_both_live_loops"] = bool(torch.equal(h0_init, h0_final))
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
    print(
        f"\n[PHASE 4 LIVE-EVOLVE ALL DONE] AnchorBitExact={results['anchor_bit_exact_after_both_live_loops']} | "
        f"{results['total_elapsed_sec']}s | Peak VRAM {results['peak_vram_gb']} GB",
        flush=True,
    )


if __name__ == "__main__":
    main()

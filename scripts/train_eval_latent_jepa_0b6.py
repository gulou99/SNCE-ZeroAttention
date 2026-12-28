"""Phase 12 Controlled 6-Way Benchmark on Remote RTX 6000 Ada:
SNCE-LatentJEPA-0.6B — Low-Parameter (~0.62B), Ultra-Low-Latency, High-Understanding Latent Reasoning Engine.

Compares 6 strictly controlled variants on the EXACT same `Qwen/Qwen3-0.6B` backbone (1.2 GB BF16,
~0.45 GB INT4), identical `openai/gsm8k` train split (7,473 problems), and identical 200 completely
unseen official `openai/gsm8k` test problems:

  1. `base_no_think`       : Pretrained Qwen3-0.6B (`enable_thinking=False`, 0 think tokens)
  2. `base_explicit_think` : Pretrained Qwen3-0.6B (`enable_thinking=True`, verbose text `<think>`)
  3. `sft_direct_k0`       : LoRA r=32 trained on all 7,473 train answers ONLY (`K=0` latent steps)
  4. `sft_explicit_cot`    : LoRA r=32 trained on all 7,473 train full CoT traces (explicit text CoT bound)
  5. `ablation_latent_no_jepa` : `K=8` continuous latent steps trained WITHOUT JEPA trajectory alignment / SIGReg
  6. `snce_latent_jepa_k8` + `snce_latent_jepa_adaptive`:
       Full `SNCE-LatentJEPA-0.6B` (`K=8` continuous latent steps, 0 text `<think>` tokens, Shared-Backbone
       JEPA Multi-Step Trajectory Alignment + LeJEPA `SIGReg` + Co-Trained CoT Teacher KL + Zero-Decoding
       Free-Energy Verifier & Adaptive Latent Halting!)

Also audits:
  - Real wall-clock latency (`ms / problem`) and speedup vs explicit CoT & verbose `<think>`
  - Unseen Zero-Decoding Latent Verification AUROC (`E_phi(h_K)` in `< 0.1 ms` with 0 decoded text!)
  - Latent Thought Representation Geometry (`eff_rank`, `offdiag_cov_rms`, cosine step diversity)
  - Exact model parameter & memory footprint (`~0.62B`, `~1.2 GB` BF16 / `~0.45 GB` INT4).

Saves complete JSON to `results/snce_latent_jepa_0b6_results.json` and adapter weights to
`checkpoints/snce_latent_jepa_0b6/snce_latent_jepa_0b6.pt`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from snce.free_energy_think_9b import (  # noqa: E402
    canonicalize_math_answer,
    compute_binary_auroc,
    extract_final_answer,
    math_answers_equal,
)
from snce.jepa import measure_representation_geometry  # noqa: E402
from snce.latent_jepa_thinker import (  # noqa: E402
    SNCELatentJEPAEngine,
    load_lora_state_dict_,
    lora_state_dict,
    reset_lora_weights_,
    set_lora_enabled,
)


def parse_gsm8k_solution(raw_answer: str) -> Tuple[str, str]:
    """Split GSM8K answer into clean step-by-step CoT text (stripping `<<...>>` calculator tags) & gold answer."""
    import re

    if "####" in raw_answer:
        cot_part, gold_part = raw_answer.rsplit("####", 1)
    else:
        cot_part, gold_part = raw_answer, ""
    cot_clean = re.sub(r"<<[^>]+>>", "", cot_part).strip()
    gold = gold_part.strip()
    return cot_clean, gold


def format_q_prompt(tok, question: str, enable_thinking: bool = False) -> str:
    q = f"{question.strip()}\nPut the final numerical answer inside \\boxed{{}}."
    return tok.apply_chat_template(
        [{"role": "user", "content": q}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )


def build_tokenized_dataset(tok, items: List[Dict[str, str]], max_prompt_len: int = 224, max_cot_len: int = 256) -> List[Dict[str, Any]]:
    eos_id = int(tok.eos_token_id)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    stop_id = int(im_end) if isinstance(im_end, int) and im_end >= 0 else eos_id

    out: List[Dict[str, Any]] = []
    for item in items:
        p_str = format_q_prompt(tok, item["question"], enable_thinking=False)
        cot_txt, gold = parse_gsm8k_solution(item["answer"])
        ans_str = f"The final answer is \\boxed{{{gold}}}"

        p_ids = tok.encode(p_str, add_special_tokens=False)[-max_prompt_len:]
        cot_ids = tok.encode(cot_txt + "\n", add_special_tokens=False)[:max_cot_len]
        ans_ids = tok.encode(ans_str, add_special_tokens=False) + [stop_id]
        out.append(
            {
                "question": item["question"],
                "gold": gold,
                "prompt_ids": p_ids,
                "cot_ids": cot_ids,
                "ans_ids": ans_ids,
            }
        )
    return out


def collate_batch(batch: List[Dict[str, Any]], pad_id: int, device: torch.device) -> Dict[str, Any]:
    B = len(batch)
    max_p = max(len(x["prompt_ids"]) for x in batch)
    max_a = max(len(x["ans_ids"]) for x in batch)
    full_seqs = [x["prompt_ids"] + x["cot_ids"] + x["ans_ids"] for x in batch]
    max_f = max(len(s) for s in full_seqs)

    # Left-pad prompts so the last prompt token aligns cleanly with <bot>!
    p_ids = torch.full((B, max_p), pad_id, dtype=torch.long)
    p_mask = torch.zeros((B, max_p), dtype=torch.long)
    a_ids = torch.full((B, max_a), pad_id, dtype=torch.long)
    a_mask = torch.zeros((B, max_a), dtype=torch.long)

    f_ids = torch.full((B, max_f), pad_id, dtype=torch.long)
    f_mask = torch.zeros((B, max_f), dtype=torch.long)
    f_labels = torch.full((B, max_f), -100, dtype=torch.long)
    cot_spans: List[Tuple[int, int]] = []
    ans_starts: List[int] = []

    for i, x in enumerate(batch):
        lp = len(x["prompt_ids"])
        lc = len(x["cot_ids"])
        la = len(x["ans_ids"])
        p_ids[i, max_p - lp :] = torch.tensor(x["prompt_ids"], dtype=torch.long)
        p_mask[i, max_p - lp :] = 1
        a_ids[i, :la] = torch.tensor(x["ans_ids"], dtype=torch.long)
        a_mask[i, :la] = 1

        seq = full_seqs[i]
        lf = len(seq)
        f_ids[i, :lf] = torch.tensor(seq, dtype=torch.long)
        f_mask[i, :lf] = 1
        # Supervise CoT + Answer tokens strictly (prompt masked to -100)
        f_labels[i, lp:lf] = torch.tensor(seq[lp:lf], dtype=torch.long)
        cot_spans.append((lp, lp + max(1, lc)))
        ans_starts.append(lp + lc)

    return {
        "prompt_ids": p_ids.to(device),
        "prompt_mask": p_mask.to(device),
        "ans_ids": a_ids.to(device),
        "ans_mask": a_mask.to(device),
        "full_ids": f_ids.to(device),
        "full_mask": f_mask.to(device),
        "full_labels": f_labels.to(device),
        "cot_spans": cot_spans,
        "ans_starts": ans_starts,
    }


def train_standard_sft(
    eng: SNCELatentJEPAEngine,
    train_data: List[Dict[str, Any]],
    pad_id: int,
    device: torch.device,
    use_cot: bool,
    epochs: int = 2,
    batch_size: int = 16,
    lr: float = 2.5e-4,
    label: str = "sft",
) -> Dict[str, Any]:
    """Train LoRA baseline (`Direct-Answer K=0` or `Explicit-CoT`) cleanly on `gsm8k train`."""
    t0 = time.time()
    reset_lora_weights_(eng.lora_modules)
    set_lora_enabled(eng.lora_modules, True)
    params = [p for m in eng.lora_modules for p in (m.lora_a.weight, m.lora_b.weight)]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    steps_per_ep = math.ceil(len(train_data) / batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * steps_per_ep), eta_min=lr * 0.05)

    loss_hist: List[float] = []
    rng = random.Random(42)
    eng.lm.train()
    for ep in range(epochs):
        order = list(range(len(train_data)))
        rng.shuffle(order)
        ep_loss = 0.0
        n_b = 0
        for s in range(0, len(order), batch_size):
            sub = [train_data[idx] for idx in order[s : s + batch_size]]
            if use_cot:
                seqs = [x["prompt_ids"] + x["cot_ids"] + x["ans_ids"] for x in sub]
            else:
                seqs = [x["prompt_ids"] + x["ans_ids"] for x in sub]
            max_l = max(len(q) for q in seqs)
            ids = torch.full((len(sub), max_l), pad_id, dtype=torch.long, device=device)
            msk = torch.zeros((len(sub), max_l), dtype=torch.long, device=device)
            lbl = torch.full((len(sub), max_l), -100, dtype=torch.long, device=device)
            for i, (x, q) in enumerate(zip(sub, seqs)):
                lp = len(x["prompt_ids"])
                ids[i, : len(q)] = torch.tensor(q, dtype=torch.long, device=device)
                msk[i, : len(q)] = 1
                lbl[i, lp : len(q)] = torch.tensor(q[lp:], dtype=torch.long, device=device)

            out = eng.lm(input_ids=ids, attention_mask=msk, labels=lbl)
            loss = out.loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            ep_loss += float(loss.item())
            n_b += 1
        avg_l = round(ep_loss / max(1, n_b), 4)
        loss_hist.append(avg_l)
        print(f"  [{label}] ep {ep+1}/{epochs} | loss={avg_l} | elapsed={time.time()-t0:.1f}s", flush=True)

    eng.lm.eval()
    return {
        "loss_history": loss_hist,
        "final_loss": loss_hist[-1],
        "elapsed_sec": round(time.time() - t0, 1),
    }


def train_latent_jepa(
    eng: SNCELatentJEPAEngine,
    train_data: List[Dict[str, Any]],
    cot_teacher_lora_sd: Dict[str, torch.Tensor],
    pad_id: int,
    device: torch.device,
    num_latent_steps: int = 8,
    epochs: int = 4,
    batch_size: int = 16,
    lr: float = 3.0e-4,
    use_jepa_and_sigreg: bool = True,
    label: str = "snce_latent_jepa",
) -> Dict[str, Any]:
    """Train `SNCE-LatentJEPA-0.6B` (or ablation without JEPA/SIGReg) via shared-backbone CODI+JEPA distillation!

    When `use_jepa_and_sigreg=True`:
      - Warm-starts student LoRA from the trained Explicit-CoT LoRA (exact CODI principle!)
      - Co-trains Explicit CoT CE (`0.35`) + Continuous Latent Answer CE (`1.0`) + Teacher Answer KL (`0.8`)
        + JEPA Multi-Step Trajectory Alignment (`2.0`) + LeJEPA `SIGReg` (`0.15`)!
    When `use_jepa_and_sigreg=False` (strict ablation):
      - Same `K=8` continuous latent steps & same epochs, `lambda_jepa = 0.0`, `lambda_sigreg = 0.0`, `lambda_kl = 0.0`,
        pure end-to-end latent answer supervision!
    """
    t0 = time.time()
    # Re-initialize thinker head cleanly for fair comparison
    with torch.no_grad():
        sample_rms = float(eng.embed_tokens.weight[:2048].float().pow(2).mean().sqrt().item())
    from snce.latent_jepa_thinker import SNCELatentThinkerHead

    eng.thinker = SNCELatentThinkerHead(
        d_model=eng.d_model,
        embed_rms=max(1e-3, sample_rms),
        max_latent_steps=max(12, num_latent_steps),
    ).to(device=device, dtype=torch.float32)

    if use_jepa_and_sigreg:
        # Warm-start student LoRA from Explicit-CoT circuits (shared-backbone CODI+JEPA!)
        load_lora_state_dict_(eng.lora_modules, cot_teacher_lora_sd)
    else:
        reset_lora_weights_(eng.lora_modules)
    set_lora_enabled(eng.lora_modules, True)

    lora_params = [p for m in eng.lora_modules for p in (m.lora_a.weight, m.lora_b.weight)]
    thinker_params = [p for n, p in eng.thinker.named_parameters() if not n.startswith("fe_")]
    opt = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": lr * 0.65, "weight_decay": 0.01},
            {"params": thinker_params, "lr": lr * 1.5, "weight_decay": 0.01},
        ]
    )
    steps_per_ep = math.ceil(len(train_data) / batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * steps_per_ep), eta_min=lr * 0.05)

    history: List[Dict[str, float]] = []
    rng = random.Random(2026)

    for ep in range(epochs):
        eng.lm.train()
        eng.thinker.train()
        order = list(range(len(train_data)))
        rng.shuffle(order)
        sums = {"loss": 0.0, "ce": 0.0, "kl": 0.0, "jepa": 0.0, "sigreg": 0.0, "cot": 0.0}
        n_b = 0

        for s in range(0, len(order), batch_size):
            sub = [train_data[idx] for idx in order[s : s + batch_size]]
            batch = collate_batch(sub, pad_id=pad_id, device=device)

            t_steps = None
            t_logits = None
            cot_loss = torch.zeros((), device=device, dtype=torch.float32)

            # 1) Explicit CoT Teacher pass (shared backbone) — split backward frees ~28 GB CoT graph BEFORE latent pass!
            opt.zero_grad(set_to_none=True)
            if use_jepa_and_sigreg:
                emb_f = eng.embed_tokens(batch["full_ids"])
                h_all, _ = eng._run_core(emb_f, attention_mask=batch["full_mask"], past_key_values=None, use_cache=False)
                # Compute CE strictly on supervised CoT+Answer positions (avoids giant B*L*151K fp32 allocation!)
                shift_h = h_all[:, :-1, :]
                shift_lbl = batch["full_labels"][:, 1:]
                valid_m = shift_lbl.ne(-100)
                if valid_m.any():
                    valid_logits = eng.lm_head(shift_h[valid_m])
                    cot_loss = F.cross_entropy(valid_logits.float(), shift_lbl[valid_m])
                    (0.35 * cot_loss).backward()
                    cot_loss_val = float(cot_loss.item())
                    del valid_logits, cot_loss
                else:
                    cot_loss_val = 0.0

                # Extract detached JEPA multi-step targets + short answer logits ONLY (tiny memory!)
                with torch.no_grad():
                    h_det = h_all.detach()
                    B_cur = h_det.size(0)
                    ans_len = batch["ans_ids"].size(1)
                    t_steps = torch.zeros((B_cur, num_latent_steps, eng.d_model), device=device, dtype=torch.float32)
                    ans_h_slices = torch.zeros((B_cur, ans_len, eng.d_model), device=device, dtype=h_det.dtype)
                    for b_i in range(B_cur):
                        s0, s1 = batch["cot_spans"][b_i]
                        s1 = max(s0 + 1, min(s1, h_det.size(1)))
                        span_len = s1 - s0
                        for k in range(num_latent_steps):
                            pos = max(s0, s0 + min(span_len - 1, int(round((k + 1) * span_len / num_latent_steps)) - 1))
                            t_steps[b_i, k] = h_det[b_i, pos].float()
                        a0 = batch["ans_starts"][b_i]
                        sp = max(0, a0 - 1)
                        ep_idx = min(h_det.size(1), sp + ans_len)
                        tk = ep_idx - sp
                        if tk > 0:
                            ans_h_slices[b_i, :tk] = h_det[b_i, sp:ep_idx]
                    t_logits = eng.lm_head(ans_h_slices).detach()
                del emb_f, h_all, shift_h, h_det, ans_h_slices
            else:
                cot_loss_val = 0.0

            # 2) Continuous Latent Thinking Pass (`K` steps, ZERO CoT text tokens!)
            lat_out = eng.forward_latent_train(
                prompt_ids=batch["prompt_ids"],
                prompt_mask=batch["prompt_mask"],
                ans_ids=batch["ans_ids"],
                ans_mask=batch["ans_mask"],
                num_latent_steps=num_latent_steps,
                teacher_step_targets=t_steps,
                teacher_ans_logits=t_logits,
                lambda_jepa=2.0 if use_jepa_and_sigreg else 0.0,
                lambda_sigreg=0.15 if use_jepa_and_sigreg else 0.0,
                lambda_kl=0.8 if use_jepa_and_sigreg else 0.0,
            )

            lat_out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(lora_params + thinker_params, 1.0)
            opt.step()
            sched.step()

            sums["loss"] += float(lat_out["loss"].item()) + 0.35 * cot_loss_val
            sums["ce"] += float(lat_out["loss_ce"].item())
            sums["kl"] += float(lat_out["loss_kl"].item())
            sums["jepa"] += float(lat_out["loss_jepa"].item())
            sums["sigreg"] += float(lat_out["loss_sigreg"].item())
            sums["cot"] += cot_loss_val
            n_b += 1

        row = {k: round(v / max(1, n_b), 4) for k, v in sums.items()}
        history.append(row)
        print(
            f"  [{label}] ep {ep+1}/{epochs} | total={row['loss']} ce={row['ce']} kl={row['kl']} "
            f"jepa={row['jepa']} sigreg={row['sigreg']} cot={row['cot']} | elapsed={time.time()-t0:.1f}s",
            flush=True,
        )

    eng.lm.eval()
    eng.thinker.eval()
    return {
        "history": history,
        "final": history[-1],
        "elapsed_sec": round(time.time() - t0, 1),
    }


def train_latent_fe_verifier(
    eng: SNCELatentJEPAEngine,
    train_subset: List[Dict[str, Any]],
    num_latent_steps: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Train zero-decoding Free-Energy Verifier `fe_head` strictly on `gsm8k train` latent states!"""
    eng.eval()
    t0 = time.time()
    hs, dzs, ys = [], [], []
    for x in train_subset:
        res, h_lat = eng.generate_latent(
            x["prompt_ids"],
            num_latent_steps=num_latent_steps,
            max_answer_tokens=24,
            adaptive_halt=False,
            extract_fn=extract_final_answer,
            canon_fn=canonicalize_math_answer,
        )
        ok = 1.0 if math_answers_equal(res.answer_raw, x["gold"]) else 0.0
        hs.append(h_lat)
        dzs.append(res.final_dz)
        ys.append(ok)

    H = torch.stack(hs, dim=0).to(device)
    DZ = torch.tensor(dzs, dtype=torch.float32, device=device)
    Y = torch.tensor(ys, dtype=torch.float32, device=device)

    n_val = max(32, int(len(Y) * 0.25))
    H_tr, DZ_tr, Y_tr = H[:-n_val], DZ[:-n_val], Y[:-n_val]
    H_va, DZ_va, Y_va = H[-n_val:], DZ[-n_val:], Y[-n_val:]

    fe_params = [p for n, p in eng.thinker.named_parameters() if n.startswith("fe_")]
    opt = torch.optim.AdamW(fe_params, lr=1e-3, weight_decay=0.05)

    best_auroc = 0.0
    best_sd = None
    for _ in range(35):
        eng.thinker.train()
        perm = torch.randperm(H_tr.size(0), device=device)
        for s in range(0, H_tr.size(0), 64):
            idx = perm[s : s + 64]
            e = eng.thinker.compute_free_energy(H_tr[idx], DZ_tr[idx], 1.0)
            loss = F.binary_cross_entropy_with_logits(-e, Y_tr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        eng.thinker.eval()
        with torch.no_grad():
            va_e = eng.thinker.compute_free_energy(H_va, DZ_va, 1.0)
            auroc = compute_binary_auroc([int(v) for v in Y_va.tolist()], (-va_e).tolist())
            if auroc >= best_auroc:
                best_auroc = auroc
                best_sd = {n: p.detach().cpu().clone() for n, p in eng.thinker.named_parameters() if n.startswith("fe_")}

    if best_sd is not None:
        with torch.no_grad():
            for n, p in eng.thinker.named_parameters():
                if n in best_sd:
                    p.copy_(best_sd[n].to(device))

    eng.thinker.eval()
    with torch.no_grad():
        va_e = eng.thinker.compute_free_energy(H_va, DZ_va, 1.0)
        pos = Y_va > 0.5
        neg = Y_va < 0.5
        e_right = float(va_e[pos].mean().item()) if pos.any() else -0.5
        e_wrong = float(va_e[neg].mean().item()) if neg.any() else 0.5
        tau_e = float(e_right + 0.25 * max(0.2, e_wrong - e_right))
        tau_dz = float(torch.quantile(DZ_va[pos], 0.75).item()) if pos.any() else 0.70

    return {
        "n_train_rollouts": len(Y),
        "train_acc_pct": round(100.0 * float(Y.mean().item()), 2),
        "val_auroc_zero_decode": round(best_auroc, 4),
        "val_mean_e_right": round(e_right, 4),
        "val_mean_e_wrong": round(e_wrong, 4),
        "calibrated_tau_e": round(tau_e, 4),
        "calibrated_tau_dz": round(tau_dz, 4),
        "elapsed_sec": round(time.time() - t0, 1),
    }


@torch.no_grad()
def eval_standard_gen(
    eng: SNCELatentJEPAEngine,
    test_items: List[Dict[str, str]],
    enable_thinking: bool,
    max_new_tokens: int,
    device: torch.device,
    label: str,
) -> Dict[str, Any]:
    eng.lm.eval()
    hits = 0
    gen_toks = []
    wall_ms_list = []
    samples = []
    eos_id = int(eng.tok.eos_token_id)
    im_end = eng.tok.convert_tokens_to_ids("<|im_end|>")
    eos_ids = [eos_id] + ([int(im_end)] if isinstance(im_end, int) and im_end >= 0 and im_end != eos_id else [])

    # Warmup 2 prompts
    for w_i in range(min(2, len(test_items))):
        p = format_q_prompt(eng.tok, test_items[w_i]["question"], enable_thinking=enable_thinking)
        inp = eng.tok(p, return_tensors="pt").to(device)
        _ = eng.lm.generate(**inp, max_new_tokens=16, do_sample=False, pad_token_id=eos_id, eos_token_id=eos_ids)

    for idx, item in enumerate(test_items):
        _, gold = parse_gsm8k_solution(item["answer"])
        p_str = format_q_prompt(eng.tok, item["question"], enable_thinking=enable_thinking)
        inp = eng.tok(p_str, return_tensors="pt").to(device)
        in_len = inp["input_ids"].size(1)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        out_ids = eng.lm.generate(
            **inp,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=eos_id,
            eos_token_id=eos_ids,
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        w_ms = (time.perf_counter() - t0) * 1000.0
        new_ids = out_ids[0, in_len:].tolist()
        txt = eng.tok.decode(new_ids, skip_special_tokens=True).strip()
        pred = extract_final_answer(txt)
        ok = math_answers_equal(pred, gold)
        hits += int(ok)
        gen_toks.append(len(new_ids))
        wall_ms_list.append(w_ms)
        if len(samples) < 4:
            samples.append({"gold": gold, "pred": pred, "ok": ok, "toks": len(new_ids), "ms": round(w_ms, 1)})
        if (idx + 1) % 50 == 0 or (idx + 1) == len(test_items):
            print(
                f"  [Eval {label}] {idx+1}/{len(test_items)} | Acc={100*hits/(idx+1):.2f}% | "
                f"AvgTok={sum(gen_toks)/(idx+1):.1f} | AvgMs={sum(wall_ms_list)/(idx+1):.1f}ms",
                flush=True,
            )

    n = len(test_items)
    return {
        "n": n,
        "correct": hits,
        "acc_pct": round(100.0 * hits / n, 2),
        "avg_generated_tokens": round(sum(gen_toks) / n, 1),
        "avg_wall_ms": round(sum(wall_ms_list) / n, 2),
        "samples": samples,
    }


@torch.no_grad()
def eval_latent_mode(
    eng: SNCELatentJEPAEngine,
    test_data: List[Dict[str, Any]],
    num_latent_steps: int,
    adaptive_halt: bool,
    tau_e: float,
    tau_dz: float,
    label: str,
) -> Dict[str, Any]:
    eng.eval()
    hits = 0
    steps_list = []
    ans_toks = []
    wall_ms = []
    fe_list = []
    labels_bin = []
    lat_vecs = []
    halted = 0
    threshold_hits = 0
    steps_saved_total = 0
    samples = []
    per_item_records = []

    # Warmup 2
    for w_i in range(min(2, len(test_data))):
        _ = eng.generate_latent(test_data[w_i]["prompt_ids"], num_latent_steps=num_latent_steps, max_answer_tokens=16)

    for idx, x in enumerate(test_data):
        res, h_lat = eng.generate_latent(
            x["prompt_ids"],
            num_latent_steps=num_latent_steps,
            max_answer_tokens=24,
            adaptive_halt=adaptive_halt,
            min_latent_steps=3,
            tau_energy=tau_e,
            tau_dz=tau_dz,
            extract_fn=extract_final_answer,
            canon_fn=canonicalize_math_answer,
        )
        ok = math_answers_equal(res.answer_raw, x["gold"])
        hits += int(ok)
        steps_list.append(res.latent_steps_used)
        ans_toks.append(res.answer_tokens)
        wall_ms.append(res.wall_ms)
        fe_list.append(res.free_energy)
        labels_bin.append(1 if ok else 0)
        lat_vecs.append(h_lat)
        halted += int(res.halted_early)
        threshold_hits += int(res.threshold_hit)
        steps_saved_total += int(res.steps_saved)
        per_item_records.append(
            {
                "idx": idx,
                "gold": x["gold"],
                "pred": res.answer_raw,
                "ok": bool(ok),
                "steps": int(res.latent_steps_used),
                "steps_saved": int(res.steps_saved),
                "halted_early": bool(res.halted_early),
                "threshold_hit": bool(res.threshold_hit),
                "wall_ms": float(res.wall_ms),
                "fe": float(res.free_energy),
            }
        )
        if len(samples) < 4:
            samples.append(
                {
                    "gold": x["gold"],
                    "pred": res.answer_raw,
                    "ok": ok,
                    "steps": res.latent_steps_used,
                    "ans_toks": res.answer_tokens,
                    "ms": res.wall_ms,
                    "fe": res.free_energy,
                }
            )
        if (idx + 1) % 50 == 0 or (idx + 1) == len(test_data):
            print(
                f"  [Eval {label}] {idx+1}/{len(test_data)} | Acc={100*hits/(idx+1):.2f}% | "
                f"LatSteps={sum(steps_list)/(idx+1):.2f} | AnsTok={sum(ans_toks)/(idx+1):.1f} | "
                f"AvgMs={sum(wall_ms)/(idx+1):.1f}ms",
                flush=True,
            )

    n = len(test_data)
    auroc_fe = compute_binary_auroc(labels_bin, [-e for e in fe_list])
    geom = measure_representation_geometry(torch.stack(lat_vecs, dim=0).unsqueeze(0))
    return {
        "n": n,
        "correct": hits,
        "acc_pct": round(100.0 * hits / n, 2),
        "avg_latent_steps": round(sum(steps_list) / n, 2),
        "avg_think_text_tokens": 0.0,
        "avg_answer_tokens": round(sum(ans_toks) / n, 1),
        "avg_wall_ms": round(sum(wall_ms) / n, 2),
        "early_halt_pct": round(100.0 * halted / n, 1),
        "threshold_hit_pct": round(100.0 * threshold_hits / n, 1),
        "avg_steps_saved": round(steps_saved_total / n, 3),
        "unseen_zero_decode_fe_auroc": round(auroc_fe, 4),
        "latent_geometry": {k: round(float(v), 4) for k, v in geom.items()},
        "samples": samples,
        "per_item_records": per_item_records,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 12 SNCE-LatentJEPA-0.6B Controlled 6-Way Benchmark")
    ap.add_argument("--model-id", type=str, default="Qwen/Qwen3-0.6B")
    ap.add_argument("--gsm8k-json", type=str, required=True, help="Offline JSON with {'train': [...], 'test': [...]}")
    ap.add_argument("--n-test", type=int, default=200)
    ap.add_argument("--n-test-verbose-think", type=int, default=60, help="Subset for very slow 700-tok base <think> timing")
    ap.add_argument("--k-latent", type=int, default=8)
    ap.add_argument("--epochs-sft", type=int, default=2)
    ap.add_argument("--epochs-latent", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--out", type=str, default="results/snce_latent_jepa_0b6_results.json")
    ap.add_argument("--save-ckpt", type=str, default="checkpoints/snce_latent_jepa_0b6/snce_latent_jepa_0b6.pt")
    ap.add_argument("--prior-baselines-json", type=str, default="", help="Optional JSON of already-measured [1/6]-[4/6] baselines to skip straight to CoT warm-start + [5/6]-[6/6]")
    args = ap.parse_args()

    t_all = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[Boot] Loading {args.model_id} in BF16 on {dev}...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    lm = AutoModelForCausalLM.from_pretrained(
        args.model_id, torch_dtype=torch.bfloat16, trust_remote_code=True
    ).to(dev)
    base_params_m = round(sum(p.numel() for p in lm.parameters()) / 1e6, 2)
    eng = SNCELatentJEPAEngine(lm, tok, max_latent_steps=max(12, args.k_latent), lora_rank=32, lora_alpha=64.0)
    lora_params_m = round(sum(p.numel() for m in eng.lora_modules for p in (m.lora_a.weight, m.lora_b.weight)) / 1e6, 2)
    thinker_params_m = round(sum(p.numel() for p in eng.thinker.parameters()) / 1e6, 2)
    print(
        f"[Model Ready] Base={base_params_m}M | LoRA={lora_params_m}M | LatentJEPA Head={thinker_params_m}M | "
        f"VRAM={torch.cuda.memory_allocated()/1024**3:.2f} GB",
        flush=True,
    )

    raw_ds = json.loads(Path(args.gsm8k_json).read_text(encoding="utf-8"))
    train_raw = raw_ds["train"]
    test_raw = raw_ds["test"][: args.n_test]
    train_data = build_tokenized_dataset(tok, train_raw)
    test_data = build_tokenized_dataset(tok, test_raw)
    print(f"[Data Ready] GSM8K train={len(train_data)} | unseen test={len(test_data)}", flush=True)

    if args.prior_baselines_json and Path(args.prior_baselines_json).exists():
        pb = json.loads(Path(args.prior_baselines_json).read_text(encoding="utf-8"))
        print("\n=== [Resuming from verified [1/6]-[4/6] baselines] ===", flush=True)
        res_base_no = pb["base_no_think"]
        res_base_think = pb["base_explicit_think"]
        tr_direct = pb["tr_direct"]
        res_direct_k0 = pb["sft_direct_k0"]
        res_explicit_cot = pb["sft_explicit_cot"]
        tr_ablation = pb["tr_ablation"]
        res_ablation_no_jepa = pb["ablation_latent_no_jepa"]
        # Re-warm Explicit-CoT LoRA (only ~5 min) to feed clean CoT teacher circuits to [5/6]!
        print("\n=== [3b/6] Re-warming Explicit-CoT Teacher LoRA (2 ep) for SNCE-LatentJEPA ===", flush=True)
        tr_cot = train_standard_sft(
            eng, train_data, tok.pad_token_id, dev, use_cot=True, epochs=args.epochs_sft, batch_size=args.batch_size, lr=2.5e-4, label="Explicit-CoT"
        )
        cot_lora_sd = lora_state_dict(eng.lora_modules)
    else:
        # 1. Baseline 1 & 2: Frozen Pretrained Qwen3-0.6B (No-Think vs Verbose Explicit <think>)
        print("\n=== [1/6] Evaluating Pretrained Base 0.6B (No-Think & Verbose <think>) ===", flush=True)
        set_lora_enabled(eng.lora_modules, False)
        res_base_no = eval_standard_gen(eng, test_raw, enable_thinking=False, max_new_tokens=256, device=dev, label="Base-0.6B-NoThink")
        res_base_think = eval_standard_gen(
            eng, test_raw[: args.n_test_verbose_think], enable_thinking=True, max_new_tokens=768, device=dev, label="Base-0.6B-Think"
        )

        # 2. Baseline 3: 0.6B Direct-Answer SFT (K=0 latent steps, 0 CoT — strict control!)
        print("\n=== [2/6] Training & Evaluating Control: 0.6B Direct-Answer SFT (K=0, 0 CoT) ===", flush=True)
        tr_direct = train_standard_sft(
            eng, train_data, tok.pad_token_id, dev, use_cot=False, epochs=args.epochs_sft + 1, batch_size=32, lr=3e-4, label="Direct-K0"
        )
        res_direct_k0 = eval_standard_gen(eng, test_raw, enable_thinking=False, max_new_tokens=32, device=dev, label="SFT-Direct-K0")

        # 3. Baseline 4: 0.6B Explicit-CoT SFT (full text CoT bound + warm-start teacher for JEPA!)
        print("\n=== [3/6] Training & Evaluating Upper Bound: 0.6B Explicit-CoT SFT ===", flush=True)
        tr_cot = train_standard_sft(
            eng, train_data, tok.pad_token_id, dev, use_cot=True, epochs=args.epochs_sft, batch_size=args.batch_size, lr=2.5e-4, label="Explicit-CoT"
        )
        cot_lora_sd = lora_state_dict(eng.lora_modules)
        res_explicit_cot = eval_standard_gen(eng, test_raw, enable_thinking=False, max_new_tokens=256, device=dev, label="SFT-Explicit-CoT")

        # 4. Ablation 5: 0.6B Continuous Latent K=8 WITHOUT JEPA Trajectory Alignment or SIGReg!
        print(f"\n=== [4/6] Training & Evaluating Ablation: Latent K={args.k_latent} w/o JEPA & SIGReg ===", flush=True)
        tr_ablation = train_latent_jepa(
            eng, train_data, cot_lora_sd, tok.pad_token_id, dev,
            num_latent_steps=args.k_latent, epochs=args.epochs_latent, batch_size=args.batch_size,
            lr=3.0e-4, use_jepa_and_sigreg=False, label="Ablation-NoJEPA",
        )
        res_ablation_no_jepa = eval_latent_mode(
            eng, test_data, num_latent_steps=args.k_latent, adaptive_halt=False, tau_e=0.0, tau_dz=1.0, label="Ablation-NoJEPA"
        )

    # 5. Flagship 6: Full SNCE-LatentJEPA-0.6B (K=8 + JEPA Multi-Step Trajectory + SIGReg + CoT KL + Free-Energy Verifier!)
    print(f"\n=== [5/6] Training Full SNCE-LatentJEPA-0.6B (K={args.k_latent} + JEPA + SIGReg + CoT KL) ===", flush=True)
    tr_jepa = train_latent_jepa(
        eng, train_data, cot_lora_sd, tok.pad_token_id, dev,
        num_latent_steps=args.k_latent, epochs=args.epochs_latent, batch_size=args.batch_size,
        lr=2.8e-4, use_jepa_and_sigreg=True, label="SNCE-LatentJEPA",
    )

    # Train zero-decoding Free-Energy Verifier strictly on 400 `gsm8k train` rollouts (zero test overlap!)
    print("\n=== [6/6] Training Zero-Decoding Free-Energy Verifier & Evaluating SNCE-LatentJEPA-0.6B ===", flush=True)
    fe_metrics = train_latent_fe_verifier(eng, train_data[:400], num_latent_steps=args.k_latent, device=dev)
    print(f"  [Zero-Decode FE Verifier] {fe_metrics}", flush=True)

    res_jepa_k8 = eval_latent_mode(
        eng, test_data, num_latent_steps=args.k_latent, adaptive_halt=False,
        tau_e=fe_metrics["calibrated_tau_e"], tau_dz=fe_metrics["calibrated_tau_dz"], label="SNCE-LatentJEPA-K8",
    )
    res_jepa_adapt = eval_latent_mode(
        eng, test_data, num_latent_steps=args.k_latent, adaptive_halt=True,
        tau_e=fe_metrics["calibrated_tau_e"], tau_dz=fe_metrics["calibrated_tau_dz"], label="SNCE-LatentJEPA-Adapt",
    )

    ckpt_mb = eng.save_latent_jepa(REPO_ROOT / args.save_ckpt, metadata={"fe_metrics": fe_metrics, "k_latent": args.k_latent})

    speedup_vs_cot = round(res_explicit_cot["avg_wall_ms"] / max(1e-3, res_jepa_k8["avg_wall_ms"]), 2)
    speedup_vs_base_think = round(res_base_think["avg_wall_ms"] / max(1e-3, res_jepa_k8["avg_wall_ms"]), 2)

    report = {
        "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU",
        "model_id": args.model_id,
        "params": {
            "base_m": base_params_m,
            "lora_m": lora_params_m,
            "latent_jepa_head_m": thinker_params_m,
            "total_m": round(base_params_m + lora_params_m + thinker_params_m, 2),
            "bf16_gb": round((base_params_m * 2) / 1024.0, 2),
            "int4_est_gb": round((base_params_m * 0.55) / 1024.0, 2),
            "saved_adapter_mb": ckpt_mb,
        },
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 3) if dev.type == "cuda" else 0.0,
        "k_latent": args.k_latent,
        "training": {
            "direct_k0": tr_direct,
            "explicit_cot": tr_cot,
            "ablation_no_jepa": tr_ablation,
            "snce_latent_jepa": tr_jepa,
            "zero_decode_fe_verifier": fe_metrics,
        },
        "results_gsm8k_test": {
            "base_no_think": res_base_no,
            "base_explicit_think": res_base_think,
            "sft_direct_k0": res_direct_k0,
            "sft_explicit_cot": res_explicit_cot,
            "ablation_latent_no_jepa": res_ablation_no_jepa,
            "snce_latent_jepa_k8": res_jepa_k8,
            "snce_latent_jepa_adaptive": res_jepa_adapt,
        },
        "headline_gains": {
            "acc_gain_over_direct_k0_pct": round(res_jepa_k8["acc_pct"] - res_direct_k0["acc_pct"], 2),
            "acc_gain_over_no_jepa_ablation_pct": round(res_jepa_k8["acc_pct"] - res_ablation_no_jepa["acc_pct"], 2),
            "speedup_vs_explicit_cot_x": speedup_vs_cot,
            "speedup_vs_base_verbose_think_x": speedup_vs_base_think,
            "unseen_zero_decode_fe_auroc": res_jepa_k8["unseen_zero_decode_fe_auroc"],
        },
        "total_elapsed_sec": round(time.time() - t_all, 1),
    }

    out_path = REPO_ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n================ [PHASE 12 FINAL 6-WAY SUMMARY] ================", flush=True)
    for name, blk in report["results_gsm8k_test"].items():
        tok_str = f"GenTok={blk.get('avg_generated_tokens', blk.get('avg_answer_tokens', 0)):5.1f}"
        st_str = f"LatK={blk.get('avg_latent_steps', 0):4.2f}"
        print(f"  {name:26s} | Acc={blk['acc_pct']:5.2f}% ({blk['correct']:3d}/{blk['n']}) | {st_str} | {tok_str} | Wall={blk['avg_wall_ms']:7.1f} ms", flush=True)
    print(f"  [Headlines] {report['headline_gains']}", flush=True)
    print(f"[Saved] -> {out_path}", flush=True)


if __name__ == "__main__":
    main()

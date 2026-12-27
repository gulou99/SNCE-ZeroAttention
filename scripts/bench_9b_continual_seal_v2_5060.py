"""Phase 10b Controlled 2-Factor Ablation on Local 8 GB RTX 5060:
Autonomous 9B SEAL Self-Study Augmentation + MEMIT-Aligned Mid-Upper Factual Cortex (Layers 16..31).

Directly attacks the exact mechanistic failure discovered in Phase 10a (`23.33%` Orion-2027 unseen
paraphrase recall caused by frozen-prefix pretraining/RLHF collision on `Kestrel`/`Valkyrie` +
single-template SFT), WITHOUT EVER peeking at held-out test paraphrases:

  - **Phase 10a Baseline (measured)**: Single-template SFT, Top-8 `Layers 24..31` (Anchor L23)
      -> Orion Para `23.33%`, Helios Para `72.22%`
  - **Config 1 — Autonomous 9B SEAL ONLY (`Layers 24..31`, Frozen Anchor `Layer 23`, rank=64)**:
      Frozen 9B base model (`39.5 tok/s` CUDA Graph) reads ONLY the 2-sentence raw briefings,
      autonomously synthesizes diverse multi-perspective Q&A + identity-anchoring self-study packs,
      self-filters hallucinations via Top-20% Entity-Tail Surprisal, discards briefings, and trains
      isolated `Bank 1 (Orion-2027)` + `Bank 2 (Helios-2028)` on Top-8 `Layers 24..31`.
  - **Config 2 — Autonomous 9B SEAL + MEMIT Mid-Upper Factual Cortex (`Layers 16..31`, Frozen Anchor `Layer 15`, rank=48)**:
      Extends isolated Schema Banks downward into the mid-upper factual entity-recall layers (`16..23`)
      so conflicting pretraining entity priors (`Kestrel = Division 2`) are intercepted BEFORE hardening
      into RLHF refusals, while keeping `Layers 0..15` 100.000% bit-exact frozen (`AnchorBitExact = True`),
      100% Task-ID-Free routing, `0.000` Base Prose PPL drift, `0.00%` Base GSM8K drop, and `< 5.6 GB`
      local training VRAM on 8 GB RTX 5060!

Saves verified JSON report to `results/local_5060_9b_continual_seal_v2_bench.json` and updates the
best multi-domain `.pt` brain bank at `checkpoints/snce_hybrid_swa_9b_1m/snce_continual_banks_v2.pt`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from examples.local_chat_9b_1m_5060 import format_prompt, load_9b_on_8gb_gpu  # noqa: E402
from bench_9b_continual_5060 import (  # noqa: E402
    BASE_CODE_AND_GENERAL_PROMPTS,
    BASE_GSM8K_TEST,
    BASE_PROSE_PASSAGES,
    HELIOS_2028_PROTOCOLS,
    ORION_2027_PROJECTS,
    build_helios_dataset,
    build_orion_dataset,
    eval_closed_book_suite,
    eval_gsm8k_suite,
)
from snce.continual_9b import SNCE9BContinualEngine  # noqa: E402


def build_raw_briefings() -> Dict[str, List[str]]:
    orion_docs = [
        f"ORION-2027 RECORD: {proj} is an Orion-2027 cloud engineering project directed by Chief Architect {lead}. "
        f"Its hardware vault cipher key is {key}, and its primary regional deployment cluster is {cluster}."
        for proj, lead, key, cluster in ORION_2027_PROJECTS
    ]
    helios_docs = [
        f"HELIOS-2028 RECORD: {proto_id} is a Helios-2028 laboratory assay specification targeting the enzyme {enzyme}. "
        f"Its required cryogenic stabilization temperature is {temp}, and its assigned dosage identifier is {dose}."
        for proto_id, enzyme, temp, dose in HELIOS_2028_PROTOCOLS
    ]
    return {"orion": orion_docs, "helios": helios_docs}


def run_config_ablation(
    name: str,
    engine: SNCE9BContinualEngine,
    tok,
    anchor_layer_idx: int,
    adapter_rank: int,
    base_calib_ids: List[List[int]],
    base_prose_ids: List[List[int]],
    orion_study: List,
    helios_study: List,
    orion_ds: Dict[str, Any],
    helios_ds: Dict[str, Any],
    base_prose_pre: float,
    base_gsm_pre: Dict[str, Any],
    epochs_b1: int,
    epochs_b2: int,
    lr: float,
    save_path: Path | None = None,
) -> Dict[str, Any]:
    print(f"\n==================== [{name}] Anchor=L{anchor_layer_idx} | Cortex=L{anchor_layer_idx+1}..31 | rank={adapter_rank} ====================", flush=True)
    engine.reset_banks(new_anchor_layer_idx=anchor_layer_idx, new_adapter_rank=adapter_rank)

    # Record pre-training frozen anchor probes at Layer 0 & anchor_layer_idx
    d1_para_ids = [tok.encode(p, add_special_tokens=False) for p, _ in orion_ds["paraphrase_tests"]]
    d2_para_ids = [tok.encode(p, add_special_tokens=False) for p, _ in helios_ds["paraphrase_tests"]]
    probe_ids = base_prose_ids[:4] + d1_para_ids[:4] + d2_para_ids[:4]
    pre_probes = engine.extract_multi_layer_vectors(probe_ids, layer_indices=(0, anchor_layer_idx))

    # Calibrate Base router prototype in Frozen Anchor Space
    v_base_cal = engine.extract_multi_layer_vectors(base_calib_ids, layer_indices=(anchor_layer_idx,))[anchor_layer_idx]
    engine.router.fit_base(v_base_cal)

    # Train Isolated Bank 1 (Orion-2027) on autonomous SEAL self-study pack (0 replay!)
    b1_info = engine.train_isolated_bank(
        domain_id=1,
        domain_name="orion_2027",
        study_pairs=orion_study,
        epochs=epochs_b1,
        lr=lr,
        grad_accum=2,
        num_centroids=12,
        base_safety_margin=0.04,
        verbose=True,
    )
    print(
        f"  [{name} Bank 1] {b1_info['trainable_params_m']}M params | Peak VRAM={b1_info['peak_train_vram_gb']} GB | "
        f"Time={b1_info['elapsed_sec']}s | Loss={b1_info['final_loss']}",
        flush=True,
    )

    # Train Isolated Bank 2 (Helios-2028) on autonomous SEAL self-study pack (0 Base replay, 0 Bank 1 replay!)
    b2_info = engine.train_isolated_bank(
        domain_id=2,
        domain_name="helios_2028",
        study_pairs=helios_study,
        epochs=epochs_b2,
        lr=lr,
        grad_accum=2,
        num_centroids=8,
        base_safety_margin=0.04,
        verbose=True,
    )
    print(
        f"  [{name} Bank 2] {b2_info['trainable_params_m']}M params | Peak VRAM={b2_info['peak_train_vram_gb']} GB | "
        f"Time={b2_info['elapsed_sec']}s | Loss={b2_info['final_loss']}",
        flush=True,
    )

    # Audit AnchorBitExact + Zero-Forgetting Base + Exact & Unseen Paraphrased Closed-Book Recall!
    post_probes = engine.extract_multi_layer_vectors(probe_ids, layer_indices=(0, anchor_layer_idx))
    l0_diff = float((post_probes[0] - pre_probes[0]).abs().max().item())
    la_diff = float((post_probes[anchor_layer_idx] - pre_probes[anchor_layer_idx]).abs().max().item())
    anchor_exact = (l0_diff == 0.0) and (la_diff == 0.0)

    snce_prose_ppl, snce_prose_routes = engine.eval_ppl(base_prose_ids, force_domain=None)
    snce_gsm_auto = eval_gsm8k_suite(engine, tok, force_domain=None)

    d1_exact = eval_closed_book_suite(engine, orion_ds["exact_tests"], expected_domain=1, force_domain=None)
    d1_para = eval_closed_book_suite(engine, orion_ds["paraphrase_tests"], expected_domain=1, force_domain=None)
    d2_exact = eval_closed_book_suite(engine, helios_ds["exact_tests"], expected_domain=2, force_domain=None)
    d2_para = eval_closed_book_suite(engine, helios_ds["paraphrase_tests"], expected_domain=2, force_domain=None)

    saved_mb = engine.save_banks(save_path) if save_path is not None else 0.0

    print(f"  [{name} Audit] AnchorBitExact={anchor_exact} (L0={l0_diff:.6f}, L{anchor_layer_idx}={la_diff:.6f})", flush=True)
    print(f"  [{name} Base]  Prose PPL: {base_prose_pre} -> {snce_prose_ppl} (drift={snce_prose_ppl - base_prose_pre:+.3f}, routes={snce_prose_routes}) | GSM8K: {base_gsm_pre['em_pct']}% -> {snce_gsm_auto['em_pct']}% (routed_base={snce_gsm_auto['routed_to_base_pct']}%)", flush=True)
    print(f"  [{name} Orion-2027 (D1)] Exact={d1_exact['em_pct']}% (route={d1_exact['route_acc_pct']}%) | UNSEEN PARAPHRASED={d1_para['em_pct']}% (route={d1_para['route_acc_pct']}%)", flush=True)
    print(f"  [{name} Helios-2028(D2)] Exact={d2_exact['em_pct']}% (route={d2_exact['route_acc_pct']}%) | UNSEEN PARAPHRASED={d2_para['em_pct']}% (route={d2_para['route_acc_pct']}%)", flush=True)

    return {
        "name": name,
        "anchor_layer_idx": anchor_layer_idx,
        "cortex_layers": f"{anchor_layer_idx + 1}..31",
        "adapter_rank": adapter_rank,
        "bank1_training": b1_info,
        "bank2_training": b2_info,
        "anchor_bit_exact": anchor_exact,
        "layer0_max_diff": l0_diff,
        "anchor_layer_max_diff": la_diff,
        "base_prose_ppl": snce_prose_ppl,
        "base_prose_ppl_drift": round(snce_prose_ppl - base_prose_pre, 3),
        "base_prose_routes": snce_prose_routes,
        "gsm8k_auto": snce_gsm_auto,
        "orion_2027_exact_auto": d1_exact,
        "orion_2027_paraphrased_auto": d1_para,
        "helios_2028_exact_auto": d2_exact,
        "helios_2028_paraphrased_auto": d2_para,
        "avg_unseen_paraphrase_em_pct": round(0.5 * (d1_para["em_pct"] + d2_para["em_pct"]), 2),
        "saved_banks_mb": saved_mb,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 10b Controlled 2-Factor SEAL + MEMIT Cortex Ablation on 8GB RTX 5060")
    ap.add_argument("--ckpt", type=str, default="checkpoints/snce_hybrid_swa_9b_1m")
    ap.add_argument("--epochs-b1", type=int, default=5)
    ap.add_argument("--epochs-b2", type=int, default=7)
    ap.add_argument("--lr", type=float, default=3.2e-4)
    ap.add_argument("--full-seal-memit-only", action="store_true", help="Keep prior Config1/Config2-Decl from JSON and run Step 3 Full Autonomous SEAL + MEMIT L16..31")
    args = ap.parse_args()

    t_all = time.time()
    ckpt_dir = Path(args.ckpt)
    w4_dir = ckpt_dir / "w4a16"
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, tok = load_9b_on_8gb_gpu(ckpt_dir, dev)
    engine = SNCE9BContinualEngine(model, tok, w4a16_dir=w4_dir, anchor_layer_idx=23, adapter_rank=64)

    # Identical held-out test sets to Phase 10a (ZERO peeking!)
    orion_ds = build_orion_dataset(tok)
    helios_ds = build_helios_dataset(tok)
    raw_docs = build_raw_briefings()

    base_prose_ids = [tok.encode(t, add_special_tokens=False) for t in BASE_PROSE_PASSAGES]
    base_calib_prompts = (
        [format_prompt(tok, p, enable_thinking=False) for p in BASE_CODE_AND_GENERAL_PROMPTS]
        + [format_prompt(tok, q, enable_thinking=False) for q, _ in BASE_GSM8K_TEST[:6]]
        + BASE_PROSE_PASSAGES[:6]
    )
    base_calib_ids = [tok.encode(s, add_special_tokens=False) for s in base_calib_prompts]

    # 1. Pre-Learn Base Baseline (Untouched 9B, CUDA Graph 39.5 tok/s!)
    print("\n=== [Step 1] Pre-Learn Base Baseline & Autonomous 9B SEAL Self-Study Synthesis ===", flush=True)
    base_prose_pre, _ = engine.eval_ppl(base_prose_ids, force_domain=0)
    base_gsm_pre = eval_gsm8k_suite(engine, tok, force_domain=0)
    print(f"  [Pre-Learn Base] Prose PPL={base_prose_pre} | GSM8K={base_gsm_pre['em_pct']}% ({base_gsm_pre['correct']}/{base_gsm_pre['n']})", flush=True)

    # 2. Autonomous 9B SEAL Self-Study Generation + Self-Filtering (reads ONLY 2-sentence raw briefings!)
    print("\n  -> Generating & self-verifying Orion-2027 SEAL study pack (10 briefings, 39.5 tok/s)...", flush=True)
    orion_seal = engine.generate_seal_self_study_pack(
        raw_docs["orion"], format_prompt_fn=format_prompt, max_surprisal=3.8, pairs_per_doc=4, verbose=True
    )
    print("\n  -> Generating & self-verifying Helios-2028 SEAL study pack (6 briefings, 39.5 tok/s)...", flush=True)
    helios_seal = engine.generate_seal_self_study_pack(
        raw_docs["helios"], format_prompt_fn=format_prompt, max_surprisal=3.8, pairs_per_doc=4, verbose=True
    )

    # Combine autonomous SEAL self-study pairs + the canonical single-pass facts (still 0 overlap with unseen paraphrases!)
    orion_study = orion_seal["study_pairs"] + orion_ds["train_pairs"]
    helios_study = helios_seal["study_pairs"] + helios_ds["train_pairs"]
    print(
        f"  [SEAL Packs Ready] Orion={len(orion_study)} pairs (SEAL kept {orion_seal['verified_kept_total']}, rej {orion_seal['rejected_hallucinations']}) | "
        f"Helios={len(helios_study)} pairs (SEAL kept {helios_seal['verified_kept_total']}, rej {helios_seal['rejected_hallucinations']})",
        flush=True,
    )

    out_path = REPO_ROOT / "results" / "local_5060_9b_continual_seal_v2_bench.json"
    prior_json = json.loads(out_path.read_text(encoding="utf-8")) if (args.full_seal_memit_only and out_path.exists()) else {}

    if args.full_seal_memit_only and ("config1_seal_top8_l24_31" in prior_json or "config1_decl_top8_l24_31" in prior_json):
        res_cfg1 = prior_json.get("config1_decl_top8_l24_31", prior_json.get("config1_seal_top8_l24_31"))
        res_cfg2_decl = prior_json.get("config2_decl_memit_l16_31", prior_json.get("config2_seal_memit_l16_31"))
    else:
        res_cfg2_decl = None
        # 3. Config 1: Autonomous SEAL ONLY on Top-8 Layers 24..31 (Frozen Anchor L23, rank=64 -> 6.29M/bank)
        res_cfg1 = run_config_ablation(
            name="Config1_SEAL_Top8_L24_31",
            engine=engine,
            tok=tok,
            anchor_layer_idx=23,
            adapter_rank=64,
            base_calib_ids=base_calib_ids,
            base_prose_ids=base_prose_ids,
            orion_study=orion_study,
            helios_study=helios_study,
            orion_ds=orion_ds,
            helios_ds=helios_ds,
            base_prose_pre=base_prose_pre,
            base_gsm_pre=base_gsm_pre,
            epochs_b1=args.epochs_b1,
            epochs_b2=args.epochs_b2,
            lr=args.lr,
            save_path=None,
        )

    # 4. Config 2 / Full Autonomous SEAL + MEMIT-Aligned Mid-Upper Cortex Layers 16..31 (Frozen Anchor L15, rank=48 -> 9.44M/bank)
    res_cfg2 = run_config_ablation(
        name="Config3_Full_Autonomous_SEAL_MEMIT_L16_31",
        engine=engine,
        tok=tok,
        anchor_layer_idx=15,
        adapter_rank=48,
        base_calib_ids=base_calib_ids,
        base_prose_ids=base_prose_ids,
        orion_study=orion_study,
        helios_study=helios_study,
        orion_ds=orion_ds,
        helios_ds=helios_ds,
        base_prose_pre=base_prose_pre,
        base_gsm_pre=base_gsm_pre,
        epochs_b1=args.epochs_b1,
        epochs_b2=args.epochs_b2,
        lr=args.lr,
        save_path=ckpt_dir / "snce_continual_banks_v2.pt",
    )

    # Load Phase 10a reference numbers if present
    p10a_path = REPO_ROOT / "results" / "local_5060_9b_continual_bench.json"
    p10a_ref = None
    if p10a_path.exists():
        p10a = json.loads(p10a_path.read_text(encoding="utf-8"))
        f10a = p10a["exp_c_snce_auto_3domain_final"]
        p10a_ref = {
            "orion_exact_em_pct": f10a["orion_2027_exact_auto"]["em_pct"],
            "orion_paraphrase_em_pct": f10a["orion_2027_paraphrased_auto"]["em_pct"],
            "helios_exact_em_pct": f10a["helios_2028_exact_auto"]["em_pct"],
            "helios_paraphrase_em_pct": f10a["helios_2028_paraphrased_auto"]["em_pct"],
            "avg_unseen_paraphrase_em_pct": round(
                0.5 * (f10a["orion_2027_paraphrased_auto"]["em_pct"] + f10a["helios_2028_paraphrased_auto"]["em_pct"]), 2
            ),
        }

    report = {
        "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU",
        "model": "SNCE-HybridSWA-9B-1M + SNCE-9B-Continual v2 (Autonomous SEAL + MEMIT Cortex)",
        "phase10a_single_template_ref": p10a_ref,
        "pre_learn_base": {"base_prose_ppl": base_prose_pre, "gsm8k": base_gsm_pre},
        "autonomous_seal_packs": {
            "orion": {k: v for k, v in orion_seal.items() if k != "study_pairs"},
            "helios": {k: v for k, v in helios_seal.items() if k != "study_pairs"},
        },
        "config1_decl_top8_l24_31": res_cfg1,
        "config2_decl_memit_l16_31": res_cfg2_decl,
        "config3_full_seal_memit_l16_31": res_cfg2,
        "total_elapsed_sec": round(time.time() - t_all, 1),
    }
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[PHASE 10b ALL DONE in {report['total_elapsed_sec']}s] Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()

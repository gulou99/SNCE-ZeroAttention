"""Phase 5 Part 2 Remote Runner (RTX 6000 Ada): Completes P5-2 (Fixed Calib), P5-3 (417M PRM-EMA), P5-4 (Entity-Tail).

Runs ONLY the 3 remaining benchmarks (~25 min total) since P6-1 (Triton 32.62x), P6-2 (Ultra-Hard MQAR),
and P5-1 (KL-Guarded Sleep +0.64% WT2 drift) are already verified and saved in
`results/snce_phase5_fast_wins_remote.json`.
"""

from __future__ import annotations

import os

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict

import torch
from safetensors.torch import load_file as safetensors_load_file

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from snce import SNCEFreeEnergyModel  # noqa: E402
from run_jepa_continual_ablation import (  # noqa: E402
    load_gpt2_tokenizer,
    prepare_four_format_free_domains,
    write_json_atomic,
)
from run_free_energy_bench import set_seed  # noqa: E402
from run_phase3_real_reasoning import download_file_resumable, load_gsm8k_splits  # noqa: E402
from run_phase5_p02_local import run_exp_p5_2_decoupled_halting  # noqa: E402
from run_phase5_fast_wins_remote import (  # noqa: E402
    run_exp_p5_3_prm_ema_rlvr,
    run_exp_p5_4_entity_tail_discovery,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=str, default="/workspace/snce_phase5_part2")
    args = ap.parse_args()

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    for stale in ("exit_code.txt", "download_ack.flag"):
        (work_dir / stale).unlink(missing_ok=True)

    prog_path = work_dir / "progress.json"
    res_path = work_dir / "snce_phase5_part2_remote.json"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    t_all = time.time()
    set_seed(42)

    results: Dict = {"gpu": gpu_name, "phase": "Phase 5 Part 2: Decoupled Pareto Halting + 417M PRM-EMA RLVR + Entity-Tail Discovery"}

    # STEP 1: Exp P5-2 (Stop-Gradient Decoupled System-2 Halting + 100% OOD 5-6 Hop!)
    write_json_atomic(prog_path, {"stage": "exp_p5_2_decoupled_halting", "step": 1, "total_steps": 4, "elapsed_sec": 0.0})
    results["exp_p5_2_decoupled_halting"] = run_exp_p5_2_decoupled_halting(device)
    write_json_atomic(res_path, results)

    # STEP 2: Load Data + 417M 10B Checkpoint (now safe with DV*DK<=4096 SMEM guard!)
    write_json_atomic(prog_path, {"stage": "loading_10b_model_and_data", "step": 2, "total_steps": 4, "elapsed_sec": round(time.time() - t_all, 1)})
    tok = load_gpt2_tokenizer(work_dir)
    domains, _ = prepare_four_format_free_domains(tok, work_dir / "data", seq_len=256, max_train_chunks=400, max_val_chunks=400)
    wt2_val = domains["wikitext2"]["val"]
    uc_val = domains["ultrachat_plain"]["val"]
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

    # STEP 3: Exp P5-3 (P0-3: Process-Peak Energy PRM + Decayed Replay + Polyak EMA Live RLVR)
    write_json_atomic(prog_path, {"stage": "exp_p5_3_prm_ema_rlvr", "step": 3, "total_steps": 4, "elapsed_sec": round(time.time() - t_all, 1)})
    results["exp_p5_3_prm_ema_rlvr"] = run_exp_p5_3_prm_ema_rlvr(model, gsm_tr, gsm_te, wt2_val, uc_val, tok, device)
    write_json_atomic(res_path, results)

    # STEP 4: Exp P5-4 (P0-1: Entity-Tail Surprisal Zero-Boundary Auto-Discovery on Unpadded 2027 Prose)
    write_json_atomic(prog_path, {"stage": "exp_p5_4_entity_tail_discovery", "step": 4, "total_steps": 4, "elapsed_sec": round(time.time() - t_all, 1)})
    results["exp_p5_4_entity_tail_discovery"] = run_exp_p5_4_entity_tail_discovery(model, wt2_val, uc_val, tok, device)

    with torch.no_grad():
        h0_final = model.extract_anchor_features(wt2_val[:8, :-1].to(device))
    results["anchor_bit_exact_10b"] = bool(torch.equal(h0_init, h0_final))
    results["total_elapsed_sec"] = round(time.time() - t_all, 1)
    results["peak_vram_gb"] = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2) if device.type == "cuda" else 0.0
    write_json_atomic(res_path, results)
    write_json_atomic(prog_path, {
        "stage": "completed", "step": 4, "total_steps": 4,
        "elapsed_sec": results["total_elapsed_sec"], "results_file": str(res_path),
    })
    print(
        f"\n[PHASE 5 PART 2 DONE] AnchorExact={results['anchor_bit_exact_10b']} | "
        f"{results['total_elapsed_sec']}s | Peak VRAM {results['peak_vram_gb']} GB",
        flush=True,
    )


if __name__ == "__main__":
    main()

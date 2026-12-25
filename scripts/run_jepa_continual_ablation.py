"""SNCE-JEPA Rigorous Ablation Suite on Single RTX 6000 Ada (48GB).

Executes 4 controlled experiments addressing all major reviewer concerns:
  - Exp A (K=4 Format-Free Multi-Domain Continual Learning, Zero-Replay, Task-ID-Free):
      WikiText-2 -> TinyStories -> FineWeb-Edu -> UltraChat-Plain (all special ChatML
      control tokens stripped!). Compares:
        1. baseline_schema_iso_v3   (L0, no SIGReg, no Chunk-JEPA)
        2. plus_sigreg              (L0 + SIGReg isotropic Gaussian reg)
        3. plus_sigreg_chunk_L0     (L0 + SIGReg + Chunk-JEPA future-latent pred)
        4. plus_sigreg_chunk_L0L1   (Deep frozen anchor L0..L1 + SIGReg + Chunk-JEPA)
      Reports per-domain pre/post PPL, forgetting ratio, 4x4 routing confusion matrix,
      anchor geometry (off-diag cov RMS, effective rank), and true sparse speedup.
  - Exp B (Mid-Stream Domain Switching on 512-Token Spliced Sequences):
      Compares Global Prefix Mean vs. Adaptive Causal EMA (alpha = 0.03, 0.05, 0.08)
      on half-WT2 + half-TinyStories and half-TS + half-FineWeb spliced streams.
  - Exp C (Chat SFT Dual-View LLM-JEPA + Full Attribution Matrix):
      Compares Pure NTP Bank-1 vs. NTP + DualView LLM-JEPA on swift/ultrachat_200k
      (split="train_sft"), evaluating force_domain=0, force_domain=1, fixed static
      interpolations (g1 = 0.05, 0.10, 0.20, 0.50), and automatic Fisher routing
      with exact logged gate probabilities.
  - Exp D (JEPA Latent Surprise Unsupervised OOD / Domain-Shift Detection):
      Computes ROC-AUC of ChunkJEPAPredictor.compute_surprise() on ID vs. unseen domains.
"""

from __future__ import annotations

import os

# Must be set BEFORE importing transformers / huggingface_hub
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F

# Ensure local repo package is importable when run from anywhere
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from snce import SNCEJEPAModel, measure_representation_geometry  # noqa: E402


def write_json_atomic(path: Path, data: Dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_gpt2_tokenizer(cache_dir: Path):
    """Load GPT-2 tokenizer with China-friendly mirror fallback (ModelScope / hf-mirror)."""
    from transformers import AutoTokenizer

    tok_dir = cache_dir / "tokenizer_gpt2"
    if tok_dir.exists():
        return AutoTokenizer.from_pretrained(str(tok_dir))

    # Try local/existing workspace tokenizer first
    for cand in [
        Path("/workspace/snce_10b_chat/tokenizer"),
        Path("/workspace/snce_1b_chat/tokenizer"),
    ]:
        if cand.exists():
            tok = AutoTokenizer.from_pretrained(str(cand))
            tok.save_pretrained(str(tok_dir))
            return tok

    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    try:
        tok = AutoTokenizer.from_pretrained("gpt2")
    except Exception:
        from modelscope import snapshot_download

        ms_dir = snapshot_download("openai-community/gpt2", cache_dir=str(cache_dir / "ms_cache"))
        tok = AutoTokenizer.from_pretrained(ms_dir)

    tok.add_special_tokens({"additional_special_tokens": ["<|im_start|>", "<|im_end|>"]})
    tok.pad_token = tok.eos_token
    tok.save_pretrained(str(tok_dir))
    return tok


def make_chunks(ids: List[int], seq_len: int) -> torch.Tensor:
    n = (len(ids) - 1) // seq_len
    if n <= 0:
        raise ValueError(f"Not enough tokens ({len(ids)}) for seq_len={seq_len}")
    arr = torch.tensor(ids[: n * seq_len + 1], dtype=torch.long)
    return arr.unfold(0, seq_len + 1, seq_len).contiguous()


def download_file(url: str, dst: Path, min_bytes: int = 10_000) -> bool:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size >= min_bytes:
        return True
    for attempt in range(4):
        rc = subprocess.run(
            ["curl", "-fSL", "--retry", "3", "--connect-timeout", "20", "-o", str(dst), url],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ).returncode
        if rc == 0 and dst.exists() and dst.stat().st_size >= min_bytes:
            return True
        time.sleep(3 * (attempt + 1))
    return False


def prepare_four_format_free_domains(
    tok, data_dir: Path, seq_len: int = 256, max_train_chunks: int = 4500, max_val_chunks: int = 450
) -> Tuple[Dict[str, Dict[str, torch.Tensor]], List[Tuple[List[int], List[int], int]]]:
    """Prepare 4 format-free English domains + ChatML SFT pairs using China-friendly mirrors.

    Domains (NO special ChatML tokens in any of the 4 continual domains!):
      0: wikitext2        (encyclopedic prose)
      1: tinystories      (children's narratives)
      2: fineweb_edu      (educational/scientific web prose - close to WT2!)
      3: ultrachat_plain  (conversational text with ALL <|im_start|>/<|im_end|> stripped)
    """
    data_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    pack_dir = Path("/workspace/eval_ablation_pack")

    print("[Data] Preparing 4 format-free domains + UltraChat SFT dataset...", flush=True)

    # --- Domain 0: WikiText-2 ---
    wt_tr_path = pack_dir / "wikitext2_train.parquet"
    wt_te_path = pack_dir / "wikitext2_test.parquet"
    if not (wt_tr_path.exists() and wt_te_path.exists()):
        wt_tr_path = data_dir / "wikitext2_train.parquet"
        wt_te_path = data_dir / "wikitext2_test.parquet"
        ok1 = download_file(
            "https://hf-mirror.com/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/train-00000-of-00001.parquet",
            wt_tr_path,
        )
        ok2 = download_file(
            "https://hf-mirror.com/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/test-00000-of-00001.parquet",
            wt_te_path,
        )
        if not (ok1 and ok2):
            from modelscope.msdatasets import MsDataset

            ds_tr = MsDataset.load("Salesforce/wikitext", subset_name="wikitext-2-raw-v1", split="train")
            ds_te = MsDataset.load("Salesforce/wikitext", subset_name="wikitext-2-raw-v1", split="test")
            wt_tr_txt = "\n\n".join([r["text"] for r in ds_tr if r.get("text") and r["text"].strip()])
            wt_te_txt = "\n\n".join([r["text"] for r in ds_te if r.get("text") and r["text"].strip()])
        else:
            wt_tr_txt = "\n\n".join([x for x in pq.read_table(wt_tr_path)["text"].to_pylist() if x and x.strip()])
            wt_te_txt = "\n\n".join([x for x in pq.read_table(wt_te_path)["text"].to_pylist() if x and x.strip()])
    else:
        wt_tr_txt = "\n\n".join([x for x in pq.read_table(wt_tr_path)["text"].to_pylist() if x and x.strip()])
        wt_te_txt = "\n\n".join([x for x in pq.read_table(wt_te_path)["text"].to_pylist() if x and x.strip()])

    wt_train = make_chunks(tok.encode(wt_tr_txt, add_special_tokens=False), seq_len)[:max_train_chunks]
    wt_val = make_chunks(tok.encode(wt_te_txt, add_special_tokens=False), seq_len)[:max_val_chunks]
    print(f"  [Domain 0: wikitext2] train={len(wt_train)} chunks, val={len(wt_val)} chunks", flush=True)

    # --- Domain 1: TinyStories ---
    ts_path = pack_dir / "tinystories_slice.txt"
    if not ts_path.exists():
        ts_path = data_dir / "tinystories_valid.txt"
        ok = download_file(
            "https://hf-mirror.com/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt",
            ts_path,
            min_bytes=500_000,
        )
        if not ok:
            # Fallback to parquet via hf-mirror
            ts_pq = data_dir / "tinystories_val.parquet"
            download_file(
                "https://hf-mirror.com/datasets/roneneldan/TinyStories/resolve/main/data/validation-00000-of-00001-869c898b519ad725.parquet",
                ts_pq,
                min_bytes=500_000,
            )
            ts_txt = "\n\n".join(pq.read_table(ts_pq)["text"].to_pylist()[:8000])
        else:
            ts_txt = ts_path.read_text(encoding="utf-8", errors="ignore")[:8_000_000]
    else:
        ts_txt = ts_path.read_text(encoding="utf-8", errors="ignore")

    ts_ids = tok.encode(ts_txt, add_special_tokens=False)
    ts_split = int(len(ts_ids) * 0.88)
    ts_train = make_chunks(ts_ids[:ts_split], seq_len)[:max_train_chunks]
    ts_val = make_chunks(ts_ids[ts_split:], seq_len)[:max_val_chunks]
    print(f"  [Domain 1: tinystories] train={len(ts_train)} chunks, val={len(ts_val)} chunks", flush=True)

    # --- Domain 2: FineWeb-Edu (ModelScope CDN shard 000, formal educational prose - close to WT2!) ---
    fw_path = data_dir / "fineweb_edu_000.parquet"
    for cand in [
        Path("/workspace/snce_10b_chat/current_shard.parquet"),
        Path("/workspace/snce_1b_chat/current_shard.parquet"),
    ]:
        if cand.exists() and cand.stat().st_size > 100_000_000:
            fw_path = cand
            break
    if not fw_path.exists():
        fw_url = "https://modelscope.cn/datasets/HuggingFaceFW/fineweb-edu/resolve/master/sample/10BT/000_00000.parquet"
        print("  [Data] Downloading FineWeb-Edu shard 000 from ModelScope CDN...", flush=True)
        ok = download_file(fw_url, fw_path, min_bytes=50_000_000)
        if not ok:
            raise RuntimeError("Failed to download FineWeb-Edu shard 000 from ModelScope CDN.")

    pf = pq.ParquetFile(fw_path)
    fw_ids: List[int] = []
    need_fw = (max_train_chunks + max_val_chunks + 50) * seq_len
    for rg in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg, columns=["text"])
        for txt in tbl["text"].to_pylist():
            if not txt or len(txt) < 120:
                continue
            fw_ids.extend(tok.encode(txt, add_special_tokens=False))
            fw_ids.append(tok.eos_token_id)
            if len(fw_ids) >= need_fw:
                break
        if len(fw_ids) >= need_fw:
            break
    fw_all = make_chunks(fw_ids, seq_len)
    fw_train = fw_all[:max_train_chunks]
    fw_val = fw_all[max_train_chunks : max_train_chunks + max_val_chunks]
    print(f"  [Domain 2: fineweb_edu] train={len(fw_train)} chunks, val={len(fw_val)} chunks", flush=True)

    # --- Domain 3: UltraChat-Plain (format-free!) + ChatML SFT dataset (train_sft split!) ---
    uc_pq = data_dir / "ultrachat_train_sft_000.parquet"
    uc_rows_iter = None
    for uc_url in [
        "https://modelscope.cn/datasets/swift/ultrachat_200k/resolve/master/data/train_sft-00000-of-00003-a3ecf92756993583.parquet",
        "https://hf-mirror.com/datasets/HuggingFaceH4/ultrachat_200k/resolve/main/data/train_sft-00000-of-00003-a3ecf92756993583.parquet",
    ]:
        if download_file(uc_url, uc_pq, min_bytes=20_000_000):
            print(f"  [Data] Loaded UltraChat single parquet shard ({uc_pq.stat().st_size/1e6:.1f} MB)", flush=True)
            uc_tbl = pq.read_table(uc_pq, columns=["messages"])
            uc_rows_iter = ({"messages": m} for m in uc_tbl["messages"].to_pylist())
            break

    if uc_rows_iter is None:
        from modelscope.msdatasets import MsDataset

        print("  [Data] Loading swift/ultrachat_200k (split='train_sft') from ModelScope...", flush=True)
        uc_rows_iter = MsDataset.load("swift/ultrachat_200k", split="train_sft")

    im_start = tok.convert_tokens_to_ids("<|im_start|>")
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    nl_ids = tok.encode("\n", add_special_tokens=False)

    uc_plain_ids: List[int] = []
    need_uc = (max_train_chunks + max_val_chunks + 50) * seq_len
    sft_samples: List[Tuple[List[int], List[int], int]] = []
    max_sft = 10_000
    sft_seq_len = 512

    for row in uc_rows_iter:
        msgs = row.get("messages") or []
        if not msgs:
            continue

        # 1) Plain natural-language concatenation (ZERO <|im_start|>, <|im_end|>, or role tags!)
        if len(uc_plain_ids) < need_uc:
            plain_parts = [(m.get("content") or "").strip() for m in msgs if (m.get("content") or "").strip()]
            if plain_parts:
                plain_txt = "\n\n".join(plain_parts)
                uc_plain_ids.extend(tok.encode(plain_txt, add_special_tokens=False))
                uc_plain_ids.append(tok.eos_token_id)

        # 2) ChatML SFT samples (also recording user_end_pos for Dual-View LLM-JEPA!)
        if len(sft_samples) < max_sft:
            inp_ids: List[int] = []
            lbl_ids: List[int] = []
            first_user_end = -1
            for m in msgs:
                role = m.get("role", "user")
                content = (m.get("content") or "").strip()
                if not content:
                    continue
                hdr = [im_start] + tok.encode(f"{role}\n", add_special_tokens=False)
                body = tok.encode(content, add_special_tokens=False) + [im_end] + nl_ids
                inp_ids.extend(hdr + body)
                if role == "assistant":
                    lbl_ids.extend([-100] * len(hdr) + body)
                else:
                    lbl_ids.extend([-100] * (len(hdr) + len(body)))
                    if first_user_end < 0:
                        first_user_end = len(inp_ids) - 1
                if len(inp_ids) >= sft_seq_len + 1:
                    break
            if len(inp_ids) >= 32 and first_user_end > 2 and first_user_end < min(len(inp_ids) - 2, sft_seq_len - 2):
                if any(x != -100 for x in lbl_ids[: sft_seq_len + 1]):
                    sft_samples.append((inp_ids[: sft_seq_len + 1], lbl_ids[: sft_seq_len + 1], first_user_end))

        if len(uc_plain_ids) >= need_uc and len(sft_samples) >= max_sft:
            break

    uc_all = make_chunks(uc_plain_ids, seq_len)
    uc_train = uc_all[:max_train_chunks]
    uc_val = uc_all[max_train_chunks : max_train_chunks + max_val_chunks]
    print(f"  [Domain 3: ultrachat_plain (NO ChatML tags)] train={len(uc_train)} chunks, val={len(uc_val)} chunks", flush=True)
    print(f"  [Chat SFT pairs] prepared {len(sft_samples)} tokenized dialogues", flush=True)

    domains = {
        "wikitext2": {"train": wt_train, "val": wt_val},
        "tinystories": {"train": ts_train, "val": ts_val},
        "fineweb_edu": {"train": fw_train, "val": fw_val},
        "ultrachat_plain": {"train": uc_train, "val": uc_val},
    }
    return domains, sft_samples


@torch.no_grad()
def eval_chunks_ppl(
    model: SNCEJEPAModel,
    chunks: torch.Tensor,
    device: torch.device,
    bs: int = 32,
    force_domain: Optional[int] = None,
    fixed_gate_weights: Optional[torch.Tensor] = None,
    ema_alpha: Optional[float] = None,
) -> float:
    model.eval()
    tot_loss, tot_toks = 0.0, 0
    for i in range(0, len(chunks), bs):
        b = chunks[i : i + bs].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = model(
                b[:, :-1],
                force_domain=force_domain,
                fixed_gate_weights=fixed_gate_weights,
                ema_alpha=ema_alpha,
            )
        loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), b[:, 1:].reshape(-1), reduction="sum")
        tot_loss += float(loss.item())
        tot_toks += b[:, 1:].numel()
    return round(math.exp(min(tot_loss / max(1, tot_toks), 20.0)), 2)


def train_domain_epochs(
    model: SNCEJEPAModel,
    chunks: torch.Tensor,
    device: torch.device,
    domain_id: int,
    epochs: int = 3,
    bs: int = 32,
    lr: float = 6e-4,
    aux_coef: float = 0.01,
    sigreg_coef: float = 0.0,
    chunk_jepa_coef: float = 0.0,
) -> Dict[str, float]:
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.05, fused=True)
    total_steps = max(1, epochs * (len(chunks) // bs))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.1)

    t0 = time.time()
    toks = 0
    last_sig, last_cj = 0.0, 0.0
    use_jepa = (domain_id == 0) and (sigreg_coef > 0.0 or chunk_jepa_coef > 0.0)

    for _ in range(epochs):
        perm = torch.randperm(len(chunks))
        model.train()
        for i in range(0, len(chunks) - bs + 1, bs):
            b = chunks[perm[i : i + bs]].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, info = model(
                    b[:, :-1],
                    force_domain=domain_id,
                    return_aux_dict=True,
                    compute_jepa=use_jepa,
                )
                ce = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), b[:, 1:].reshape(-1))
                loss = ce + aux_coef * info["aux_loss"]
                if use_jepa:
                    loss = loss + sigreg_coef * info["sigreg_loss"] + chunk_jepa_coef * info["chunk_jepa_loss"]
                    last_sig = float(info["sigreg_loss"].item())
                    last_cj = float(info["chunk_jepa_loss"].item())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            toks += b[:, 1:].numel()

    elapsed = max(1e-3, time.time() - t0)
    return {
        "train_sec": round(elapsed, 1),
        "tok_per_sec": round(toks / elapsed, 1),
        "last_sigreg_loss": round(last_sig, 5),
        "last_chunk_jepa_loss": round(last_cj, 4),
    }


@torch.no_grad()
def eval_multidomain_routing_and_geometry(
    model: SNCEJEPAModel,
    domain_names: List[str],
    domains: Dict[str, Dict[str, torch.Tensor]],
    device: torch.device,
    ema_alpha: Optional[float] = None,
) -> Dict:
    model.eval()
    K = len(domain_names)
    confusion = [[0 for _ in range(K)] for _ in range(K)]
    per_domain = {}
    anchor_samples = []

    for true_k, name in enumerate(domain_names):
        val_c = domains[name]["val"][:96].to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h_anc = model.extract_anchor_features(val_c[:, :-1])
            gp = model.compute_domain_gates(h_anc, ema_alpha=ema_alpha)  # (B, L, K)
        anchor_samples.append(h_anc.float().reshape(-1, h_anc.size(-1))[:1024])

        # Soft probability assigned to true domain (averaged over all tokens)
        avg_prob_vec = gp.mean(dim=(0, 1)).cpu().tolist()
        # Hard argmax accuracy over all tokens and at sequence end
        tok_preds = gp.argmax(dim=-1)  # (B, L)
        tok_acc = float((tok_preds == true_k).float().mean().item())
        seq_preds = gp[:, -1, :].argmax(dim=-1)  # (B,)
        seq_acc = float((seq_preds == true_k).float().mean().item())

        for p in seq_preds.cpu().tolist():
            confusion[true_k][p] += 1

        per_domain[name] = {
            "avg_true_bank_prob_pct": round(100.0 * avg_prob_vec[true_k], 2),
            "token_argmax_acc_pct": round(100.0 * tok_acc, 2),
            "seq_end_argmax_acc_pct": round(100.0 * seq_acc, 2),
            "mean_gate_distribution": [round(x, 4) for x in avg_prob_vec],
        }

    all_anc = torch.cat(anchor_samples, dim=0)
    geom = measure_representation_geometry(all_anc)
    avg_tok_acc = round(
        sum(per_domain[n]["token_argmax_acc_pct"] for n in domain_names) / K, 2
    )
    avg_seq_acc = round(
        sum(per_domain[n]["seq_end_argmax_acc_pct"] for n in domain_names) / K, 2
    )
    return {
        "avg_token_routing_acc_pct": avg_tok_acc,
        "avg_seq_end_routing_acc_pct": avg_seq_acc,
        "per_domain": per_domain,
        "confusion_matrix_seq_end": confusion,
        "anchor_geometry": geom,
    }


@torch.no_grad()
def benchmark_sparse_inference_latency(model: SNCEJEPAModel, device: torch.device) -> Dict[str, float]:
    """Verify true sparse Top-M domain bank execution speeds up K=4 inference."""
    model.eval()
    vocab_hi = max(2, min(40000, model.emb.num_embeddings))
    x = torch.randint(1, vocab_hi, (16, 256), device=device)
    res = {}
    orig_top_m = [blk["schemas"].sparse_top_m for blk in model.blocks]
    for label, top_m in [("dense_all_4_banks", None), ("sparse_top2_banks", 2), ("sparse_top1_bank", 1)]:
        for blk in model.blocks:
            blk["schemas"].sparse_top_m = top_m
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = model(x, force_domain=None)
        torch.cuda.synchronize()
        t0 = time.time()
        iters = 20
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for _ in range(iters):
                _ = model(x, force_domain=None)
        torch.cuda.synchronize()
        res[label + "_ms"] = round((time.time() - t0) * 1000.0 / iters, 2)
    for blk, m in zip(model.blocks, orig_top_m):
        blk["schemas"].sparse_top_m = m
    return res


@torch.no_grad()
def run_exp_b_midstream_switch(
    model: SNCEJEPAModel,
    domains: Dict[str, Dict[str, torch.Tensor]],
    device: torch.device,
) -> Dict:
    """Exp B: Mid-stream domain switching on 512-token spliced sequences (256 Dom A + 256 Dom B)."""
    model.eval()
    pairs = [
        ("wt2_to_tinystories", "wikitext2", 0, "tinystories", 1),
        ("tinystories_to_fineweb", "tinystories", 1, "fineweb_edu", 2),
        ("fineweb_to_ultrachat", "fineweb_edu", 2, "ultrachat_plain", 3),
    ]
    out = {}
    for pname, d_a, id_a, d_b, id_b in pairs:
        n = min(64, len(domains[d_a]["val"]), len(domains[d_b]["val"]))
        # Concatenate 256 tokens from A + 257 tokens from B -> 513 tokens (inp=512, tgt=512)
        seq_a = domains[d_a]["val"][:n, :256]
        seq_b = domains[d_b]["val"][:n, :257]
        spliced = torch.cat([seq_a, seq_b], dim=1).to(device)  # (N, 513)

        mode_res = {}
        for mname, alpha in [
            ("global_prefix_mean", None),
            ("adaptive_ema_0.03", 0.03),
            ("adaptive_ema_0.05", 0.05),
            ("adaptive_ema_0.08", 0.08),
        ]:
            inp, tgt = spliced[:, :-1], spliced[:, 1:]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, info = model(inp, force_domain=None, return_aux_dict=True, ema_alpha=alpha)
            gp = info["gate_probs"]  # (N, 512, K)
            lp = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), tgt.reshape(-1), reduction="none").view(n, 512)

            ppl_first = round(math.exp(min(float(lp[:, :256].mean().item()), 20.0)), 2)
            ppl_second = round(math.exp(min(float(lp[:, 256:].mean().item()), 20.0)), 2)
            # Last 128 tokens of second half (post-transition steady state)
            ppl_second_tail = round(math.exp(min(float(lp[:, 384:].mean().item()), 20.0)), 2)

            acc_first = round(100.0 * float((gp[:, :256].argmax(-1) == id_a).float().mean().item()), 2)
            acc_second = round(100.0 * float((gp[:, 256:].argmax(-1) == id_b).float().mean().item()), 2)
            acc_second_tail = round(100.0 * float((gp[:, 384:].argmax(-1) == id_b).float().mean().item()), 2)

            # Tokens after switch (position 256) until mean probability of domain B exceeds domain A
            mean_p_b = gp[:, 256:, id_b].mean(dim=0)
            mean_p_a = gp[:, 256:, id_a].mean(dim=0)
            flipped = torch.where(mean_p_b > mean_p_a)[0]
            flip_delay = int(flipped[0].item()) if len(flipped) > 0 else -1

            mode_res[mname] = {
                "first_half_ppl": ppl_first,
                "second_half_ppl": ppl_second,
                "second_tail128_ppl": ppl_second_tail,
                "first_half_routing_acc_pct": acc_first,
                "second_half_routing_acc_pct": acc_second,
                "second_tail128_routing_acc_pct": acc_second_tail,
                "flip_delay_tokens": flip_delay,
            }
        out[pname] = mode_res
    return out


def compute_roc_auc(id_scores: np.ndarray, ood_scores: np.ndarray) -> float:
    """Exact Mann-Whitney U ROC-AUC without external sklearn dependency."""
    y = np.concatenate([np.zeros_like(id_scores), np.ones_like(ood_scores)])
    s = np.concatenate([id_scores, ood_scores])
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1)
    n1 = int(y.sum())
    n0 = len(y) - n1
    auc = (ranks[y == 1].sum() - n1 * (n1 + 1) / 2.0) / max(1, n0 * n1)
    return round(float(auc), 4)


@torch.no_grad()
def run_exp_d_surprise_ood(
    model: SNCEJEPAModel,
    domains: Dict[str, Dict[str, torch.Tensor]],
    device: torch.device,
) -> Dict:
    """Exp D: Evaluate Chunk-JEPA Latent Surprise Delta-E_JEPA as an unsupervised OOD shift detector."""
    model.eval()
    id_chunks = domains["wikitext2"]["val"][:128, :-1].to(device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        id_s = model.compute_latent_surprise(id_chunks).cpu().numpy()

    out = {"id_wikitext2_mean_surprise": round(float(id_s.mean()), 4), "ood_detection": {}}
    for name in ["tinystories", "fineweb_edu", "ultrachat_plain"]:
        ood_c = domains[name]["val"][:128, :-1].to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ood_s = model.compute_latent_surprise(ood_c).cpu().numpy()
        out["ood_detection"][name] = {
            "mean_surprise": round(float(ood_s.mean()), 4),
            "surprise_ratio_vs_id": round(float(ood_s.mean() / max(1e-6, id_s.mean())), 3),
            "auroc": compute_roc_auc(id_s, ood_s),
        }

    # Shuffled token sequence sanity check (structural destruction -> high surprise)
    shuf = id_chunks.clone()
    for i in range(shuf.size(0)):
        shuf[i] = shuf[i, torch.randperm(shuf.size(1), device=device)]
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        shuf_s = model.compute_latent_surprise(shuf).cpu().numpy()
    out["ood_detection"]["shuffled_tokens"] = {
        "mean_surprise": round(float(shuf_s.mean()), 4),
        "surprise_ratio_vs_id": round(float(shuf_s.mean() / max(1e-6, id_s.mean())), 3),
        "auroc": compute_roc_auc(id_s, shuf_s),
    }
    return out


def run_exp_c_sft_dualview_and_attribution(
    base_state_dict: Dict[str, torch.Tensor],
    base_config: Dict,
    wt_train: torch.Tensor,
    wt_val: torch.Tensor,
    sft_samples: List[Tuple[List[int], List[int], int]],
    eos_id: int,
    device: torch.device,
) -> Dict:
    """Exp C: Dual-View LLM-JEPA Chat SFT + Full Attribution Matrix (Base / Bank1 / Static Soup / Dynamic Gate)."""
    split_idx = int(len(sft_samples) * 0.9)
    tr_sft = sft_samples[:split_idx]
    va_sft = sft_samples[split_idx:]

    def make_sft_batch(items, max_cap: int = 512):
        max_l = max(len(x[0]) for x in items)
        max_l = min(max_cap + 1, ((max_l + 31) // 32) * 32 + 1)
        inp = torch.full((len(items), max_l - 1), eos_id, dtype=torch.long)
        lbl = torch.full((len(items), max_l - 1), -100, dtype=torch.long)
        u_pos = torch.zeros(len(items), dtype=torch.long)
        for bi, (ii, ll, up) in enumerate(items):
            li = min(len(ii) - 1, max_l - 1)
            inp[bi, :li] = torch.tensor(ii[:li], dtype=torch.long)
            lbl[bi, :li] = torch.tensor(ll[1 : li + 1], dtype=torch.long)
            u_pos[bi] = min(up, li - 1)
        return inp, lbl, u_pos

    @torch.no_grad()
    def eval_sft_val_ppl(model: SNCEJEPAModel, force_domain: Optional[int], fixed_w: Optional[torch.Tensor] = None):
        model.eval()
        tot_loss, tot_toks = 0.0, 0
        g1_vals = []
        for i in range(0, len(va_sft), 16):
            batch_items = va_sft[i : i + 16]
            inp, lbl, _ = make_sft_batch(batch_items)
            inp, lbl = inp.to(device), lbl.to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, info = model(
                    inp,
                    force_domain=force_domain,
                    return_aux_dict=True,
                    fixed_gate_weights=fixed_w,
                )
            loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), lbl.reshape(-1), ignore_index=-100, reduction="sum")
            tot_loss += float(loss.item())
            tot_toks += int((lbl != -100).sum().item())
            if "gate_probs" in info:
                g1_vals.append(float(info["gate_probs"][..., 1].mean().item()))
        ppl = round(math.exp(min(tot_loss / max(1, tot_toks), 20.0)), 2)
        avg_g1 = round(sum(g1_vals) / len(g1_vals), 4) if g1_vals else None
        return ppl, avg_g1

    # Prepare SFT anchor-profiling tensor
    sft_prof_batches = []
    for i in range(0, min(640, len(tr_sft)), 32):
        inp, _, _ = make_sft_batch(tr_sft[i : i + 32], max_cap=256)
        sft_prof_batches.append(inp)
    sft_prof_chunks = torch.cat([F.pad(b, (0, max(0, 256 - b.size(1))), value=eos_id)[:, :256] for b in sft_prof_batches], dim=0)

    out = {}
    for variant, dv_coef in [("sft_pure_ntp", 0.0), ("sft_dualview_llm_jepa", 0.15)]:
        set_seed(42)
        cfg = dict(base_config)
        cfg["use_dual_view_jepa"] = True
        cfg["gate_ema_alpha"] = None
        model = SNCEJEPAModel(**cfg).to(device)
        model.load_state_dict(base_state_dict, strict=False)

        # Record Domain 0 (WT2) & Domain 1 (UltraChat ChatML) stats, warm-start Bank 1 from Bank 0
        model.record_anchor_stats(wt_train, domain_id=0, bs=32)
        dom1_id, trainable = model.add_and_activate_domain(warm_start_from=0)
        assert dom1_id == 1
        model.record_anchor_stats(sft_prof_chunks, domain_id=1, bs=32)

        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=5e-4, betas=(0.9, 0.95), weight_decay=0.05, fused=True)
        bs = 16
        epochs = 2
        total_steps = max(1, epochs * (len(tr_sft) // bs))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=5e-5)

        t0 = time.time()
        last_dv = 0.0
        for _ in range(epochs):
            perm = torch.randperm(len(tr_sft)).tolist()
            model.train()
            for i in range(0, len(perm) - bs + 1, bs):
                items = [tr_sft[perm[j]] for j in range(i, i + bs)]
                inp, lbl, u_pos = make_sft_batch(items)
                inp, lbl, u_pos = inp.to(device), lbl.to(device), u_pos.to(device)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits, info = model(inp, force_domain=1, return_aux_dict=True)
                    ce = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), lbl.reshape(-1), ignore_index=-100)
                    loss = ce

                    if dv_coef > 0.0:
                        # View 1: current Bank-1 hidden state at end of User prompt
                        b_idx = torch.arange(inp.size(0), device=device)
                        v1_user = info["h_final"][b_idx, u_pos, :]  # (B, D)

                        # View 2: frozen Bank-0 semantic summary of Assistant response tokens
                        with torch.no_grad():
                            _, info0 = model(inp, force_domain=0, return_aux_dict=True)
                            asst_mask = (lbl != -100).float().unsqueeze(-1)
                            v2_asst = (info0["h_final"].float() * asst_mask).sum(dim=1) / asst_mask.sum(dim=1).clamp(min=1.0)

                        dv_loss = model.dual_view_jepa(v1_user, v2_asst)
                        loss = loss + dv_coef * dv_loss
                        last_dv = float(dv_loss.item())

                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()

        train_sec = round(time.time() - t0, 1)

        # Full Attribution Matrix: Base vs Bank-1 vs Fixed Static Soup vs Auto Fisher Gate
        model.eval()
        with torch.no_grad():
            wt_sub = wt_val[:96, :-1].to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                wt_gp = model.compute_domain_gates(model.extract_anchor_features(wt_sub))
            wt_avg_g1 = round(float(wt_gp[..., 1].mean().item()), 4)

        attr = {}
        configs_eval = [
            ("force_bank0_base", 0, None),
            ("force_bank1_sft", 1, None),
            ("static_soup_g1_0.05", None, torch.tensor([0.95, 0.05])),
            ("static_soup_g1_0.10", None, torch.tensor([0.90, 0.10])),
            ("static_soup_g1_0.20", None, torch.tensor([0.80, 0.20])),
            ("static_soup_g1_0.50", None, torch.tensor([0.50, 0.50])),
            ("auto_fisher_gate", None, None),
        ]
        for cname, fdom, fw in configs_eval:
            wt_p = eval_chunks_ppl(model, wt_val, device, force_domain=fdom, fixed_gate_weights=fw)
            sft_p, sft_g1 = eval_sft_val_ppl(model, force_domain=fdom, fixed_w=fw)
            row = {"wt2_test_ppl": wt_p, "ultrachat_val_ppl": sft_p}
            if cname == "auto_fisher_gate":
                row["wt2_avg_g1_prob"] = wt_avg_g1
                row["ultrachat_avg_g1_prob"] = sft_g1
            attr[cname] = row

        out[variant] = {
            "trainable_params_m": round(trainable / 1e6, 2),
            "train_sec": train_sec,
            "last_dualview_jepa_loss": round(last_dv, 4),
            "attribution_matrix": attr,
        }
        print(
            f"  [Exp C | {variant}] ({train_sec}s) Base WT2={attr['force_bank0_base']['wt2_test_ppl']} | "
            f"Auto WT2={attr['auto_fisher_gate']['wt2_test_ppl']} (g1={wt_avg_g1}) | "
            f"Auto Chat={attr['auto_fisher_gate']['ultrachat_val_ppl']} (g1={attr['auto_fisher_gate']['ultrachat_avg_g1_prob']})",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()

    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=str, default="/workspace/snce_jepa_exp")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--max-train-chunks", type=int, default=4500)
    ap.add_argument("--max-val-chunks", type=int, default=450)
    args = ap.parse_args()

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    for stale in ("exit_code.txt", "download_ack.flag"):
        p = work_dir / stale
        if p.exists():
            p.unlink()
    prog_path = work_dir / "progress.json"
    res_path = work_dir / "snce_jepa_ablation_results.json"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    t_start = time.time()

    write_json_atomic(prog_path, {"stage": "preparing_data", "gpu": gpu_name, "elapsed_sec": 0.0})
    tok = load_gpt2_tokenizer(work_dir)
    domains, sft_samples = prepare_four_format_free_domains(
        tok, work_dir / "data", seq_len=256, max_train_chunks=args.max_train_chunks, max_val_chunks=args.max_val_chunks
    )
    domain_names = ["wikitext2", "tinystories", "fineweb_edu", "ultrachat_plain"]

    results: Dict = {
        "gpu": gpu_name,
        "domains_order": domain_names,
        "format_free_continual": True,
        "exp_a_k4_multidomain": {},
        "exp_b_midstream_switch": {},
        "exp_c_sft_dualview_attribution": {},
        "exp_d_surprise_ood": {},
    }

    # =========================================================================
    # EXP A: K=4 FORMAT-FREE MULTI-DOMAIN CONTINUAL ABLATION
    # =========================================================================
    variants = [
        ("baseline_schema_iso_v3", dict(anchor_layers=1, sigreg_coef=0.0, chunk_jepa_coef=0.0, use_chunk_jepa=False)),
        ("plus_sigreg", dict(anchor_layers=1, sigreg_coef=0.05, chunk_jepa_coef=0.0, use_chunk_jepa=False)),
        ("plus_sigreg_chunk_L0", dict(anchor_layers=1, sigreg_coef=0.05, chunk_jepa_coef=0.10, use_chunk_jepa=True)),
        ("plus_sigreg_chunk_L0L1", dict(anchor_layers=2, sigreg_coef=0.05, chunk_jepa_coef=0.10, use_chunk_jepa=True)),
    ]

    saved_base_for_exp_c = None
    saved_cfg_for_exp_c = None

    for v_idx, (vname, vcfg) in enumerate(variants, 1):
        print("\n" + "=" * 76, flush=True)
        print(f"[EXP A {v_idx}/{len(variants)}] Running variant: {vname} | {vcfg}", flush=True)
        print("=" * 76, flush=True)
        write_json_atomic(prog_path, {
            "stage": f"exp_a_{vname}",
            "step": v_idx,
            "total_steps": len(variants) + 2,
            "elapsed_sec": round(time.time() - t_start, 1),
        })

        set_seed(42)
        model = SNCEJEPAModel(
            vocab_size=50304,
            d_model=512,
            num_layers=8,
            num_heads=8,
            num_schemas_per_bank=4,
            top_k=2,
            rank=256,
            shared_rank=256,
            tau=5.0,
            anchor_layers=vcfg["anchor_layers"],
            max_domains=8,
            sparse_top_m=2,
            gate_ema_alpha=None,
            chunk_size=32,
            use_chunk_jepa=vcfg["use_chunk_jepa"],
            use_dual_view_jepa=False,
        ).to(device)

        # Phase 0: Pretrain Domain 0 (WikiText-2)
        tr0_stats = train_domain_epochs(
            model,
            domains[domain_names[0]]["train"],
            device,
            domain_id=0,
            epochs=args.epochs,
            bs=32,
            lr=6e-4,
            aux_coef=0.01,
            sigreg_coef=vcfg["sigreg_coef"],
            chunk_jepa_coef=vcfg["chunk_jepa_coef"],
        )
        model.record_anchor_stats(domains[domain_names[0]]["train"], domain_id=0, bs=32)

        pre_shift_ppls = {
            domain_names[0]: eval_chunks_ppl(model, domains[domain_names[0]]["val"], device, force_domain=0)
        }
        zero_shot_ppls = {
            name: eval_chunks_ppl(model, domains[name]["val"], device, force_domain=0)
            for name in domain_names[1:]
        }
        print(f"  Phase 0 (WT2) PPL={pre_shift_ppls['wikitext2']} | train={tr0_stats} | 0-shot={zero_shot_ppls}", flush=True)

        # Save Domain-0 checkpoint of plus_sigreg_chunk_L0 for Exp C (SFT) & run Exp D (Surprise OOD)
        if vname == "plus_sigreg_chunk_L0":
            saved_base_for_exp_c = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            saved_cfg_for_exp_c = dict(model.config)
            print("  [EXP D] Evaluating Chunk-JEPA Latent Surprise OOD Detection...", flush=True)
            results["exp_d_surprise_ood"] = run_exp_d_surprise_ood(model, domains, device)
            print(f"  [EXP D RESULT] {results['exp_d_surprise_ood']}", flush=True)

        # Sequential Zero-Replay Continual Adaptation across Domains 1, 2, 3
        trainable_per_dom = 0
        for dom_k in range(1, len(domain_names)):
            dname = domain_names[dom_k]
            new_id, trainable_per_dom = model.add_and_activate_domain(warm_start_from=0)
            assert new_id == dom_k
            model.record_anchor_stats(domains[dname]["train"], domain_id=dom_k, bs=32)
            trk = train_domain_epochs(
                model,
                domains[dname]["train"],
                device,
                domain_id=dom_k,
                epochs=args.epochs,
                bs=32,
                lr=1e-3,
                aux_coef=0.0,
            )
            p_dom = eval_chunks_ppl(model, domains[dname]["val"], device, force_domain=dom_k)
            pre_shift_ppls[dname] = p_dom
            print(f"  Phase {dom_k} ({dname}) Isolated Bank PPL={p_dom} | {trk}", flush=True)

        # Evaluate STRICTLY TASK-ID-FREE across all 4 domains at tau=5 and tau=8
        tau_eval = {}
        for tau in (5.0, 8.0):
            model.tau = tau
            post_ppls = {
                name: eval_chunks_ppl(model, domains[name]["val"], device, force_domain=None)
                for name in domain_names
            }
            ratios = {
                name: round(post_ppls[name] / max(1e-6, pre_shift_ppls[name]), 4)
                for name in domain_names
            }
            routing = eval_multidomain_routing_and_geometry(model, domain_names, domains, device)
            avg_forget_ratio = round(sum(ratios[n] for n in domain_names[:3]) / 3.0, 4)
            avg_4dom_ppl = round(sum(post_ppls.values()) / len(domain_names), 2)
            tau_eval[f"tau_{int(tau)}"] = {
                "post_ppls_task_id_free": post_ppls,
                "forgetting_ratios_vs_isolated": ratios,
                "avg_old_3domain_forgetting_ratio": avg_forget_ratio,
                "avg_4domain_ppl": avg_4dom_ppl,
                "routing_and_geometry": routing,
            }
            print(
                f"  [{vname} | tau={tau}] 4-Dom PPLs={post_ppls} | AvgOldRatio={avg_forget_ratio}x | "
                f"TokRouteAcc={routing['avg_token_routing_acc_pct']}% | SeqRouteAcc={routing['avg_seq_end_routing_acc_pct']}% | "
                f"OffDiagCov={routing['anchor_geometry']['off_diag_cov_rms']} | EffRank={routing['anchor_geometry']['effective_rank']}",
                flush=True,
            )

        sparse_lat = benchmark_sparse_inference_latency(model, device)
        results["exp_a_k4_multidomain"][vname] = {
            "config": vcfg,
            "trainable_per_new_domain_m": round(trainable_per_dom / 1e6, 2),
            "phase0_train_stats": tr0_stats,
            "isolated_pre_shift_ppls": pre_shift_ppls,
            "zero_shot_before_adapt_ppls": zero_shot_ppls,
            "sparse_inference_latency": sparse_lat,
            "task_id_free_eval": tau_eval,
        }

        # Run Exp B (Mid-Stream Domain Switching) on plus_sigreg_chunk_L0
        if vname == "plus_sigreg_chunk_L0":
            print("\n[EXP B] Running Mid-Stream Domain Switch Test (Global Mean vs Adaptive Causal EMA)...", flush=True)
            model.tau = 6.0
            results["exp_b_midstream_switch"] = run_exp_b_midstream_switch(model, domains, device)
            print(f"  [EXP B RESULT] {json.dumps(results['exp_b_midstream_switch'], indent=2)}", flush=True)

        write_json_atomic(res_path, results)
        del model
        torch.cuda.empty_cache()

    # =========================================================================
    # EXP C: DUAL-VIEW LLM-JEPA SFT + FULL ATTRIBUTION MATRIX
    # =========================================================================
    if saved_base_for_exp_c is not None and saved_cfg_for_exp_c is not None:
        print("\n" + "=" * 76, flush=True)
        print("[EXP C] Running Chat SFT Dual-View LLM-JEPA + Full Attribution Matrix", flush=True)
        print("=" * 76, flush=True)
        write_json_atomic(prog_path, {
            "stage": "exp_c_sft_dualview_attribution",
            "step": len(variants) + 1,
            "total_steps": len(variants) + 2,
            "elapsed_sec": round(time.time() - t_start, 1),
        })
        results["exp_c_sft_dualview_attribution"] = run_exp_c_sft_dualview_and_attribution(
            saved_base_for_exp_c,
            saved_cfg_for_exp_c,
            domains["wikitext2"]["train"],
            domains["wikitext2"]["val"],
            sft_samples,
            tok.eos_token_id,
            device,
        )

    results["total_elapsed_sec"] = round(time.time() - t_start, 1)
    results["peak_vram_gb"] = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2) if device.type == "cuda" else 0.0
    write_json_atomic(res_path, results)
    write_json_atomic(prog_path, {
        "stage": "completed",
        "step": len(variants) + 2,
        "total_steps": len(variants) + 2,
        "elapsed_sec": results["total_elapsed_sec"],
        "results_file": str(res_path),
    })
    print(f"\n[ALL DONE] Saved {res_path} in {results['total_elapsed_sec']}s (Peak VRAM {results['peak_vram_gb']} GB)", flush=True)


if __name__ == "__main__":
    main()

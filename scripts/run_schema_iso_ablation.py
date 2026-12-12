"""Controlled 5-Way Zero-Replay Continual Adaptation Ablation (WikiText-2 -> TinyStories).

Strictly Task-ID-Free, Strictly Causal, Strictly Zero-Replay, Same Seed (42), Same Data:
  1. Modern Causal Transformer (Full FT)
  2. Pure Matrix-FHRR / Gated DeltaNet equiv. (Full FT)
  3. Full SNCE - Switch-MoE (Unfrozen + aux_loss) [previous failure mode]
  4. Pure Matrix-FHRR + Frozen-Backbone Residual Adapter / LoRA (matched trainable params, NO cognitive routing)
  5. SNCE-SchemaIso (Cognitive Prototype-Gated Schema Isolation: causal EMA domain prototype routing,
     old schemas 0..3 frozen, new schemas 4..7 unlocked, aux_loss OFF during adaptation, strictly task-ID-free)
"""

from __future__ import annotations
import os as _os
_SNCE_ROOT = _os.environ.get("SNCE_WORK_DIR", ".")

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

sys.path.insert(0, _SNCE_ROOT)
sys.path.insert(0, f"{_SNCE_ROOT}/snce_1b_chat")

from train_snce_matrix_chat import MatrixFHRRMixer, RMSNorm, count_params
from run_eval_and_ablation import (
    AblationLM,
    SwiGLUFFN,
    eval_chunks_ppl,
    make_chunks,
    train_epochs,
)


class CognitiveSchemaBank(nn.Module):
    """Schema Bank supporting Cognitive Prototype-Gated Continual Isolation (strictly causal & task-ID-free)."""

    def __init__(self, d_model: int, num_schemas_per_bank: int = 4, top_k: int = 2, rank: int = 256, shared_rank: int = 256):
        super().__init__()
        self.d_model = d_model
        self.num_schemas = num_schemas_per_bank
        self.top_k = top_k

        # Shared core FFN
        self.shared_u = nn.Linear(d_model, shared_rank, bias=False)
        self.shared_v = nn.Linear(shared_rank, d_model, bias=False)

        # Bank 1 (Phase 1 schemas)
        self.router1 = nn.Linear(d_model, num_schemas_per_bank, bias=False)
        self.U1 = nn.Parameter(torch.randn(num_schemas_per_bank, d_model, rank) * 0.02)
        self.V1 = nn.Parameter(torch.randn(num_schemas_per_bank, rank, d_model) * 0.02)

        # Bank 2 (Phase 2 schemas, unlocked only in Phase 2)
        self.router2 = nn.Linear(d_model, num_schemas_per_bank, bias=False)
        self.U2 = nn.Parameter(torch.randn(num_schemas_per_bank, d_model, rank) * 0.02)
        self.V2 = nn.Parameter(torch.randn(num_schemas_per_bank, rank, d_model) * 0.02)

        # Stored normalized domain prototypes (zero data replay: 1 vector per phase!)
        self.register_buffer("proto1", torch.zeros(d_model))
        self.register_buffer("proto2", torch.zeros(d_model))
        self.register_buffer("phase2_enabled", torch.tensor(False, dtype=torch.bool))
        self.gate_sharpness = 25.0

    def _run_bank(self, flat: torch.Tensor, router: nn.Linear, U: nn.Parameter, V: nn.Parameter) -> Tuple[torch.Tensor, torch.Tensor]:
        logits = router(flat)
        probs = F.softmax(logits.float(), dim=-1)
        top_v, top_i = torch.topk(logits, k=self.top_k, dim=-1)
        gates_k = F.softmax(top_v, dim=-1).to(flat.dtype)

        one_hot = torch.zeros_like(probs)
        one_hot.scatter_(1, top_i, 1.0 / self.top_k)
        aux = self.num_schemas * (probs.mean(dim=0) * one_hot.mean(dim=0)).sum()

        G = torch.zeros(flat.shape[0], self.num_schemas, device=flat.device, dtype=flat.dtype)
        G.scatter_(1, top_i, gates_k)
        h = F.silu(torch.einsum("nd,edr->ner", flat, U))
        h = h * G.unsqueeze(-1)
        out = torch.einsum("ner,erd->nd", h, V)
        return out, aux

    def forward(self, x: torch.Tensor, force_bank: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        B, L, D = x.shape
        flat = x.reshape(B * L, D)
        shared_out = self.shared_v(F.silu(self.shared_u(flat)))

        if not bool(self.phase2_enabled.item()) or force_bank == 1:
            b1_out, aux = self._run_bank(flat, self.router1, self.U1, self.V1)
            return (shared_out + b1_out).view(B, L, D), aux

        if force_bank == 2:
            # During Phase 2 training on new domain stream, route cleanly to Bank 2 (zero interference to Bank 1)
            b2_out, _ = self._run_bank(flat, self.router2, self.U2, self.V2)
            return (shared_out + b2_out).view(B, L, D), torch.zeros((), device=x.device, dtype=torch.float32)

        # Strictly Causal, Task-ID-Free Cognitive Prototype Gating at Inference:
        # Running causal mean of hidden states h[0..t] (O(1) state in recurrent mode!)
        x_f = x.float()
        cumsum = torch.cumsum(x_f, dim=1)
        denom = torch.arange(1, L + 1, device=x.device, dtype=torch.float32).view(1, L, 1)
        causal_mean = F.normalize(cumsum / denom, p=2, dim=-1)  # (B, L, D)

        s1 = torch.einsum("bld,d->bl", causal_mean, self.proto1.float())
        s2 = torch.einsum("bld,d->bl", causal_mean, self.proto2.float())
        # Gate g2 in (0, 1): ~0 on Phase 1 domain, ~1 on Phase 2 domain
        g2 = torch.sigmoid(self.gate_sharpness * (s2 - s1)).to(x.dtype).reshape(B * L, 1)

        b1_out, _ = self._run_bank(flat, self.router1, self.U1, self.V1)
        b2_out, _ = self._run_bank(flat, self.router2, self.U2, self.V2)
        blended = (1.0 - g2) * b1_out + g2 * b2_out
        return (shared_out + blended).view(B, L, D), torch.zeros((), device=x.device, dtype=torch.float32)


class SNCESchemaIsoLM(nn.Module):
    def __init__(self, vocab_size: int = 50304, d_model: int = 512, num_layers: int = 8, num_heads: int = 8):
        super().__init__()
        self.d_model = d_model
        self.emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([
            nn.ModuleDict({
                "norm1": RMSNorm(d_model),
                "mixer": MatrixFHRRMixer(d_model, num_heads=num_heads),
                "norm2": RMSNorm(d_model),
                "schemas": CognitiveSchemaBank(d_model, num_schemas_per_bank=4, top_k=2, rank=256, shared_rank=256),
            })
            for _ in range(num_layers)
        ])
        self.norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(vocab_size, d_model, bias=False)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.emb.weight
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor, force_bank: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.emb(x)
        tot_aux = torch.zeros((), device=x.device, dtype=torch.float32)
        for blk in self.blocks:
            h = h + blk["mixer"](blk["norm1"](h))
            s_out, aux = blk["schemas"](blk["norm2"](h), force_bank=force_bank)
            h = h + s_out
            tot_aux = tot_aux + aux
        return self.lm_head(self.norm(h)), tot_aux / len(self.blocks)

    @torch.no_grad()
    def record_domain_prototypes(self, chunks: torch.Tensor, device: torch.device, slot: int, max_batches: int = 40, bs: int = 32) -> None:
        self.eval()
        sums = [torch.zeros(self.d_model, device=device, dtype=torch.float64) for _ in self.blocks]
        counts = 0
        for bi in range(min(max_batches, len(chunks) // bs)):
            b = chunks[bi * bs : (bi + 1) * bs].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = self.emb(b[:, :-1])
                for li, blk in enumerate(self.blocks):
                    h = h + blk["mixer"](blk["norm1"](h))
                    h_norm = blk["norm2"](h)
                    sums[li] += h_norm.float().sum(dim=(0, 1)).double()
                    s_out, _ = blk["schemas"](h_norm, force_bank=1)
                    h = h + s_out
            counts += b[:, :-1].numel()
        for li, blk in enumerate(self.blocks):
            proto = F.normalize((sums[li] / max(1, counts)).float(), p=2, dim=0)
            if slot == 1:
                blk["schemas"].proto1.copy_(proto)
            else:
                blk["schemas"].proto2.copy_(proto)

    def freeze_for_phase2(self) -> int:
        for p in self.parameters():
            p.requires_grad = False
        trainable = 0
        for blk in self.blocks:
            sb = blk["schemas"]
            sb.phase2_enabled.fill_(True)
            for p in [sb.router2.weight, sb.U2, sb.V2]:
                p.requires_grad = True
                trainable += p.numel()
        return trainable


class FrozenMatrixFHRRWithAdapter(nn.Module):
    """Fair PEFT baseline: identical frozen Pure Matrix-FHRR backbone + matched-parameter bottleneck adapter (no cognitive routing)."""

    def __init__(self, base_model: AblationLM, adapter_rank: int = 1024):
        super().__init__()
        self.base = base_model
        for p in self.base.parameters():
            p.requires_grad = False
        d = base_model.emb.embedding_dim
        self.adapters = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d, adapter_rank, bias=False),
                nn.SiLU(),
                nn.Linear(adapter_rank, d, bias=False),
            )
            for _ in base_model.blocks
        ])
        for ad in self.adapters:
            nn.init.normal_(ad[0].weight, mean=0.0, std=0.02)
            nn.init.zeros_(ad[2].weight)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.base.emb(x)
        for blk, ad in zip(self.base.blocks, self.adapters):
            h = h + blk["mixer"](blk["norm1"](h))
            h_n2 = blk["norm2"](h)
            h = h + blk["ffn"](h_n2) + ad(h_n2)
        return self.base.lm_head(self.base.norm(h)), torch.zeros((), device=x.device, dtype=torch.float32)


def train_epochs_custom(
    model: nn.Module,
    chunks: torch.Tensor,
    device: torch.device,
    epochs: int = 3,
    bs: int = 32,
    lr: float = 6e-4,
    aux_coef: float = 0.01,
    force_bank: Optional[int] = None,
) -> float:
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.05, fused=True)
    total_steps = max(1, epochs * (len(chunks) // bs))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.1)
    t0 = time.time()
    toks = 0
    for _ in range(epochs):
        perm = torch.randperm(len(chunks))
        model.train()
        for i in range(0, len(chunks) - bs + 1, bs):
            b = chunks[perm[i : i + bs]].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                if force_bank is not None:
                    logits, aux = model(b[:, :-1], force_bank=force_bank)
                else:
                    logits, aux = model(b[:, :-1])
                ce = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), b[:, 1:].reshape(-1))
                loss = ce + aux_coef * aux
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            toks += b[:, 1:].numel()
    return round(toks / max(1e-3, time.time() - t0), 1)


@torch.no_grad()
def eval_routing_accuracy(model: SNCESchemaIsoLM, wt_chunks: torch.Tensor, ts_chunks: torch.Tensor, device: torch.device) -> Dict[str, float]:
    """Measure task-ID-free causal prototype gate accuracy on unseen test sets (WT2 -> Bank 1, TS -> Bank 2)."""
    model.eval()
    stats = {}
    for name, chunks, expect_bank2 in [("wt2_test", wt_chunks[:32], False), ("ts_val", ts_chunks[:32], True)]:
        b = chunks.to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = model.emb(b[:, :-1])
            g2_vals = []
            for blk in model.blocks:
                h = h + blk["mixer"](blk["norm1"](h))
                hn = blk["norm2"](h)
                sb = blk["schemas"]
                L = hn.size(1)
                cm = F.normalize(torch.cumsum(hn.float(), dim=1) / torch.arange(1, L + 1, device=device).view(1, L, 1), p=2, dim=-1)
                s1 = torch.einsum("bld,d->bl", cm, sb.proto1.float())
                s2 = torch.einsum("bld,d->bl", cm, sb.proto2.float())
                g2 = torch.sigmoid(sb.gate_sharpness * (s2 - s1))
                g2_vals.append(g2.mean().item())
                s_out, _ = sb(hn, force_bank=None)
                h = h + s_out
        avg_g2 = sum(g2_vals) / len(g2_vals)
        acc = avg_g2 if expect_bank2 else (1.0 - avg_g2)
        stats[name] = {"avg_bank2_gate": round(avg_g2, 4), "correct_bank_routing_pct": round(100.0 * acc, 2)}
    return stats


def main() -> None:
    device = torch.device("cuda")
    pack_dir = Path(f"{_SNCE_ROOT}/eval_ablation_pack")
    tok = AutoTokenizer.from_pretrained(f"{_SNCE_ROOT}/snce_1b_chat/tokenizer")
    seq_len = 256
    t_all = time.time()

    def load_wt_ids(p: Path) -> List[int]:
        t = pq.read_table(p)
        txt = "\n\n".join([x for x in t["text"].to_pylist() if x and x.strip()])
        return tok.encode(txt, add_special_tokens=False)

    wt_train = make_chunks(load_wt_ids(pack_dir / "wikitext2_train.parquet"), seq_len)
    wt_test = make_chunks(load_wt_ids(pack_dir / "wikitext2_test.parquet"), seq_len)
    ts_txt = (pack_dir / "tinystories_slice.txt").read_text(encoding="utf-8", errors="ignore")
    ts_ids = tok.encode(ts_txt, add_special_tokens=False)
    split_idx = int(len(ts_ids) * 0.9)
    ts_train = make_chunks(ts_ids[:split_idx], seq_len)
    ts_val = make_chunks(ts_ids[split_idx:], seq_len)

    results = {}

    # 1. Pure Matrix-FHRR + Frozen-Backbone Adapter/LoRA (fair PEFT baseline, matched 8.39M trainable params)
    print("\n>>> [1/2] Pure Matrix-FHRR + Frozen-Backbone Residual Adapter (8.39M trainable, NO routing)...", flush=True)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    base_fhrr = AblationLM("pure_matrix_fhrr", vocab_size=50304, d_model=512, num_layers=8, num_heads=8).to(device)
    train_epochs(base_fhrr, wt_train, device, epochs=3, bs=32, lr=6e-4)
    wt_b = eval_chunks_ppl(base_fhrr, wt_test, device)
    ts_b = eval_chunks_ppl(base_fhrr, ts_val, device)
    print(f"  Phase 1 (WT2): WT2 PPL={wt_b:.2f} | TS Zero-Shot PPL={ts_b:.2f}", flush=True)

    peft_model = FrozenMatrixFHRRWithAdapter(base_fhrr, adapter_rank=1024).to(device)
    tr_p = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    train_epochs_custom(peft_model, ts_train, device, epochs=3, bs=32, lr=1e-3, aux_coef=0.0)
    wt_a = eval_chunks_ppl(peft_model, wt_test, device)
    ts_a = eval_chunks_ppl(peft_model, ts_val, device)
    drift = round(wt_a - wt_b, 2)
    ratio = round(wt_a / max(1e-6, wt_b), 2)
    print(f"  Phase 2 (TS, Adapter 8.39M, 0-Replay): TS Val PPL={ts_a:.2f} | WT2 Post-Shift PPL={wt_a:.2f} (drift=+{drift:.2f}, {ratio}x)", flush=True)
    results["pure_matrix_fhrr_plus_adapter"] = {
        "trainable_phase2_params_m": round(tr_p / 1e6, 2),
        "wt2_ppl_before_shift": wt_b,
        "ts_ppl_before_shift": ts_b,
        "ts_ppl_after_shift": ts_a,
        "wt2_ppl_after_shift": wt_a,
        "wt2_forgetting_drift": drift,
        "wt2_forgetting_ratio": ratio,
    }
    del peft_model, base_fhrr
    torch.cuda.empty_cache()

    # 2. SNCE-SchemaIso (Cognitive Prototype-Gated Schema Isolation, strictly causal & task-ID-free)
    print("\n>>> [2/2] SNCE-SchemaIso (Cognitive Prototype-Gated Schema Isolation, Task-ID-Free)...", flush=True)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    snce_iso = SNCESchemaIsoLM(vocab_size=50304, d_model=512, num_layers=8, num_heads=8).to(device)
    train_epochs_custom(snce_iso, wt_train, device, epochs=3, bs=32, lr=6e-4, aux_coef=0.01, force_bank=1)
    wt_b2 = eval_chunks_ppl(snce_iso, wt_test, device)
    ts_b2 = eval_chunks_ppl(snce_iso, ts_val, device)
    print(f"  Phase 1 (WT2, Bank 1): WT2 PPL={wt_b2:.2f} | TS Zero-Shot PPL={ts_b2:.2f}", flush=True)

    # Record Phase 1 & Phase 2 normalized prototypes (zero data replay!)
    snce_iso.record_domain_prototypes(wt_train, device, slot=1)
    snce_iso.record_domain_prototypes(ts_train, device, slot=2)
    tr_p2 = snce_iso.freeze_for_phase2()
    print(f"  Frozen Phase 1 backbone + Bank 1; Unlocked Bank 2 ({tr_p2/1e6:.2f}M trainable, aux_loss=0.0)", flush=True)

    # Train ONLY Bank 2 on TinyStories (zero replay, aux_loss OFF)
    train_epochs_custom(snce_iso, ts_train, device, epochs=3, bs=32, lr=1e-3, aux_coef=0.0, force_bank=2)

    # Evaluate STRICTLY TASK-ID-FREE (force_bank=None, causal prototype routing!)
    wt_a2 = eval_chunks_ppl(snce_iso, wt_test, device)
    ts_a2 = eval_chunks_ppl(snce_iso, ts_val, device)
    routing_stats = eval_routing_accuracy(snce_iso, wt_test, ts_val, device)
    drift2 = round(wt_a2 - wt_b2, 2)
    ratio2 = round(wt_a2 / max(1e-6, wt_b2), 2)
    print(f"  Phase 2 (TS, Task-ID-Free Inference): TS Val PPL={ts_a2:.2f} | WT2 Post-Shift PPL={wt_a2:.2f} (drift={drift2:+.2f}, {ratio2}x)", flush=True)
    print(f"  Task-ID-Free Causal Routing Stats: {routing_stats}", flush=True)

    results["snce_schema_iso"] = {
        "trainable_phase2_params_m": round(tr_p2 / 1e6, 2),
        "wt2_ppl_before_shift": wt_b2,
        "ts_ppl_before_shift": ts_b2,
        "ts_ppl_after_shift": ts_a2,
        "wt2_ppl_after_shift": wt_a2,
        "wt2_forgetting_drift": drift2,
        "wt2_forgetting_ratio": ratio2,
        "task_id_free_routing": routing_stats,
    }

    out = {
        "runtime_seconds": round(time.time() - t_all, 1),
        "schema_iso_ablation": results,
    }
    out_path = Path(f"{_SNCE_ROOT}/snce_1b_chat/snce_schema_iso_results.json")
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {out_path} in {out['runtime_seconds']}s", flush=True)


if __name__ == "__main__":
    main()

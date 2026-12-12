"""SNCE-SchemaIso v3: Frozen Layer-0 Invariant Fisher Cognitive Gate (Zero-Replay, Strictly Causal, Task-ID-Free).

Key Architectural Insight:
  Computing per-layer gates on deeper layers suffers from cascading representation shift once
  Layer 0 switches to Bank 2. Computing a SINGLE Diagonal-Whitened Fisher gate on the
  100% FROZEN Layer-0 representation (emb + frozen Layer-0 Matrix-FHRR mixer) is strictly
  invariant to Phase 2 training, 8x cheaper, strictly causal (O(1) running mean), and
  broadcasts cleanly to all L layers.
"""

from __future__ import annotations
import os as _os
_SNCE_ROOT = _os.environ.get("SNCE_WORK_DIR", ".")

import json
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

from train_snce_matrix_chat import MatrixFHRRMixer, RMSNorm
from run_eval_and_ablation import eval_chunks_ppl, make_chunks
from run_schema_iso_ablation import train_epochs_custom


class GatedDualSchemaBank(nn.Module):
    def __init__(self, d_model: int, num_schemas_per_bank: int = 4, top_k: int = 2, rank: int = 256, shared_rank: int = 256):
        super().__init__()
        self.num_schemas = num_schemas_per_bank
        self.top_k = top_k
        self.shared_u = nn.Linear(d_model, shared_rank, bias=False)
        self.shared_v = nn.Linear(shared_rank, d_model, bias=False)

        self.router1 = nn.Linear(d_model, num_schemas_per_bank, bias=False)
        self.U1 = nn.Parameter(torch.randn(num_schemas_per_bank, d_model, rank) * 0.02)
        self.V1 = nn.Parameter(torch.randn(num_schemas_per_bank, rank, d_model) * 0.02)

        self.router2 = nn.Linear(d_model, num_schemas_per_bank, bias=False)
        self.U2 = nn.Parameter(torch.randn(num_schemas_per_bank, d_model, rank) * 0.02)
        self.V2 = nn.Parameter(torch.randn(num_schemas_per_bank, rank, d_model) * 0.02)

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

    def forward(self, x: torch.Tensor, g2: Optional[torch.Tensor] = None, force_bank: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        B, L, D = x.shape
        flat = x.reshape(B * L, D)
        shared_out = self.shared_v(F.silu(self.shared_u(flat)))

        if force_bank == 2:
            b2_out, _ = self._run_bank(flat, self.router2, self.U2, self.V2)
            return (shared_out + b2_out).view(B, L, D), torch.zeros((), device=x.device, dtype=torch.float32)

        if force_bank == 1 or g2 is None:
            b1_out, aux = self._run_bank(flat, self.router1, self.U1, self.V1)
            return (shared_out + b1_out).view(B, L, D), aux

        g2_flat = g2.to(x.dtype).reshape(B * L, 1)
        b1_out, _ = self._run_bank(flat, self.router1, self.U1, self.V1)
        b2_out, _ = self._run_bank(flat, self.router2, self.U2, self.V2)
        blended = (1.0 - g2_flat) * b1_out + g2_flat * b2_out
        return (shared_out + blended).view(B, L, D), torch.zeros((), device=x.device, dtype=torch.float32)


class SNCESchemaIsoV3LM(nn.Module):
    def __init__(self, vocab_size: int = 50304, d_model: int = 512, num_layers: int = 8, num_heads: int = 8, tau: float = 5.0):
        super().__init__()
        self.d_model = d_model
        self.tau = tau
        self.emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([
            nn.ModuleDict({
                "norm1": RMSNorm(d_model),
                "mixer": MatrixFHRRMixer(d_model, num_heads=num_heads),
                "norm2": RMSNorm(d_model),
                "schemas": GatedDualSchemaBank(d_model, num_schemas_per_bank=4, top_k=2, rank=256, shared_rank=256),
            })
            for _ in range(num_layers)
        ])
        self.norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.emb.weight

        # Single Frozen Layer-0 Invariant Fisher Prototype Gate (2 KB total, zero data replay!)
        self.register_buffer("mu1", torch.zeros(d_model))
        self.register_buffer("var1", torch.ones(d_model))
        self.register_buffer("mu2", torch.zeros(d_model))
        self.register_buffer("var2", torch.ones(d_model))
        self.register_buffer("fisher_w", torch.zeros(d_model))
        self.register_buffer("fisher_b", torch.zeros(()))
        self.register_buffer("fisher_margin", torch.ones(()))
        self.register_buffer("phase2_enabled", torch.tensor(False, dtype=torch.bool))
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def _compute_invariant_gate(self, h0_norm: torch.Tensor) -> torch.Tensor:
        # h0_norm is from 100% FROZEN emb + Layer-0 mixer -> strictly invariant to Phase 2 training!
        L = h0_norm.size(1)
        hf = h0_norm.float()
        denom = torch.arange(1, L + 1, device=h0_norm.device, dtype=torch.float32).view(1, L, 1)
        causal_mean = torch.cumsum(hf, dim=1) / denom
        z = (torch.einsum("bld,d->bl", causal_mean, self.fisher_w.float()) + self.fisher_b.float()) / self.fisher_margin.float()
        return torch.sigmoid(self.tau * z)

    def forward(self, x: torch.Tensor, force_bank: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.emb(x)
        tot_aux = torch.zeros((), device=x.device, dtype=torch.float32)
        g2: Optional[torch.Tensor] = None

        for li, blk in enumerate(self.blocks):
            h = h + blk["mixer"](blk["norm1"](h))
            hn = blk["norm2"](h)
            if li == 0 and bool(self.phase2_enabled.item()) and force_bank is None:
                g2 = self._compute_invariant_gate(hn)
            s_out, aux = blk["schemas"](hn, g2=g2, force_bank=force_bank)
            h = h + s_out
            tot_aux = tot_aux + aux
        return self.lm_head(self.norm(h)), tot_aux / len(self.blocks)

    @torch.no_grad()
    def record_layer0_stats(self, chunks: torch.Tensor, device: torch.device, slot: int, max_batches: int = 60, bs: int = 32) -> None:
        self.eval()
        s1 = torch.zeros(self.d_model, device=device, dtype=torch.float64)
        s2 = torch.zeros(self.d_model, device=device, dtype=torch.float64)
        cnt = 0
        blk0 = self.blocks[0]
        for bi in range(min(max_batches, len(chunks) // bs)):
            b = chunks[bi * bs : (bi + 1) * bs].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = self.emb(b[:, :-1])
                h = h + blk0["mixer"](blk0["norm1"](h))
                hn = blk0["norm2"](h).float().double()
            s1 += hn.sum(dim=(0, 1))
            s2 += (hn * hn).sum(dim=(0, 1))
            cnt += b[:, :-1].numel()
        mean = (s1 / max(1, cnt)).float()
        var = ((s2 / max(1, cnt)) - mean.double().pow(2)).clamp(min=1e-4).float()
        if slot == 1:
            self.mu1.copy_(mean)
            self.var1.copy_(var)
        else:
            self.mu2.copy_(mean)
            self.var2.copy_(var)

    def freeze_and_activate_phase2(self) -> int:
        pooled_var = 0.5 * (self.var1 + self.var2) + 1e-3
        diff = self.mu2 - self.mu1
        w = diff / pooled_var
        b = -0.5 * torch.dot(w, self.mu1 + self.mu2)
        margin = (0.5 * torch.dot(w, diff)).clamp(min=1e-4)
        self.fisher_w.copy_(w)
        self.fisher_b.copy_(b)
        self.fisher_margin.copy_(margin)
        self.phase2_enabled.fill_(True)

        for p in self.parameters():
            p.requires_grad = False
        trainable = 0
        for blk in self.blocks:
            sb = blk["schemas"]
            for p in [sb.router2.weight, sb.U2, sb.V2]:
                p.requires_grad = True
                trainable += p.numel()
        return trainable


@torch.no_grad()
def eval_invariant_routing(model: SNCESchemaIsoV3LM, wt_chunks: torch.Tensor, ts_chunks: torch.Tensor, device: torch.device) -> Dict[str, Dict[str, float]]:
    model.eval()
    stats = {}
    blk0 = model.blocks[0]
    for name, chunks, expect_bank2 in [("wt2_test", wt_chunks[:32], False), ("ts_val", ts_chunks[:32], True)]:
        b = chunks.to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = model.emb(b[:, :-1])
            h = h + blk0["mixer"](blk0["norm1"](h))
            hn = blk0["norm2"](h)
            g2 = model._compute_invariant_gate(hn)
        avg_g2 = float(g2.mean().item())
        acc = avg_g2 if expect_bank2 else (1.0 - avg_g2)
        stats[name] = {"avg_bank2_gate": round(avg_g2, 4), "correct_bank_routing_pct": round(100.0 * acc, 2)}
    return stats


def main() -> None:
    device = torch.device("cuda")
    pack_dir = Path(f"{_SNCE_ROOT}/eval_ablation_pack")
    tok = AutoTokenizer.from_pretrained(f"{_SNCE_ROOT}/snce_1b_chat/tokenizer")
    seq_len = 256
    t0 = time.time()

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

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    model = SNCESchemaIsoV3LM(vocab_size=50304, d_model=512, num_layers=8, num_heads=8, tau=5.0).to(device)

    print(">>> Phase 1: Training SNCE-SchemaIso v3 (Bank 1) on WikiText-2...", flush=True)
    train_epochs_custom(model, wt_train, device, epochs=3, bs=32, lr=6e-4, aux_coef=0.01, force_bank=1)
    wt_before = eval_chunks_ppl(model, wt_test, device)
    ts_before = eval_chunks_ppl(model, ts_val, device)
    print(f"  Phase 1 (WT2): WT2 Test PPL={wt_before:.2f} | TS Zero-Shot PPL={ts_before:.2f}", flush=True)

    model.record_layer0_stats(wt_train, device, slot=1)
    model.record_layer0_stats(ts_train, device, slot=2)
    tr_p = model.freeze_and_activate_phase2()
    print(f"  Recorded Frozen Layer-0 Fisher Gate; Unlocked Bank 2 ({tr_p/1e6:.2f}M trainable)", flush=True)

    print(">>> Phase 2: Zero-Replay Adaptation of Bank 2 on TinyStories (aux_loss=0.0)...", flush=True)
    train_epochs_custom(model, ts_train, device, epochs=3, bs=32, lr=1e-3, aux_coef=0.0, force_bank=2)

    sweep = {}
    for tau in [5.0, 8.0]:
        model.tau = tau
        wt_after = eval_chunks_ppl(model, wt_test, device)
        ts_after = eval_chunks_ppl(model, ts_val, device)
        rstats = eval_invariant_routing(model, wt_test, ts_val, device)
        drift = round(wt_after - wt_before, 2)
        ratio = round(wt_after / max(1e-6, wt_before), 3)
        print(f"  [tau={tau}] TS Val PPL={ts_after:.2f} | WT2 Post-Shift PPL={wt_after:.2f} (drift={drift:+.2f}, {ratio}x) | Routing={rstats}", flush=True)
        sweep[f"tau_{int(tau)}"] = {
            "ts_ppl_after_shift": ts_after,
            "wt2_ppl_after_shift": wt_after,
            "wt2_forgetting_drift": drift,
            "wt2_forgetting_ratio": ratio,
            "task_id_free_routing": rstats,
        }

    out = {
        "runtime_seconds": round(time.time() - t0, 1),
        "trainable_phase2_params_m": round(tr_p / 1e6, 2),
        "wt2_ppl_before_shift": wt_before,
        "ts_ppl_before_shift": ts_before,
        "invariant_layer0_fisher_results": sweep,
    }
    out_path = Path(f"{_SNCE_ROOT}/snce_1b_chat/snce_schema_iso_v3_results.json")
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {out_path} in {out['runtime_seconds']}s", flush=True)


if __name__ == "__main__":
    main()

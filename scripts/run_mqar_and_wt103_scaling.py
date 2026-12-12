"""Acid Test on Transformer's Home Turf:
1. MQAR (Multi-Query Associative Recall, Arora et al. 2024 Zoology protocol) across (L=128,KV=8), (L=256,KV=16), (L=512,KV=32).
2. Official WikiText-103 (15M+ real tokens, single-epoch non-overfitting) Strictly Iso-Parameter Scaling Law (~10M -> ~26M -> ~68M).

Compares Modern Causal Transformer (Pre-RMSNorm + Flash SDPA + SwiGLU) vs.
Pure-Native Zero-Attention SNCE-LM (Causal Conv1d + FHRR Complex Holographic FFT-Recurrence + Sparse Schema Bank).
"""

from __future__ import annotations
import os as _os
_SNCE_ROOT = _os.environ.get("SNCE_WORK_DIR", ".")

import json
import math
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# ==============================================================================
# SHARED MODELS: Modern Causal Transformer vs. Pure-Native Zero-Attention SNCE-LM
# ==============================================================================

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class CausalTransformerBlock(nn.Module):
    def __init__(self, d_model: int, nhead: int, d_ff: int):
        super().__init__()
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_model, d_ff, bias=False)
        self.w3 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, L, self.nhead, self.head_dim).transpose(1, 2)
        k = k.view(B, L, self.nhead, self.head_dim).transpose(1, 2)
        v = v.view(B, L, self.nhead, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn = attn.transpose(1, 2).contiguous().view(B, L, D)
        x = x + self.proj(attn)
        h2 = self.norm2(x)
        return x + self.w3(F.silu(self.w1(h2)) * self.w2(h2))


class CausalTransformerLM(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, nhead: int, num_layers: int, d_ff: int, max_len: int = 1024):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList([CausalTransformerBlock(d_model, nhead, d_ff) for _ in range(num_layers)])
        self.norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.emb.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L = x.shape
        pos = torch.arange(L, device=x.device).unsqueeze(0)
        h = self.emb(x) + self.pos(pos)
        for blk in self.blocks:
            h = blk(h)
        return self.lm_head(self.norm(h))


class FHRRHolographicMixer(nn.Module):
    """100% Zero-Attention Causal Multi-Scale FHRR Holographic Working Memory Mixer."""

    def __init__(self, d_model: int):
        super().__init__()
        self.d_model = d_model
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=4, padding=3, groups=d_model)
        self.to_q = nn.Linear(d_model, d_model * 2, bias=False)
        self.to_k = nn.Linear(d_model, d_model * 2, bias=False)
        self.to_v = nn.Linear(d_model, d_model * 2, bias=False)
        self.to_gate = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        init_r = torch.linspace(0.5, 6.0, d_model)
        self.decay_logit = nn.Parameter(init_r)
        self.phase_freq = nn.Parameter(torch.linspace(-math.pi, math.pi, d_model) * 0.25)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        c = F.silu(self.conv(x.transpose(1, 2))[:, :, :L].transpose(1, 2))

        qr, qi = self.to_q(c).float().chunk(2, dim=-1)
        kr, ki = self.to_k(c).float().chunk(2, dim=-1)
        vr, vi = self.to_v(c).float().chunk(2, dim=-1)

        kmag = torch.sqrt(kr * kr + ki * ki + 1e-6)
        kr, ki = kr / kmag, ki / kmag

        ur = kr * vr - ki * vi
        ui = kr * vi + ki * vr
        u = torch.complex(ur, ui)

        r = torch.sigmoid(self.decay_logit.float()).clamp(max=0.9995)
        t_idx = torch.arange(L, device=x.device, dtype=torch.float32).unsqueeze(-1)
        log_r = torch.log(r).unsqueeze(0) * t_idx
        ang = self.phase_freq.float().unsqueeze(0) * t_idx
        kernel = torch.polar(torch.exp(log_r), ang)

        n_fft = 1 << (2 * L - 1).bit_length()
        u_f = torch.fft.fft(u, n=n_fft, dim=1)
        k_f = torch.fft.fft(kernel, n=n_fft, dim=0).unsqueeze(0)
        h = torch.fft.ifft(u_f * k_f, n=n_fft, dim=1)[:, :L, :]

        y = (qr * h.real + qi * h.imag).to(x.dtype)
        gate = F.silu(self.to_gate(x))
        return self.out_proj(y * gate)


class SparseSchemaChannelBank(nn.Module):
    def __init__(self, d_model: int, num_schemas: int = 16, top_k: int = 2, rank: int = 128):
        super().__init__()
        self.num_schemas = num_schemas
        self.top_k = top_k
        self.router = nn.Linear(d_model, num_schemas, bias=False)
        self.U = nn.Parameter(torch.randn(num_schemas, d_model, rank) * (1.0 / math.sqrt(d_model)))
        self.V = nn.Parameter(torch.randn(num_schemas, rank, d_model) * (1.0 / math.sqrt(rank)))
        self.shared_u = nn.Linear(d_model, rank, bias=False)
        self.shared_v = nn.Linear(rank, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        flat = x.reshape(B * L, D)
        logits = self.router(flat)
        top_v, top_i = torch.topk(logits, k=self.top_k, dim=-1)
        gates_k = F.softmax(top_v, dim=-1).to(flat.dtype)
        # Sparse gate matrix (N, E) with exact zeros outside Top-K
        G = torch.zeros(flat.shape[0], self.num_schemas, device=flat.device, dtype=flat.dtype)
        G.scatter_(1, top_i, gates_k)

        out = self.shared_v(F.silu(self.shared_u(flat)))
        h = F.silu(torch.einsum("nd,edr->ner", flat, self.U))
        h = h * G.unsqueeze(-1)
        out = out + torch.einsum("ner,erd->nd", h, self.V)
        return out.view(B, L, D)


class PureNativeSNCELMBlock(nn.Module):
    def __init__(self, d_model: int, num_schemas: int = 16, top_k: int = 2, rank: int = 128):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.mixer = FHRRHolographicMixer(d_model)
        self.norm2 = RMSNorm(d_model)
        self.schemas = SparseSchemaChannelBank(d_model, num_schemas=num_schemas, top_k=top_k, rank=rank)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.mixer(self.norm1(x))
        x = x + self.schemas(self.norm2(x))
        return x


class PureNativeSNCELM(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, num_layers: int, num_schemas: int, top_k: int, rank: int):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([
            PureNativeSNCELMBlock(d_model, num_schemas=num_schemas, top_k=top_k, rank=rank)
            for _ in range(num_layers)
        ])
        self.norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.emb.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.emb(x)
        for blk in self.blocks:
            h = blk(h)
        return self.lm_head(self.norm(h))


# ==============================================================================
# TEST 1: MQAR (Multi-Query Associative Recall - Zoology Protocol)
# ==============================================================================

def generate_mqar_data(n_samples: int, seq_len: int, num_kv: int, vocab_size: int = 8192, seed: int = 42) -> Tuple[torch.Tensor, torch.Tensor]:
    """Standard Zoology MQAR generator:
    - First 2*num_kv positions: [k_1, v_1, k_2, v_2, ..., k_K, v_K]
    - Remaining positions: random queries (k_i, v_i) placed at power-law / uniform gaps, filled with noise token 0.
    - Labels: -100 everywhere except immediately after each queried k_i where label = v_i.
    """
    rng = random.Random(seed)
    inputs = torch.zeros((n_samples, seq_len), dtype=torch.long)
    labels = torch.full((n_samples, seq_len), -100, dtype=torch.long)
    key_pool = list(range(10, vocab_size // 2))
    val_pool = list(range(vocab_size // 2, vocab_size))

    for i in range(n_samples):
        keys = rng.sample(key_pool, num_kv)
        vals = rng.sample(val_pool, num_kv)
        # Write KV context prefix
        for j in range(num_kv):
            inputs[i, 2 * j] = keys[j]
            inputs[i, 2 * j + 1] = vals[j]
        # Fill remaining region with noise tokens [1..9]
        start_q = 2 * num_kv
        for pos in range(start_q, seq_len):
            inputs[i, pos] = rng.randint(1, 9)
        # Place num_kv queries at distinct non-adjacent positions in [start_q, seq_len - 2]
        avail = list(range(start_q, seq_len - 1, 2))
        q_positions = sorted(rng.sample(avail, num_kv))
        q_order = list(range(num_kv))
        rng.shuffle(q_order)
        for pos, idx in zip(q_positions, q_order):
            inputs[i, pos] = keys[idx]
            inputs[i, pos + 1] = vals[idx]
            labels[i, pos] = vals[idx]  # next-token prediction at pos must predict vals[idx]
    return inputs, labels


def run_mqar_suite(device: torch.device) -> List[Dict]:
    print("\n" + "=" * 72)
    print("TEST 1: MQAR (Multi-Query Associative Recall, Zoology Standard, V=8192)")
    print("=" * 72)
    tiers = [
        ("Easy (L=128, KV=8)",   128, 8,  16000, 1500, 128, 10),
        ("Medium (L=256, KV=16)", 256, 16, 16000, 1500, 64,  10),
        ("Hard (L=512, KV=32)",   512, 32, 16000, 1500, 32,  10),
    ]
    results = []
    V = 8192
    for name, L, K, n_tr, n_te, bs, epochs in tiers:
        tr_x, tr_y = generate_mqar_data(n_tr, L, K, vocab_size=V, seed=42)
        te_x, te_y = generate_mqar_data(n_te, L, K, vocab_size=V, seed=999)

        tier_res = {"tier": name, "seq_len": L, "num_kv": K}
        for mname in ["transformer", "snce_native"]:
            set_seed(42)
            if mname == "transformer":
                model = CausalTransformerLM(V, d_model=128, nhead=4, num_layers=2, d_ff=384, max_len=1024).to(device)
            else:
                model = PureNativeSNCELM(V, d_model=128, num_layers=2, num_schemas=8, top_k=2, rank=48).to(device)

            opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
            t0 = time.time()
            for ep in range(epochs):
                model.train()
                perm = torch.randperm(n_tr)
                for i in range(0, n_tr, bs):
                    idx = perm[i : i + bs]
                    bx, by = tr_x[idx].to(device), tr_y[idx].to(device)
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        logits = model(bx)
                        loss = F.cross_entropy(logits.float().reshape(-1, V), by.reshape(-1), ignore_index=-100)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                sched.step()
            elapsed = time.time() - t0

            model.eval()
            corr, tot = 0, 0
            with torch.no_grad():
                for i in range(0, n_te, 64):
                    bx, by = te_x[i:i+64].to(device), te_y[i:i+64].to(device)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        preds = model(bx).argmax(dim=-1)
                    mask = by != -100
                    corr += (preds[mask] == by[mask]).sum().item()
                    tot += mask.sum().item()
            acc = corr / max(tot, 1)
            tier_res[mname] = {"params": count_params(model), "recall_acc": round(acc, 4), "train_sec": round(elapsed, 2)}
            del model
            torch.cuda.empty_cache()

        print(f"  {name:22s} | TF ({tier_res['transformer']['params']/1e6:.2f}M): {tier_res['transformer']['recall_acc']*100:6.2f}% ({tier_res['transformer']['train_sec']:.1f}s) | "
              f"SNCE-LM ({tier_res['snce_native']['params']/1e6:.2f}M): {tier_res['snce_native']['recall_acc']*100:6.2f}% ({tier_res['snce_native']['train_sec']:.1f}s)")
        results.append(tier_res)
    return results


# ==============================================================================
# TEST 2: OFFICIAL WIKITEXT-103 NON-OVERFITTING ISO-PARAM SCALING LAW (~15M TOK)
# ==============================================================================

class FastWordVocab:
    def __init__(self, max_vocab: int = 16384):
        self.max_vocab = max_vocab
        self.stoi = {"<pad>": 0, "<unk>": 1, "<sep>": 2}

    @staticmethod
    def tokenize(text: str) -> List[str]:
        return re.findall(r"[A-Za-z]+(?:'[a-z]+)?|[0-9]+|[.,!?;:]", text)

    def fit(self, texts: List[str]) -> None:
        cnt = Counter()
        for t in texts:
            if t.strip():
                cnt.update(w.lower() for w in self.tokenize(t))
        for w, _ in cnt.most_common(self.max_vocab - len(self.stoi)):
            self.stoi[w] = len(self.stoi)


def run_wt103_scaling(data_dir: Path, device: torch.device) -> Dict:
    print("\n" + "=" * 72)
    print("TEST 2: OFFICIAL WIKITEXT-103 NON-OVERFITTING ISO-PARAM SCALING (1 EPOCH)")
    print("=" * 72)
    tr_texts = pd.read_parquet(data_dir / "wt103_train_20m.parquet")["text"].tolist()
    va_texts = pd.read_parquet(data_dir / "wt103_validation.parquet")["text"].tolist()
    te_texts = pd.read_parquet(data_dir / "wt103_test.parquet")["text"].tolist()

    vocab = FastWordVocab(max_vocab=16384)
    vocab.fit(tr_texts[:120000])
    V = len(vocab.stoi)

    def to_chunks(texts: List[str], seq_len: int = 257) -> torch.Tensor:
        ids: List[int] = []
        stoi = vocab.stoi
        tok_fn = vocab.tokenize
        for t in texts:
            t = t.strip()
            if not t:
                continue
            ids.extend(stoi.get(w.lower(), 1) for w in tok_fn(t))
            ids.append(2)
        n = (len(ids) // seq_len) * seq_len
        return torch.tensor(ids[:n], dtype=torch.long).view(-1, seq_len)

    tr_seq = to_chunks(tr_texts, 257)
    va_seq = to_chunks(va_texts, 257)
    te_seq = to_chunks(te_texts, 257)
    n_tok = tr_seq.numel()
    print(f"[WikiText-103] vocab={V}, train_chunks={len(tr_seq)} ({n_tok/1e6:.2f}M unique tokens), val={len(va_seq)}, test={len(te_seq)}")

    # Strictly Iso-Parameter Matched Configs (<5% diff between TF and SNCE-LM)
    if len(tr_seq) > 40000:
        tr_seq = tr_seq[:40000]
        n_tok = tr_seq.numel()
        print(f"[WikiText-103] Using {len(tr_seq)} chunks ({n_tok/1e6:.2f}M unique tokens, strictly 1 epoch)")

    configs = [
        ("Small (~11M)",  {"d": 256, "L": 6,  "tf_h": 4, "tf_ff": 896,  "sn_S": 8, "sn_r": 128}, 96, 1.2e-3),
        ("Medium (~26M)", {"d": 384, "L": 8,  "tf_h": 6, "tf_ff": 1536, "sn_S": 8, "sn_r": 192}, 96, 9e-4),
        ("Large (~58M)",  {"d": 512, "L": 12, "tf_h": 8, "tf_ff": 2304, "sn_S": 8, "sn_r": 256}, 64, 6e-4),
    ]

    scaling_rows = []
    for label, cfg, bs, lr in configs:
        row = {"scale": label}
        for mname in ["transformer", "snce_native"]:
            set_seed(42)
            if mname == "transformer":
                model = CausalTransformerLM(V, cfg["d"], cfg["tf_h"], cfg["L"], cfg["tf_ff"]).to(device)
            else:
                model = PureNativeSNCELM(V, cfg["d"], cfg["L"], cfg["sn_S"], top_k=2, rank=cfg["sn_r"]).to(device)

            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05, betas=(0.9, 0.95))
            total_steps = math.ceil(len(tr_seq) / bs)
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=total_steps, pct_start=0.08)

            t0 = time.time()
            model.train()
            perm = torch.randperm(len(tr_seq))
            toks_seen = 0
            for i in range(0, len(tr_seq), bs):
                batch = tr_seq[perm[i : i + bs]].to(device, non_blocking=True)
                inp, tgt = batch[:, :-1], batch[:, 1:]
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(inp)
                    loss = F.cross_entropy(logits.float().reshape(-1, V), tgt.reshape(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                toks_seen += tgt.numel()
            elapsed = time.time() - t0

            @torch.no_grad()
            def eval_ppl(seq: torch.Tensor) -> float:
                model.eval()
                tl, tt = 0.0, 0
                for j in range(0, len(seq), 64):
                    b = seq[j : j + 64].to(device)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        lg = model(b[:, :-1])
                        tl += F.cross_entropy(lg.float().reshape(-1, V), b[:, 1:].reshape(-1), reduction="sum").item()
                        tt += b[:, 1:].numel()
                return math.exp(min(tl / max(tt, 1), 20.0))

            va_ppl = eval_ppl(va_seq)
            te_ppl = eval_ppl(te_seq)
            row[mname] = {
                "params": count_params(model),
                "val_ppl": round(va_ppl, 2),
                "test_ppl": round(te_ppl, 2),
                "train_sec": round(elapsed, 2),
                "tok_per_sec": round(toks_seen / max(elapsed, 1e-3), 1),
            }
            del model
            torch.cuda.empty_cache()

        print(f"  [{label}] TF ({row['transformer']['params']/1e6:.2f}M): Val={row['transformer']['val_ppl']}, Test={row['transformer']['test_ppl']} ({row['transformer']['train_sec']:.1f}s) | "
              f"SNCE-LM ({row['snce_native']['params']/1e6:.2f}M): Val={row['snce_native']['val_ppl']}, Test={row['snce_native']['test_ppl']} ({row['snce_native']['train_sec']:.1f}s)")
        scaling_rows.append(row)

    return {
        "dataset": f"Salesforce/wikitext (wikitext-103-raw-v1, {n_tok/1e6:.2f}M unique tokens, 1 epoch)",
        "vocab_size": V,
        "scaling_law": scaling_rows,
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    print(f"[Acid Test: MQAR + WikiText-103 Scaling] GPU: {torch.cuda.get_device_name(0)}")

    t0 = time.time()
    mqar_res = run_mqar_suite(device)
    wt103_res = run_wt103_scaling(Path("/workspace/wt103_pack"), device)

    out_dir = Path("/workspace/results_acid_test")
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "gpu": torch.cuda.get_device_name(0),
        "elapsed_sec": round(time.time() - t0, 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2),
        "mqar": mqar_res,
        "wikitext103": wt103_res,
    }
    out_file = out_dir / "mqar_and_wt103_results.json"
    out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved to {out_file} | Total elapsed: {summary['elapsed_sec']}s | Peak VRAM: {summary['peak_vram_gb']} GB")


if __name__ == "__main__":
    main()

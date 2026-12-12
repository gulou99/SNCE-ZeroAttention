"""Production Pretraining + Chat SFT for Pure-Native Zero-Attention SNCE-Matrix-Chat (~674M Total / ~307M Active).

Architecture (100% Zero Self-Attention, O(1) Inference State):
  - 20 Layers, d_model=1280, H=10 heads (head_dim=128 -> 128x128 2D Matrix-FHRR delta-erasure memory per head)
  - Causal Depthwise Conv1d (k=4) + Exact Chunkwise WY Parallel Scan (C=32)
  - Batched Top-K Sparse Schema Channel Bank (16 schemas, Top-2 active, rank=512, shared_rank=512 + load-balancing loss)
  - True O(1) Recurrent Step Generation (ZERO KV Cache)

Two-Stage Pipeline (Resumable & Crash-Proof):
  - Stage 1: Streaming Pretraining on HuggingFaceFW/fineweb-edu (sample-10BT), target 10B tokens
  - Stage 2: Multi-Turn Chat SFT on HuggingFaceTB/smol-smoltalk (loss masked to assistant turns) + Live Chat Eval
"""

from __future__ import annotations
import os as _os
_SNCE_ROOT = _os.environ.get("SNCE_WORK_DIR", ".")

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import subprocess
import pyarrow.parquet as pq
from transformers import AutoTokenizer


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def chunked_delta_fhrr(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 32,
) -> torch.Tensor:
    """Exact Chunkwise Parallel WY Delta-Rule for 2D Matrix-FHRR."""
    B, H, L, D = q.shape
    pad_len = (chunk_size - (L % chunk_size)) % chunk_size
    if pad_len > 0:
        q = F.pad(q, (0, 0, 0, pad_len))
        k = F.pad(k, (0, 0, 0, pad_len))
        v = F.pad(v, (0, 0, 0, pad_len))
        alpha = F.pad(alpha, (0, pad_len), value=1.0)
        beta = F.pad(beta, (0, pad_len), value=0.0)

    L_pad = q.shape[2]
    num_chunks = L_pad // chunk_size
    C = chunk_size

    q_c = q.view(B, H, num_chunks, C, D)
    k_c = k.view(B, H, num_chunks, C, D)
    v_c = v.view(B, H, num_chunks, C, D)
    a_c = alpha.view(B, H, num_chunks, C)
    b_c = beta.view(B, H, num_chunks, C)

    log_a = torch.log(a_c.clamp(min=1e-5))
    g = torch.cumsum(log_a, dim=-1)
    tril_mask = torch.tril(torch.ones(C, C, device=q.device, dtype=torch.bool))
    strict_tril = torch.tril(torch.ones(C, C, device=q.device, dtype=torch.bool), diagonal=-1)
    decay_mat = torch.exp((g.unsqueeze(-1) - g.unsqueeze(-2)).clamp(max=0.0)).masked_fill(~tril_mask, 0.0)

    k_b = k_c * b_c.unsqueeze(-1)
    v_b = v_c * b_c.unsqueeze(-1)

    kk = torch.matmul(k_b, k_c.transpose(-1, -2))
    A = (kk * decay_mat).masked_fill(~strict_tril, 0.0)

    # Exact TensorCore doubling for C=32 or C=64: (I + A)^{-1}
    eye_C = torch.eye(C, device=q.device, dtype=q.dtype).view(1, 1, 1, C, C)
    X = -A
    X2 = torch.matmul(X, X)
    X4 = torch.matmul(X2, X2)
    X8 = torch.matmul(X4, X4)
    X16 = torch.matmul(X8, X8)
    T = torch.matmul(torch.matmul(torch.matmul(torch.matmul(eye_C + X, eye_C + X2), eye_C + X4), eye_C + X8), eye_C + X16)
    if C > 32:
        X32 = torch.matmul(X16, X16)
        T = torch.matmul(T, eye_C + X32)

    U_c = torch.matmul(T, v_b)
    Wg_c = torch.matmul(T, k_b * torch.exp(g).unsqueeze(-1))
    q_k = torch.matmul(q_c, k_c.transpose(-1, -2)) * decay_mat

    S = torch.zeros(B, H, D, D, device=q.device, dtype=q.dtype)
    out_chunks = []

    for c_idx in range(num_chunks):
        q_i = q_c[:, :, c_idx]
        k_i = k_c[:, :, c_idx]
        u_raw = U_c[:, :, c_idx]
        wg_i = Wg_c[:, :, c_idx]
        exp_g_i = torch.exp(g[:, :, c_idx]).unsqueeze(-1)

        u_i = u_raw - torch.matmul(wg_i, S.transpose(-1, -2))
        y_prior = exp_g_i * torch.matmul(q_i, S.transpose(-1, -2))
        y_local = torch.matmul(q_k[:, :, c_idx], u_i)
        out_chunks.append(y_prior + y_local)

        g_last = g[:, :, c_idx, -1:]
        decay_to_end = torch.exp((g_last - g[:, :, c_idx]).clamp(max=0.0)).unsqueeze(-1)
        S = torch.exp(g_last).unsqueeze(-1) * S + torch.matmul((u_i * decay_to_end).transpose(-1, -2), k_i)

    return torch.cat(out_chunks, dim=2)[:, :, :L, :]


class MatrixFHRRMixer(nn.Module):
    def __init__(self, d_model: int, num_heads: int = 10):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.conv = nn.Conv1d(d_model, d_model, kernel_size=4, padding=3, groups=d_model)
        self.to_q = nn.Linear(d_model, d_model, bias=False)
        self.to_k = nn.Linear(d_model, d_model, bias=False)
        self.to_v = nn.Linear(d_model, d_model, bias=False)
        self.to_alpha = nn.Linear(d_model, num_heads, bias=True)
        self.to_beta = nn.Linear(d_model, num_heads, bias=True)
        self.to_gate = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_norm = RMSNorm(self.head_dim)
        self.head_norm = RMSNorm(self.head_dim)

        nn.init.constant_(self.to_alpha.bias, 3.5)
        nn.init.constant_(self.to_beta.bias, -0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        c = F.silu(self.conv(x.transpose(1, 2))[:, :, :L].transpose(1, 2))

        H, dh = self.num_heads, self.head_dim
        q = F.normalize(self.to_q(c).view(B, L, H, dh).transpose(1, 2).float(), p=2, dim=-1)
        k = F.normalize(self.to_k(c).view(B, L, H, dh).transpose(1, 2).float(), p=2, dim=-1)
        v = self.v_norm(self.to_v(c).view(B, L, H, dh)).transpose(1, 2).float()

        alpha = torch.sigmoid(self.to_alpha(c).transpose(1, 2).float()).clamp(min=0.05, max=0.999)
        beta = 0.5 * torch.sigmoid(self.to_beta(c).transpose(1, 2).float())

        y = chunked_delta_fhrr(q, k, v, alpha, beta, chunk_size=32)
        y = self.head_norm(y.to(x.dtype)).transpose(1, 2).contiguous().view(B, L, D)
        gate = F.silu(self.to_gate(x))
        return self.out_proj(y * gate)

    @torch.no_grad()
    def step(
        self, x_t: torch.Tensor, conv_state: torch.Tensor, mem_state: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """True O(1) Recurrent Inference Step (ZERO KV Cache)."""
        # x_t: (B, D), conv_state: (B, D, 3), mem_state: (B, H, dh, dh)
        B, D = x_t.shape
        H, dh = self.num_heads, self.head_dim
        win = torch.cat([conv_state, x_t.unsqueeze(-1)], dim=-1)  # (B, D, 4)
        new_conv_state = win[:, :, 1:].contiguous()
        w = self.conv.weight.squeeze(1)  # (D, 4)
        c = (win * w.unsqueeze(0)).sum(dim=-1) + self.conv.bias.unsqueeze(0)
        c = F.silu(c)

        q = F.normalize(self.to_q(c).view(B, H, dh).float(), p=2, dim=-1)
        k = F.normalize(self.to_k(c).view(B, H, dh).float(), p=2, dim=-1)
        v = self.v_norm(self.to_v(c).view(B, H, dh)).float()
        alpha = torch.sigmoid(self.to_alpha(c).float()).clamp(min=0.05, max=0.999).view(B, H, 1, 1)
        beta = (0.5 * torch.sigmoid(self.to_beta(c).float())).view(B, H, 1)

        S_prev = alpha * mem_state
        sk = torch.einsum("bhdj,bhj->bhd", S_prev, k)
        u_t = beta * (v - sk)
        new_mem = S_prev + torch.einsum("bhd,bhj->bhdj", u_t, k)
        y = torch.einsum("bhdj,bhj->bhd", new_mem, q)

        y = self.head_norm(y.to(x_t.dtype)).reshape(B, D)
        out = self.out_proj(y * F.silu(self.to_gate(x_t)))
        return out, new_conv_state, new_mem


class SparseSchemaChannelBank(nn.Module):
    def __init__(self, d_model: int, num_schemas: int = 16, top_k: int = 2, rank: int = 512, shared_rank: int = 512):
        super().__init__()
        self.num_schemas = num_schemas
        self.top_k = top_k
        self.router = nn.Linear(d_model, num_schemas, bias=False)
        self.U = nn.Parameter(torch.randn(num_schemas, d_model, rank) * (0.02))
        self.V = nn.Parameter(torch.randn(num_schemas, rank, d_model) * (0.02))
        self.shared_u = nn.Linear(d_model, shared_rank, bias=False)
        self.shared_v = nn.Linear(shared_rank, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, L, D = x.shape
        flat = x.reshape(B * L, D)
        logits = self.router(flat)
        probs = F.softmax(logits.float(), dim=-1)
        top_v, top_i = torch.topk(logits, k=self.top_k, dim=-1)
        gates_k = F.softmax(top_v, dim=-1).to(flat.dtype)

        # Load-balancing aux loss (Switch Transformer style)
        one_hot = torch.zeros_like(probs)
        one_hot.scatter_(1, top_i, 1.0 / self.top_k)
        aux_loss = self.num_schemas * (probs.mean(dim=0) * one_hot.mean(dim=0)).sum()

        G = torch.zeros(flat.shape[0], self.num_schemas, device=flat.device, dtype=flat.dtype)
        G.scatter_(1, top_i, gates_k)
        out = self.shared_v(F.silu(self.shared_u(flat)))
        h = F.silu(torch.einsum("nd,edr->ner", flat, self.U))
        h = h * G.unsqueeze(-1)
        out = out + torch.einsum("ner,erd->nd", h, self.V)
        return out.view(B, L, D), aux_loss


class MatrixSNCEBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, num_schemas: int, top_k: int, rank: int, shared_rank: int):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.mixer = MatrixFHRRMixer(d_model, num_heads=num_heads)
        self.norm2 = RMSNorm(d_model)
        self.schemas = SparseSchemaChannelBank(d_model, num_schemas, top_k, rank, shared_rank)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = x + self.mixer(self.norm1(x))
        s_out, aux = self.schemas(self.norm2(x))
        return x + s_out, aux

    @torch.no_grad()
    def step(self, x_t: torch.Tensor, conv_state: torch.Tensor, mem_state: torch.Tensor):
        m_out, nc, nm = self.mixer.step(self.norm1(x_t), conv_state, mem_state)
        x_t = x_t + m_out
        s_out, _ = self.schemas(self.norm2(x_t).unsqueeze(1))
        return x_t + s_out.squeeze(1), nc, nm


class SNCEMatrixChatModel(nn.Module):
    def __init__(
        self,
        vocab_size: int = 50304,
        d_model: int = 1280,
        num_layers: int = 20,
        num_heads: int = 10,
        num_schemas: int = 16,
        top_k: int = 2,
        rank: int = 512,
        shared_rank: int = 512,
    ):
        super().__init__()
        self.config = dict(
            vocab_size=vocab_size, d_model=d_model, num_layers=num_layers,
            num_heads=num_heads, num_schemas=num_schemas, top_k=top_k,
            rank=rank, shared_rank=shared_rank,
        )
        self.emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([
            MatrixSNCEBlock(d_model, num_heads, num_schemas, top_k, rank, shared_rank)
            for _ in range(num_layers)
        ])
        self.norm = RMSNorm(d_model)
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

    def forward(self, x: torch.Tensor, use_ckpt: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.emb(x)
        tot_aux = torch.zeros((), device=x.device, dtype=torch.float32)
        for blk in self.blocks:
            if use_ckpt and self.training:
                h, aux = torch.utils.checkpoint.checkpoint(blk, h, use_reentrant=False)
            else:
                h, aux = blk(h)
            tot_aux = tot_aux + aux
        logits = self.lm_head(self.norm(h))
        return logits, tot_aux / len(self.blocks)

    @torch.no_grad()
    def generate_recurrent(
        self,
        prompt_ids: List[int],
        max_new_tokens: int = 128,
        temperature: float = 0.7,
        top_p: float = 0.9,
        eos_id: int = 50256,
        stop_ids: Optional[List[int]] = None,
        device: torch.device = torch.device("cuda"),
    ) -> List[int]:
        self.eval()
        L = self.config["num_layers"]
        D = self.config["d_model"]
        H = self.config["num_heads"]
        dh = D // H
        conv_states = [torch.zeros(1, D, 3, device=device, dtype=torch.bfloat16) for _ in range(L)]
        mem_states = [torch.zeros(1, H, dh, dh, device=device, dtype=torch.float32) for _ in range(L)]

        stop_set = set(stop_ids or [])
        stop_set.add(eos_id)

        def feed_token(tid: int) -> torch.Tensor:
            x = self.emb(torch.tensor([tid], device=device, dtype=torch.long)).to(torch.bfloat16)
            for i, blk in enumerate(self.blocks):
                x, conv_states[i], mem_states[i] = blk.step(x, conv_states[i], mem_states[i])
            return self.lm_head(self.norm(x)).float()[0]

        logits = None
        for tid in prompt_ids:
            logits = feed_token(tid)

        generated: List[int] = []
        for _ in range(max_new_tokens):
            if temperature <= 1e-4:
                nxt = int(logits.argmax().item())
            else:
                l = logits / temperature
                sorted_l, sorted_i = torch.sort(l, descending=True)
                cum = torch.cumsum(F.softmax(sorted_l, dim=-1), dim=-1)
                rm = cum > top_p
                rm[1:] = rm[:-1].clone()
                rm[0] = False
                sorted_l[rm] = -1e9
                probs = F.softmax(sorted_l, dim=-1)
                nxt = int(sorted_i[torch.multinomial(probs, 1)].item())
            if nxt in stop_set:
                break
            generated.append(nxt)
            logits = feed_token(nxt)
        return generated


def stream_pretrain_batches(
    tokenizer, seq_len: int, batch_size: int, work_dir: Path, start_shard: int = 0
) -> Iterator[torch.Tensor]:
    """Resilient ModelScope China-CDN shard streamer for HuggingFaceFW/fineweb-edu (sample-10BT, 14 shards)."""
    eos_id = tokenizer.eos_token_id
    buf: List[int] = []
    shard_file = work_dir / "current_shard.parquet"
    num_shards = 14
    shard_idx = start_shard
    while True:
        sid = shard_idx % num_shards
        url = f"https://modelscope.cn/datasets/HuggingFaceFW/fineweb-edu/resolve/master/sample/10BT/{sid:03d}_00000.parquet"
        if not (shard_idx == start_shard and shard_file.exists() and shard_file.stat().st_size > 1_000_000_000):
            print(f"[Data] Downloading FineWeb-Edu shard {sid:03d}/{num_shards-1:03d} from ModelScope CDN...", flush=True)
            t_dl = time.time()
            subprocess.run(["curl", "-sSL", "--retry", "5", "--retry-delay", "3", "-o", str(shard_file), url], check=True)
            print(f"[Data] Shard {sid:03d} ready ({shard_file.stat().st_size/1e9:.2f} GB in {time.time()-t_dl:.1f}s)", flush=True)
        else:
            print(f"[Data] Reusing cached shard {sid:03d} ({shard_file.stat().st_size/1e9:.2f} GB)", flush=True)
        pf = pq.ParquetFile(shard_file)
        for rg in pf.iter_batches(batch_size=512, columns=["text"]):
            for text in rg.column(0).to_pylist():
                if not text or len(text) < 60:
                    continue
                ids = tokenizer.encode(text, add_special_tokens=False)
                ids.append(eos_id)
                buf.extend(ids)
                while len(buf) >= batch_size * (seq_len + 1):
                    chunk = buf[: batch_size * (seq_len + 1)]
                    buf = buf[batch_size * (seq_len + 1) :]
                    yield torch.tensor(chunk, dtype=torch.long).view(batch_size, seq_len + 1)
        shard_idx += 1


def build_sft_dataset(tokenizer, max_samples: int = 120000, seq_len: int = 1024) -> List[Tuple[List[int], List[int]]]:
    """Load swift/ultrachat_200k via ModelScope China CDN and format multi-turn ChatML."""
    print(f"[SFT] Downloading swift/ultrachat_200k from ModelScope (up to {max_samples} dialogues)...", flush=True)
    from modelscope.msdatasets import MsDataset
    ds = MsDataset.load("swift/ultrachat_200k", split="train_sft")
    im_start = tokenizer.convert_tokens_to_ids("<|im_start|>")
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    nl = tokenizer.encode("\n", add_special_tokens=False)

    samples: List[Tuple[List[int], List[int]]] = []
    for row in ds:
        msgs = row.get("messages", [])
        if not msgs:
            continue
        inp_ids: List[int] = []
        lbl_ids: List[int] = []
        for m in msgs:
            role = m.get("role", "user")
            content = m.get("content", "").strip()
            if not content:
                continue
            hdr = [im_start] + tokenizer.encode(f"{role}\n", add_special_tokens=False)
            body = tokenizer.encode(content, add_special_tokens=False) + [im_end] + nl
            inp_ids.extend(hdr + body)
            if role == "assistant":
                lbl_ids.extend([-100] * len(hdr) + body)
            else:
                lbl_ids.extend([-100] * (len(hdr) + len(body)))
        if len(inp_ids) < 24 or all(x == -100 for x in lbl_ids):
            continue
        inp_ids = inp_ids[: seq_len + 1]
        lbl_ids = lbl_ids[: seq_len + 1]
        samples.append((inp_ids, lbl_ids))
        if len(samples) >= max_samples:
            break
    print(f"[SFT] Prepared {len(samples)} valid multi-turn chat dialogues.", flush=True)
    return samples


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=str, default=f"{_SNCE_ROOT}/snce_1b_chat")
    parser.add_argument("--target-tokens", type=int, default=8_000_000_000, help="8B tokens (~48-65h on 1x RTX 6000 Ada)")
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--micro-bs", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=8, help="Effective batch = 65,536 tokens/step")
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--sft-samples", type=int, default=100000)
    parser.add_argument("--sft-epochs", type=int, default=2)
    args = parser.parse_args()

    work_dir = Path(args.work_dir)
    ckpt_dir = work_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    print(f"[SNCE-Matrix-Chat Production] GPU: {torch.cuda.get_device_name(0)}", flush=True)

    # Tokenizer: GPT-2 BPE + ChatML special tokens (padded to 50304 for TensorCore alignment)
    tok = AutoTokenizer.from_pretrained("gpt2", model_max_length=1000000) if not (work_dir / "tokenizer").exists() else AutoTokenizer.from_pretrained(work_dir / "tokenizer")
    tok.add_special_tokens({"additional_special_tokens": ["<|im_start|>", "<|im_end|>"]})
    tok.pad_token = tok.eos_token
    tok.save_pretrained(work_dir / "tokenizer")
    vocab_size = 50304

    model = SNCEMatrixChatModel(
        vocab_size=vocab_size, d_model=1024, num_layers=16, num_heads=8,
        num_schemas=8, top_k=2, rank=512, shared_rank=384,
    ).to(device)
    total_p = count_params(model)
    # Active params per token = total - (14/16) * schema_UV_params
    schema_uv_p = sum(blk.schemas.U.numel() + blk.schemas.V.numel() for blk in model.blocks)
    active_p = total_p - int(schema_uv_p * (6.0 / 8.0))
    print(f"[Architecture] 100% Zero-Attention Matrix-FHRR SNCE | Total={total_p/1e6:.1f}M | Active/Token={active_p/1e6:.1f}M", flush=True)
    print("[Compile] Compiling MatrixSNCEBlocks with torch.compile (Triton fusion)...", flush=True)
    for bi in range(len(model.blocks)):
        model.blocks[bi] = torch.compile(model.blocks[bi])

    tokens_per_step = args.micro_bs * args.grad_accum * args.seq_len
    total_steps = args.target_tokens // tokens_per_step
    warmup_steps = min(2000, max(200, total_steps // 20))
    print(f"[Plan] Target={args.target_tokens/1e9:.2f}B tokens | {tokens_per_step:,} tok/step | {total_steps:,} steps", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1, fused=True)

    def get_lr(step: int) -> float:
        if step < warmup_steps:
            return args.lr * (step + 1) / warmup_steps
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0))))

    start_step = 0
    tokens_seen = 0
    latest_ckpt = ckpt_dir / "latest.pt"
    if latest_ckpt.exists():
        ck = torch.load(latest_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start_step = ck["step"]
        tokens_seen = ck["tokens_seen"]
        print(f"[Resumed] From step {start_step} ({tokens_seen/1e9:.3f}B tokens)", flush=True)

    # === STAGE 1: STREAMING PRETRAINING ===
    if start_step < total_steps:
        print("\n=== STAGE 1: STREAMING PRETRAINING (FineWeb-Edu sample-10BT) ===", flush=True)
        stream = stream_pretrain_batches(tok, args.seq_len, args.micro_bs, work_dir=work_dir, start_shard=(tokens_seen // 700_000_000))
        first_batch = next(stream)
        t_start = time.time()
        t_log = time.time()
        log_loss, log_aux, log_toks = 0.0, 0.0, 0

        for step in range(start_step + 1, total_steps + 1):
            lr_now = get_lr(step)
            for pg in opt.param_groups:
                pg["lr"] = lr_now

            model.train()
            opt.zero_grad(set_to_none=True)
            step_loss, step_aux = 0.0, 0.0
            for _ in range(args.grad_accum):
                batch = (first_batch if first_batch is not None else next(stream)).to(device, non_blocking=True); first_batch = None
                inp, tgt = batch[:, :-1], batch[:, 1:]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits, aux = model(inp, use_ckpt=False)
                    ce = F.cross_entropy(logits.float().reshape(-1, vocab_size), tgt.reshape(-1))
                    loss = (ce + 0.01 * aux) / args.grad_accum
                loss.backward()
                step_loss += ce.item() / args.grad_accum
                step_aux += aux.item() / args.grad_accum

            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if torch.isfinite(grad_norm) and math.isfinite(step_loss):
                opt.step()
            else:
                print(f"  [WARN] Skipped non-finite step {step} (loss={step_loss}, gnorm={grad_norm})", flush=True)
                opt.zero_grad(set_to_none=True)
            tokens_seen += tokens_per_step
            log_loss += step_loss
            log_aux += step_aux
            log_toks += tokens_per_step

            if step % 10 == 0 or step == 1:
                dt = max(time.time() - t_log, 1e-3)
                tps = log_toks / dt
                avg_l = log_loss / (10 if step >= 10 else 1)
                ppl = math.exp(min(avg_l, 20.0))
                rem_h = ((total_steps - step) * tokens_per_step) / max(tps, 1.0) / 3600.0
                vram = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                msg = (
                    f"[Pretrain] step={step:6d}/{total_steps} | tok={tokens_seen/1e9:.3f}B | "
                    f"loss={avg_l:.4f} (PPL={ppl:.1f}) | aux={log_aux/(10 if step>=10 else 1):.2f} | "
                    f"lr={lr_now:.2e} | {tps:,.0f} tok/s | VRAM={vram:.1f}GB | ETA={rem_h:.1f}h"
                )
                print(msg, flush=True)
                (work_dir / "progress.json").write_text(json.dumps({
                    "stage": "pretrain", "step": step, "total_steps": total_steps,
                    "tokens_seen": tokens_seen, "loss": round(avg_l, 4), "ppl": round(ppl, 2),
                    "tok_per_sec": round(tps, 1), "eta_hours": round(rem_h, 2), "vram_gb": round(vram, 2),
                }, indent=2))
                t_log = time.time()
                log_loss, log_aux, log_toks = 0.0, 0.0, 0

            if step % 2000 == 0 or step == total_steps:
                # Save checkpoint & run sample continuation
                torch.save({
                    "model": model.state_dict(), "opt": opt.state_dict(),
                    "step": step, "tokens_seen": tokens_seen, "config": model.config,
                }, latest_ckpt)
                p_ids = tok.encode("In modern cognitive science, a schema is defined as", add_special_tokens=False)
                g_ids = model.generate_recurrent(p_ids, max_new_tokens=64, temperature=0.7, eos_id=tok.eos_token_id, device=device)
                sample_txt = tok.decode(p_ids + g_ids)
                print(f"  [Sample @ step {step}] {sample_txt}", flush=True)
                with open(work_dir / "samples.log", "a", encoding="utf-8") as sf:
                    sf.write(f"=== Step {step} ({tokens_seen/1e9:.3f}B tok) ===\n{sample_txt}\n\n")

        torch.save({"model": model.state_dict(), "config": model.config, "tokens_seen": tokens_seen}, work_dir / "pretrained_base.pt")
        print(f"[Stage 1 Complete] Pretrained {tokens_seen/1e9:.3f}B tokens in {(time.time()-t_start)/3600:.2f}h", flush=True)

    # === STAGE 2: MULTI-TURN CHAT SFT (SmolTalk) ===
    print("\n=== STAGE 2: MULTI-TURN CHAT SFT (HuggingFaceTB/smol-smoltalk) ===", flush=True)
    sft_samples = build_sft_dataset(tok, max_samples=args.sft_samples, seq_len=args.seq_len)
    opt_sft = torch.optim.AdamW(model.parameters(), lr=6e-5, betas=(0.9, 0.95), weight_decay=0.05, fused=True)
    sft_bs = 8
    sft_accum = 4
    total_sft_steps = (len(sft_samples) // (sft_bs * sft_accum)) * args.sft_epochs
    sched_sft = torch.optim.lr_scheduler.CosineAnnealingLR(opt_sft, T_max=max(1, total_sft_steps))

    sft_step = 0
    for ep in range(1, args.sft_epochs + 1):
        perm = torch.randperm(len(sft_samples)).tolist()
        model.train()
        opt_sft.zero_grad(set_to_none=True)
        acc_loss, acc_cnt = 0.0, 0
        for idx_i, s_idx in enumerate(range(0, len(perm) - sft_bs, sft_bs)):
            batch_items = [sft_samples[perm[j]] for j in range(s_idx, s_idx + sft_bs)]
            max_l = max(len(x[0]) for x in batch_items)
            # Align to 32 for fast chunked WY
            max_l = min(args.seq_len + 1, ((max_l + 31) // 32) * 32 + 1)
            inp_t = torch.full((sft_bs, max_l - 1), tok.eos_token_id, dtype=torch.long)
            lbl_t = torch.full((sft_bs, max_l - 1), -100, dtype=torch.long)
            for bi, (ii, ll) in enumerate(batch_items):
                L_i = min(len(ii) - 1, max_l - 1)
                inp_t[bi, :L_i] = torch.tensor(ii[:L_i], dtype=torch.long)
                lbl_t[bi, :L_i] = torch.tensor(ll[1 : L_i + 1], dtype=torch.long)
            inp_t, lbl_t = inp_t.to(device), lbl_t.to(device)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, aux = model(inp_t, use_ckpt=True)
                ce = F.cross_entropy(logits.float().reshape(-1, vocab_size), lbl_t.reshape(-1), ignore_index=-100)
                loss = (ce + 0.005 * aux) / sft_accum
            loss.backward()
            acc_loss += ce.item() / sft_accum
            acc_cnt += 1

            if acc_cnt == sft_accum:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt_sft.step()
                sched_sft.step()
                opt_sft.zero_grad(set_to_none=True)
                sft_step += 1
                if sft_step % 100 == 0:
                    print(f"[Chat SFT] ep={ep}/{args.sft_epochs} step={sft_step}/{total_sft_steps} loss={acc_loss:.4f}", flush=True)
                acc_loss, acc_cnt = 0.0, 0

    final_path = work_dir / "final_chat_model.pt"
    torch.save({"model": model.state_dict(), "config": model.config, "tokens_seen": tokens_seen}, final_path)
    print(f"[Stage 2 Complete] Saved conversational model to {final_path}", flush=True)

    # === LIVE INTERACTIVE CHAT EVALUATION ===
    im_start = tok.convert_tokens_to_ids("<|im_start|>")
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    test_prompts = [
        "Explain what photosynthesis is in simple terms.",
        "Write a short Python function to check if a number is prime.",
        "If Alice is Bob's mother and Bob is Charlie's father, how is Alice related to Charlie?",
        "Give me three practical tips for staying focused while studying.",
        "What is the difference between a planet and a star?",
    ]
    eval_transcripts = []
    for prompt in test_prompts:
        p_ids = [im_start] + tok.encode(f"user\n{prompt}", add_special_tokens=False) + [im_end] + tok.encode("\n", add_special_tokens=False)
        p_ids += [im_start] + tok.encode("assistant\n", add_special_tokens=False)
        g_ids = model.generate_recurrent(p_ids, max_new_tokens=160, temperature=0.7, top_p=0.9, eos_id=tok.eos_token_id, stop_ids=[im_end], device=device)
        reply = tok.decode(g_ids).strip()
        eval_transcripts.append({"prompt": prompt, "response": reply})
        print(f"\n[USER] {prompt}\n[SNCE-Matrix-Chat] {reply}", flush=True)

    (work_dir / "chat_eval.json").write_text(json.dumps(eval_transcripts, indent=2), encoding="utf-8")
    (work_dir / "progress.json").write_text(json.dumps({"stage": "completed", "tokens_seen": tokens_seen, "final_model": str(final_path)}, indent=2))
    print("\n[ALL DONE] SNCE-Matrix-Chat Pretraining + Chat SFT Complete!", flush=True)


if __name__ == "__main__":
    main()

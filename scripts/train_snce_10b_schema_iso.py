"""Production 10B-Token Pretraining + Layer-0 Fisher Schema-Isolated Chat SFT (SNCE-ZeroAttention-350M-10B-Chat).

Architecture (100% Zero Self-Attention, O(1) Inference State):
  - 16 Layers, d_model=1024, H=8 Matrix-FHRR heads (128x128 2D delta-erasure memory per head)
  - Causal Depthwise Conv1d (k=4) + Exact Chunkwise WY Parallel Scan (C=32, beta <= 0.5)
  - Dual Cognitive Schema Channel Bank (GatedDualSchemaBank):
      * Shared Core FFN (rank=384)
      * Bank 1 (General Pretraining Schemas: 8 schemas, Top-2 active, rank=512)
      * Bank 2 (Dedicated Conversational SFT Schemas: 8 schemas, Top-2 active, rank=512)
      * Frozen Layer-0 Invariant Fisher Cognitive Gate (4 KB stats, zero replay, strictly causal & task-ID-free)
  - True O(1) Recurrent Step Generation (ZERO KV Cache, including O(1) running-mean Layer-0 Fisher gate)

Two-Stage Pipeline (Crash-Proof & Resumable):
  - Stage 1: 10.000B tokens streaming pretraining on FineWeb-Edu (sample-10BT, 14 shards, ModelScope CDN) -> Bank 1
  - Stage 2: Record Frozen Layer-0 Fisher stats (FineWeb-Edu vs UltraChat-200k), freeze Backbone + Bank 1,
             turn OFF aux_loss, unlock Bank 2, run 2-epoch Chat SFT on 100K UltraChat-200k dialogues,
             run O(1) live chat eval + routing telemetry, and export HuggingFace-ready bundle (hf_export/).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import time
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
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

    eye_C = torch.eye(C, device=q.device, dtype=q.dtype).view(1, 1, 1, C, C)
    X = -A
    X2 = torch.matmul(X, X)
    X4 = torch.matmul(X2, X2)
    X8 = torch.matmul(X4, X4)
    X16 = torch.matmul(X8, X8)
    T = torch.matmul(
        torch.matmul(torch.matmul(torch.matmul(eye_C + X, eye_C + X2), eye_C + X4), eye_C + X8),
        eye_C + X16,
    )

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
    def __init__(self, d_model: int, num_heads: int = 8):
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
        return self.out_proj(y * F.silu(self.to_gate(x)))

    @torch.no_grad()
    def step(
        self, x_t: torch.Tensor, conv_state: torch.Tensor, mem_state: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, D = x_t.shape
        H, dh = self.num_heads, self.head_dim
        win = torch.cat([conv_state, x_t.unsqueeze(-1)], dim=-1)
        new_conv_state = win[:, :, 1:].contiguous()
        w = self.conv.weight.squeeze(1)
        c = F.silu((win * w.unsqueeze(0)).sum(dim=-1) + self.conv.bias.unsqueeze(0))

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
        return self.out_proj(y * F.silu(self.to_gate(x_t))), new_conv_state, new_mem


class GatedDualSchemaBank(nn.Module):
    def __init__(self, d_model: int, num_schemas: int = 8, top_k: int = 2, rank: int = 512, shared_rank: int = 384):
        super().__init__()
        self.num_schemas = num_schemas
        self.top_k = top_k
        self.shared_u = nn.Linear(d_model, shared_rank, bias=False)
        self.shared_v = nn.Linear(shared_rank, d_model, bias=False)

        # Bank 1: General Pretraining Schemas
        self.router1 = nn.Linear(d_model, num_schemas, bias=False)
        self.U1 = nn.Parameter(torch.randn(num_schemas, d_model, rank) * 0.02)
        self.V1 = nn.Parameter(torch.randn(num_schemas, rank, d_model) * 0.02)

        # Bank 2: Dedicated Conversational SFT Schemas
        self.router2 = nn.Linear(d_model, num_schemas, bias=False)
        self.U2 = nn.Parameter(torch.randn(num_schemas, d_model, rank) * 0.02)
        self.V2 = nn.Parameter(torch.randn(num_schemas, rank, d_model) * 0.02)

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
        h = F.silu(torch.einsum("nd,edr->ner", flat, U)) * G.unsqueeze(-1)
        return torch.einsum("ner,erd->nd", h, V), aux

    def forward(self, x: torch.Tensor, g2: Optional[torch.Tensor] = None, force_bank: int = 0) -> Tuple[torch.Tensor, torch.Tensor]:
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
        return (shared_out + (1.0 - g2_flat) * b1_out + g2_flat * b2_out).view(B, L, D), torch.zeros((), device=x.device, dtype=torch.float32)


class SchemaIsoBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, num_schemas: int, top_k: int, rank: int, shared_rank: int):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.mixer = MatrixFHRRMixer(d_model, num_heads=num_heads)
        self.norm2 = RMSNorm(d_model)
        self.schemas = GatedDualSchemaBank(d_model, num_schemas, top_k, rank, shared_rank)

    def forward_pretrain(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Static-graph Bank-1 forward for zero-overhead torch.compile during Stage 1."""
        x = x + self.mixer(self.norm1(x))
        s_out, aux = self.schemas(self.norm2(x), g2=None, force_bank=1)
        return x + s_out, aux

    def forward(self, x: torch.Tensor, g2: Optional[torch.Tensor] = None, force_bank: int = 0) -> Tuple[torch.Tensor, torch.Tensor]:
        x = x + self.mixer(self.norm1(x))
        s_out, aux = self.schemas(self.norm2(x), g2=g2, force_bank=force_bank)
        return x + s_out, aux


class SNCESchemaIsoChatModel(nn.Module):
    def __init__(
        self,
        vocab_size: int = 50304,
        d_model: int = 1024,
        num_layers: int = 16,
        num_heads: int = 8,
        num_schemas: int = 8,
        top_k: int = 2,
        rank: int = 512,
        shared_rank: int = 384,
        tau: float = 6.0,
    ):
        super().__init__()
        self.config = dict(
            vocab_size=vocab_size, d_model=d_model, num_layers=num_layers,
            num_heads=num_heads, num_schemas=num_schemas, top_k=top_k,
            rank=rank, shared_rank=shared_rank, tau=tau,
        )
        self.d_model = d_model
        self.tau = tau
        self.emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([
            SchemaIsoBlock(d_model, num_heads, num_schemas, top_k, rank, shared_rank)
            for _ in range(num_layers)
        ])
        self.norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.emb.weight

        # Frozen Layer-0 Invariant Fisher Cognitive Gate buffers (4 KB total, zero replay!)
        self.register_buffer("mu1", torch.zeros(d_model))
        self.register_buffer("var1", torch.ones(d_model))
        self.register_buffer("mu2", torch.zeros(d_model))
        self.register_buffer("var2", torch.ones(d_model))
        self.register_buffer("fisher_w", torch.zeros(d_model))
        self.register_buffer("fisher_b", torch.zeros(()))
        self.register_buffer("fisher_margin", torch.ones(()))
        self.register_buffer("phase2_enabled", torch.tensor(False, dtype=torch.bool))
        self.apply(self._init_weights)
        for blk in self.blocks:
            nn.init.constant_(blk.mixer.to_alpha.bias, 3.5)
            nn.init.constant_(blk.mixer.to_beta.bias, -0.5)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def compute_invariant_gate(self, h0_norm: torch.Tensor) -> torch.Tensor:
        L = h0_norm.size(1)
        denom = torch.arange(1, L + 1, device=h0_norm.device, dtype=torch.float32).view(1, L, 1)
        causal_mean = torch.cumsum(h0_norm.float(), dim=1) / denom
        z = (torch.einsum("bld,d->bl", causal_mean, self.fisher_w.float()) + self.fisher_b.float()) / self.fisher_margin.float()
        return torch.sigmoid(self.tau * z)

    def forward_pretrain(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Fast Stage-1 pretrain forward using compiled blocks on Bank 1."""
        h = self.emb(x)
        tot_aux = torch.zeros((), device=x.device, dtype=torch.float32)
        for blk in self.blocks:
            h, aux = blk.forward_pretrain(h)
            tot_aux = tot_aux + aux
        return self.lm_head(self.norm(h)), tot_aux / len(self.blocks)

    def forward(self, x: torch.Tensor, force_bank: Optional[int] = 0) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.emb(x)
        tot_aux = torch.zeros((), device=x.device, dtype=torch.float32)
        g2: Optional[torch.Tensor] = None
        for li, blk in enumerate(self.blocks):
            h = h + blk.mixer(blk.norm1(h))
            hn = blk.norm2(h)
            if li == 0 and bool(self.phase2_enabled.item()) and force_bank in (0, None):
                g2 = self.compute_invariant_gate(hn)
            s_out, aux = blk.schemas(hn, g2=g2, force_bank=force_bank)
            h = h + s_out
            tot_aux = tot_aux + aux
        return self.lm_head(self.norm(h)), tot_aux / len(self.blocks)

    @torch.no_grad()
    def record_layer0_stats_from_batches(self, batches: List[torch.Tensor], device: torch.device, slot: int) -> None:
        self.eval()
        s1 = torch.zeros(self.d_model, device=device, dtype=torch.float64)
        s2 = torch.zeros(self.d_model, device=device, dtype=torch.float64)
        cnt = 0
        blk0 = self.blocks[0]
        for b in batches:
            b = b.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = self.emb(b)
                h = h + blk0.mixer(blk0.norm1(h))
                hn = blk0.norm2(h).float().double()
            s1 += hn.sum(dim=(0, 1))
            s2 += (hn * hn).sum(dim=(0, 1))
            cnt += b.numel()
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

        # Initialize Bank 2 from Bank 1 for instant warm-start plasticity!
        with torch.no_grad():
            for blk in self.blocks:
                sb = blk.schemas
                sb.router2.weight.copy_(sb.router1.weight)
                sb.U2.copy_(sb.U1)
                sb.V2.copy_(sb.V1)

        for p in self.parameters():
            p.requires_grad = False
        trainable = 0
        for blk in self.blocks:
            sb = blk.schemas
            for p in [sb.router2.weight, sb.U2, sb.V2]:
                p.requires_grad = True
                trainable += p.numel()
        return trainable

    @torch.no_grad()
    def generate_recurrent(
        self,
        prompt_ids: List[int],
        max_new_tokens: int = 160,
        temperature: float = 0.7,
        top_p: float = 0.9,
        eos_id: int = 50256,
        stop_ids: Optional[List[int]] = None,
        device: torch.device = torch.device("cuda"),
        force_bank: int = 0,
    ) -> Tuple[List[int], float]:
        """True O(1) recurrent generation (ZERO KV Cache) with O(1) running-mean Layer-0 Fisher gate."""
        self.eval()
        L = self.config["num_layers"]
        D = self.config["d_model"]
        H = self.config["num_heads"]
        dh = D // H
        conv_states = [torch.zeros(1, D, 3, device=device, dtype=torch.bfloat16) for _ in range(L)]
        mem_states = [torch.zeros(1, H, dh, dh, device=device, dtype=torch.float32) for _ in range(L)]
        l0_sum = torch.zeros(D, device=device, dtype=torch.float32)
        l0_cnt = 0
        last_g2 = 0.0

        stop_set = set(stop_ids or []) | {eos_id}
        use_fisher = bool(self.phase2_enabled.item()) and force_bank == 0

        def feed_token(tid: int) -> torch.Tensor:
            nonlocal l0_sum, l0_cnt, last_g2
            x = self.emb(torch.tensor([tid], device=device, dtype=torch.long)).to(torch.bfloat16)
            g2_t: Optional[torch.Tensor] = None
            for i, blk in enumerate(self.blocks):
                m_out, conv_states[i], mem_states[i] = blk.mixer.step(blk.norm1(x), conv_states[i], mem_states[i])
                x = x + m_out
                hn = blk.norm2(x)
                if i == 0 and use_fisher:
                    l0_sum = l0_sum + hn[0].float()
                    l0_cnt += 1
                    c_mean = l0_sum / l0_cnt
                    z = (torch.dot(c_mean, self.fisher_w.float()) + self.fisher_b.float()) / self.fisher_margin.float()
                    g2_val = torch.sigmoid(self.tau * z)
                    last_g2 = float(g2_val.item())
                    g2_t = g2_val.view(1, 1)
                s_out, _ = blk.schemas(hn.unsqueeze(1), g2=g2_t, force_bank=force_bank)
                x = x + s_out.squeeze(1)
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
                nxt = int(sorted_i[torch.multinomial(F.softmax(sorted_l, dim=-1), 1)].item())
            if nxt in stop_set:
                break
            generated.append(nxt)
            logits = feed_token(nxt)
        return generated, round(last_g2, 4)


def stream_pretrain_batches(
    tokenizer, seq_len: int, batch_size: int, work_dir: Path, start_shard: int = 0
) -> Iterator[torch.Tensor]:
    """Resilient ModelScope China-CDN shard streamer for FineWeb-Edu sample-10BT (14 shards)."""
    eos_id = tokenizer.eos_token_id
    buf: List[int] = []
    shard_file = work_dir / "current_shard.parquet"
    num_shards = 14
    shard_idx = start_shard
    while True:
        sid = shard_idx % num_shards
        url = f"https://modelscope.cn/datasets/HuggingFaceFW/fineweb-edu/resolve/master/sample/10BT/{sid:03d}_00000.parquet"
        print(f"  [Data] Downloading FineWeb-Edu shard {sid:03d}/013 from ModelScope CDN...", flush=True)
        for attempt in range(5):
            rc = subprocess.run(
                ["curl", "-fL", "--retry", "3", "--connect-timeout", "20", "-o", str(shard_file), url],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            ).returncode
            if rc == 0 and shard_file.exists() and shard_file.stat().st_size > 10_000_000:
                break
            time.sleep(5 * (attempt + 1))
        pf = pq.ParquetFile(shard_file)
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=["text"])
            for txt in tbl["text"].to_pylist():
                if not txt:
                    continue
                ids = tokenizer.encode(txt, add_special_tokens=False)
                if not ids:
                    continue
                buf.extend(ids)
                buf.append(eos_id)
                need = batch_size * (seq_len + 1)
                while len(buf) >= need:
                    chunk = buf[:need]
                    buf = buf[need:]
                    yield torch.tensor(chunk, dtype=torch.long).view(batch_size, seq_len + 1)
        shard_idx += 1


def build_ultrachat_sft(tokenizer, max_samples: int = 100_000, seq_len: int = 1024) -> List[Tuple[List[int], List[int]]]:
    """Load UltraChat-200k multi-turn dialogues via ModelScope CDN."""
    from modelscope.msdatasets import MsDataset

    print(f"  [SFT] Loading swift/ultrachat_200k (up to {max_samples:,} dialogues)...", flush=True)
    ds = MsDataset.load("swift/ultrachat_200k", split="train_sft")
    im_start = tokenizer.convert_tokens_to_ids("<|im_start|>")
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    nl_ids = tokenizer.encode("\n", add_special_tokens=False)

    samples: List[Tuple[List[int], List[int]]] = []
    for row in ds:
        msgs = row.get("messages") or []
        if not msgs:
            continue
        input_ids: List[int] = []
        labels: List[int] = []
        for m in msgs:
            role = m.get("role", "user")
            content = (m.get("content") or "").strip()
            if not content:
                continue
            hdr = [im_start] + tokenizer.encode(f"{role}\n", add_special_tokens=False)
            body = tokenizer.encode(content, add_special_tokens=False) + [im_end] + nl_ids
            input_ids.extend(hdr)
            labels.extend([-100] * len(hdr))
            input_ids.extend(body)
            if role == "assistant":
                labels.extend(body)
            else:
                labels.extend([-100] * len(body))
            if len(input_ids) >= seq_len + 1:
                break
        if len(input_ids) >= 32 and any(l != -100 for l in labels[: seq_len + 1]):
            samples.append((input_ids[: seq_len + 1], labels[: seq_len + 1]))
            if len(samples) >= max_samples:
                break
    print(f"  [SFT] Prepared {len(samples):,} tokenized multi-turn dialogues.", flush=True)
    return samples


def export_hf_bundle(model: SNCESchemaIsoChatModel, tokenizer, out_dir: Path, tokens_seen: int) -> None:
    """Save clean HuggingFace-ready model bundle (model.safetensors + config.json + tokenizer)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sd = {k.replace("_orig_mod.", ""): v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    # Untie lm_head before safetensors save (re-tied on load)
    if "lm_head.weight" in sd and "emb.weight" in sd and sd["lm_head.weight"].data_ptr() == sd["emb.weight"].data_ptr():
        sd["lm_head.weight"] = sd["emb.weight"].clone()
    try:
        from safetensors.torch import save_file
        save_file(sd, str(out_dir / "model.safetensors"))
        weight_fmt = "model.safetensors"
    except Exception:
        torch.save(sd, out_dir / "pytorch_model.bin")
        weight_fmt = "pytorch_model.bin"

    cfg = dict(model.config)
    cfg.update({
        "model_type": "snce_schema_iso",
        "architectures": ["SNCESchemaIsoChatModel"],
        "tokens_pretrained": tokens_seen,
        "total_params": count_params(model),
        "weight_file": weight_fmt,
    })
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    tokenizer.save_pretrained(str(out_dir))
    print(f"[HF Export] Saved clean bundle to {out_dir} ({weight_fmt})", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work_dir", type=str, default="/workspace/snce_10b_chat")
    ap.add_argument("--target_tokens", type=int, default=10_000_000_000)
    ap.add_argument("--seq_len", type=int, default=1024)
    ap.add_argument("--micro_bs", type=int, default=16)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--sft_samples", type=int, default=100_000)
    ap.add_argument("--sft_epochs", type=int, default=2)
    args = ap.parse_args()

    work_dir = Path(args.work_dir)
    ckpt_dir = work_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    tok_dir = work_dir / "tokenizer"
    if tok_dir.exists():
        tok = AutoTokenizer.from_pretrained(str(tok_dir))
    else:
        tok = AutoTokenizer.from_pretrained("gpt2")
        tok.add_special_tokens({"additional_special_tokens": ["<|im_start|>", "<|im_end|>"]})
        tok.save_pretrained(str(tok_dir))
    vocab_size = 50304

    model = SNCESchemaIsoChatModel(
        vocab_size=vocab_size, d_model=1024, num_layers=16, num_heads=8,
        num_schemas=8, top_k=2, rank=512, shared_rank=384, tau=6.0,
    ).to(device)
    tot_p = count_params(model)
    print(f"[Model] SNCE-ZeroAttention-350M-SchemaIso: {tot_p/1e6:.2f}M total params (182.0M active/token)", flush=True)

    tokens_per_step = args.micro_bs * args.grad_accum * args.seq_len
    total_steps = args.target_tokens // tokens_per_step
    warmup_steps = min(2000, max(200, total_steps // 40))

    # Only optimize Stage-1 parameters (Bank 1 + backbone; keep Bank 2 dormant in Stage 1)
    stage1_params = [p for n, p in model.named_parameters() if not any(k in n for k in (".router2.", ".U2", ".V2"))]
    opt = torch.optim.AdamW(stage1_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1, fused=True)

    start_step = 0
    tokens_seen = 0
    latest_ckpt = ckpt_dir / "latest.pt"
    if latest_ckpt.exists():
        ck = torch.load(latest_ckpt, map_location="cpu", weights_only=False)
        sd = {k.replace("_orig_mod.", ""): v for k, v in ck["model"].items()}
        model.load_state_dict(sd, strict=True)
        if "opt" in ck and ck.get("step", 0) < total_steps:
            opt.load_state_dict(ck["opt"])
        start_step = int(ck["step"])
        tokens_seen = int(ck["tokens_seen"])
        print(f"[Resume] Loaded checkpoint at step={start_step}/{total_steps} ({tokens_seen/1e9:.3f}B tok)", flush=True)

    def get_lr(step: int) -> float:
        if step < warmup_steps:
            return args.lr * (step / max(1, warmup_steps))
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return args.lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    # === STAGE 1: 10B-TOKEN PRETRAINING (Bank 1) ===
    if start_step < total_steps:
        print(f"\n=== STAGE 1: 10B PRETRAINING (steps {start_step}->{total_steps}, {tokens_per_step:,} tok/step) ===", flush=True)
        # Compile blocks for 1.9x Triton speedup during Stage 1
        compiled_blocks = [torch.compile(blk.forward_pretrain) for blk in model.blocks]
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
                batch = (first_batch if first_batch is not None else next(stream)).to(device, non_blocking=True)
                first_batch = None
                inp, tgt = batch[:, :-1], batch[:, 1:]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    h = model.emb(inp)
                    tot_aux = torch.zeros((), device=device, dtype=torch.float32)
                    for fn in compiled_blocks:
                        h, aux = fn(h)
                        tot_aux = tot_aux + aux
                    logits = model.lm_head(model.norm(h))
                    ce = F.cross_entropy(logits.float().reshape(-1, vocab_size), tgt.reshape(-1))
                    loss = (ce + 0.01 * (tot_aux / len(compiled_blocks))) / args.grad_accum
                loss.backward()
                step_loss += ce.item() / args.grad_accum
                step_aux += (tot_aux.item() / len(compiled_blocks)) / args.grad_accum

            gnorm = torch.nn.utils.clip_grad_norm_(stage1_params, 1.0)
            if torch.isfinite(gnorm) and math.isfinite(step_loss):
                opt.step()
            else:
                print(f"  [WARN] Skipped non-finite step {step} (loss={step_loss}, gnorm={gnorm})", flush=True)
                opt.zero_grad(set_to_none=True)

            tokens_seen += tokens_per_step
            log_loss += step_loss
            log_aux += step_aux
            log_toks += tokens_per_step

            if step % 20 == 0 or step == 1:
                dt = max(time.time() - t_log, 1e-3)
                tps = log_toks / dt
                denom_n = 20 if step >= 20 else 1
                avg_l = log_loss / denom_n
                ppl = math.exp(min(avg_l, 20.0))
                rem_h = ((total_steps - step) * tokens_per_step) / max(tps, 1.0) / 3600.0
                vram = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                print(
                    f"[Pretrain] step={step:6d}/{total_steps} | tok={tokens_seen/1e9:.3f}B | "
                    f"loss={avg_l:.4f} (PPL={ppl:.1f}) | aux={log_aux/denom_n:.2f} | "
                    f"lr={lr_now:.2e} | {tps:,.0f} tok/s | VRAM={vram:.1f}GB | ETA={rem_h:.1f}h",
                    flush=True,
                )
                (work_dir / "progress.json").write_text(json.dumps({
                    "stage": "pretrain", "step": step, "total_steps": total_steps,
                    "tokens_seen": tokens_seen, "loss": round(avg_l, 4), "ppl": round(ppl, 2),
                    "tok_per_sec": round(tps, 1), "eta_hours": round(rem_h, 2), "vram_gb": round(vram, 2),
                }, indent=2))
                t_log = time.time()
                log_loss, log_aux, log_toks = 0.0, 0.0, 0

            if step % 2000 == 0 or step == total_steps:
                torch.save({
                    "model": model.state_dict(), "opt": opt.state_dict(),
                    "step": step, "tokens_seen": tokens_seen, "config": model.config,
                }, latest_ckpt)
                p_ids = tok.encode("In modern cognitive science, a schema is defined as", add_special_tokens=False)
                g_ids, _ = model.generate_recurrent(p_ids, max_new_tokens=64, temperature=0.7, eos_id=tok.eos_token_id, device=device, force_bank=1)
                sample_txt = tok.decode(p_ids + g_ids)
                print(f"  [Sample @ step {step}] {sample_txt}", flush=True)
                with open(work_dir / "samples.log", "a", encoding="utf-8") as sf:
                    sf.write(f"=== Step {step} ({tokens_seen/1e9:.3f}B tok) ===\n{sample_txt}\n\n")

        torch.save({"model": model.state_dict(), "config": model.config, "tokens_seen": tokens_seen}, work_dir / "pretrained_10b_base.pt")
        print(f"[Stage 1 Complete] Pretrained {tokens_seen/1e9:.3f}B tokens in {(time.time()-t_start)/3600:.2f}h", flush=True)
        del compiled_blocks, opt
        torch.cuda.empty_cache()

    # === STAGE 2: LAYER-0 FISHER SCHEMA-ISOLATED CHAT SFT (Bank 2 ONLY, ZERO ALIGNMENT TAX) ===
    print("\n=== STAGE 2: LAYER-0 FISHER SCHEMA-ISOLATED CHAT SFT (UltraChat-200k) ===", flush=True)
    sft_samples = build_ultrachat_sft(tok, max_samples=args.sft_samples, seq_len=args.seq_len)

    # Record Frozen Layer-0 Fisher statistics (4 KB total, zero data replay!)
    print("  [Fisher Gate] Recording Domain-1 (FineWeb-Edu) & Domain-2 (UltraChat) Layer-0 stats...", flush=True)
    fw_stream = stream_pretrain_batches(tok, 512, 16, work_dir=work_dir, start_shard=0)
    d1_batches = [next(fw_stream)[:, :-1] for _ in range(30)]
    d2_batches = []
    for bi in range(0, min(480, len(sft_samples)), 16):
        blk_items = sft_samples[bi : bi + 16]
        t_b = torch.full((len(blk_items), 512), tok.eos_token_id, dtype=torch.long)
        for j, (ii, _) in enumerate(blk_items):
            L_j = min(len(ii), 512)
            t_b[j, :L_j] = torch.tensor(ii[:L_j], dtype=torch.long)
        d2_batches.append(t_b)

    model.record_layer0_stats_from_batches(d1_batches, device, slot=1)
    model.record_layer0_stats_from_batches(d2_batches, device, slot=2)
    trainable_b2 = model.freeze_and_activate_phase2()
    print(f"  [Fisher Gate] Backbone + Bank 1 FROZEN! Bank 2 unlocked ({trainable_b2/1e6:.2f}M trainable, aux_loss=0.0)", flush=True)

    b2_params = [p for p in model.parameters() if p.requires_grad]
    opt_sft = torch.optim.AdamW(b2_params, lr=1.5e-4, betas=(0.9, 0.95), weight_decay=0.05, fused=True)
    sft_bs = 16
    sft_accum = 2
    total_sft_steps = (len(sft_samples) // (sft_bs * sft_accum)) * args.sft_epochs
    sched_sft = torch.optim.lr_scheduler.CosineAnnealingLR(opt_sft, T_max=max(1, total_sft_steps))

    t_sft = time.time()
    sft_step = 0
    for ep in range(1, args.sft_epochs + 1):
        perm = torch.randperm(len(sft_samples)).tolist()
        model.train()
        opt_sft.zero_grad(set_to_none=True)
        acc_loss, acc_cnt = 0.0, 0
        for s_idx in range(0, len(perm) - sft_bs, sft_bs):
            batch_items = [sft_samples[perm[j]] for j in range(s_idx, s_idx + sft_bs)]
            max_l = max(len(x[0]) for x in batch_items)
            max_l = min(args.seq_len + 1, ((max_l + 31) // 32) * 32 + 1)
            inp_t = torch.full((sft_bs, max_l - 1), tok.eos_token_id, dtype=torch.long)
            lbl_t = torch.full((sft_bs, max_l - 1), -100, dtype=torch.long)
            for bi, (ii, ll) in enumerate(batch_items):
                L_i = min(len(ii) - 1, max_l - 1)
                inp_t[bi, :L_i] = torch.tensor(ii[:L_i], dtype=torch.long)
                lbl_t[bi, :L_i] = torch.tensor(ll[1 : L_i + 1], dtype=torch.long)
            inp_t, lbl_t = inp_t.to(device, non_blocking=True), lbl_t.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, _ = model(inp_t, force_bank=2)
                ce = F.cross_entropy(logits.float().reshape(-1, vocab_size), lbl_t.reshape(-1), ignore_index=-100)
                loss = ce / sft_accum
            loss.backward()
            acc_loss += ce.item() / sft_accum
            acc_cnt += 1

            if acc_cnt == sft_accum:
                torch.nn.utils.clip_grad_norm_(b2_params, 1.0)
                opt_sft.step()
                sched_sft.step()
                opt_sft.zero_grad(set_to_none=True)
                sft_step += 1
                if sft_step % 100 == 0:
                    print(f"[SchemaIso SFT] ep={ep}/{args.sft_epochs} step={sft_step}/{total_sft_steps} loss={acc_loss:.4f}", flush=True)
                    (work_dir / "progress.json").write_text(json.dumps({
                        "stage": "schema_iso_sft", "epoch": ep, "step": sft_step,
                        "total_sft_steps": total_sft_steps, "loss": round(acc_loss, 4),
                    }, indent=2))
                acc_loss, acc_cnt = 0.0, 0

    print(f"[Stage 2 Complete] Schema-Isolated SFT finished in {(time.time()-t_sft)/3600:.2f}h", flush=True)
    final_path = work_dir / "final_schema_iso_chat.pt"
    torch.save({"model": model.state_dict(), "config": model.config, "tokens_seen": tokens_seen}, final_path)
    export_hf_bundle(model, tok, work_dir / "hf_export", tokens_seen)

    # === LIVE O(1) RECURRENT CHAT EVAL (STRICTLY TASK-ID-FREE FISHER ROUTING!) ===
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
        g_ids, g2_gate = model.generate_recurrent(
            p_ids, max_new_tokens=160, temperature=0.7, top_p=0.9,
            eos_id=tok.eos_token_id, stop_ids=[im_end], device=device, force_bank=0,
        )
        reply = tok.decode(g_ids).strip()
        eval_transcripts.append({"prompt": prompt, "bank2_fisher_gate": g2_gate, "response": reply})
        print(f"\n[USER] {prompt}\n[SNCE-10B-SchemaIso | g2={g2_gate}] {reply}", flush=True)

    (work_dir / "chat_eval.json").write_text(json.dumps(eval_transcripts, indent=2), encoding="utf-8")
    (work_dir / "progress.json").write_text(json.dumps({
        "stage": "completed", "tokens_seen": tokens_seen,
        "final_model": str(final_path), "hf_export": str(work_dir / "hf_export"),
    }, indent=2))
    print("\n[ALL DONE] SNCE-ZeroAttention-350M-10B-Chat (Layer-0 Fisher Schema-Isolated) Complete!", flush=True)


if __name__ == "__main__":
    main()

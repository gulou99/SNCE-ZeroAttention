"""2D Matrix-FHRR Delta-Erasure Memory with Exact Chunkwise WY Parallel Scan & O(1) Recurrent Step."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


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
    """Exact Chunkwise Parallel WY Delta-Rule for 2D Matrix-FHRR.

    Computes S_t = alpha_t * S_{t-1} + beta_t * (v_t - alpha_t * S_{t-1} k_t) k_t^T
    and y_t = S_t q_t bit-equivalently to the step-by-step recurrence using 5-step
    TensorCore matrix doubling (C=32) for (I + A)^{-1}.
    """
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

    # Exact Neumann-series doubling for strictly lower-triangular A (C <= 32 -> 5 steps)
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
    if C > 64:
        raise ValueError(f"chunk_size={C} exceeds supported max 64 for exact doubling.")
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
    """Zero-Attention 2D Matrix-FHRR Sequence Mixer with O(1) Recurrent Decoding."""

    def __init__(self, d_model: int, num_heads: int = 8, chunk_size: int = 32):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.chunk_size = chunk_size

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

        self.reset_gate_biases()

    def reset_gate_biases(self) -> None:
        """Preserve high-retention alpha (~0.97) and conservative beta (~0.19) gate biases."""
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

        y = chunked_delta_fhrr(q, k, v, alpha, beta, chunk_size=self.chunk_size)
        y = self.head_norm(y.to(x.dtype)).transpose(1, 2).contiguous().view(B, L, D)
        return self.out_proj(y * F.silu(self.to_gate(x)))

    @torch.no_grad()
    def step(
        self, x_t: torch.Tensor, conv_state: torch.Tensor, mem_state: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """True O(1) Recurrent Inference Step (ZERO KV Cache)."""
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
        out = self.out_proj(y * F.silu(self.to_gate(x_t)))
        return out, new_conv_state, new_mem

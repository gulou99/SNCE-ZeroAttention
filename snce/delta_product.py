"""DeltaProduct + Gated DeltaNet-2 Decoupled Erase/Write 2D Matrix Memory.

Upgrades the single-step coupled Matrix-FHRR mixer along two 2025-2026 breakthroughs
while preserving exact Chunkwise WY parallel training and strictly O(1) zero-KV-cache
recurrent decoding:
  1. Gated DeltaNet-2 (May 2026): Decouples key-side erasure gate `b_t` (entering
     the WY interaction matrix A and prior-state erasure) from value-side write
     gate `w_t` (entering value injection `v_w = w_t * v_t`):
       S_t = alpha_t * (I - b_t * k_t k_t^T) S_{t-1} + w_t * v_t k_t^T
  2. DeltaProduct (2025): Performs `num_householder` (n_h >= 1) generalized
     Householder steps per token, lifting state transition expressivity from
     rank-1 to rank-n_h (crucial for high-density associative recall and
     multi-step symbolic state tracking) at linear O(L * n_h) complexity.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .matrix_fhrr import RMSNorm
from .kernels import fused_chunk_state_recurrence


def _prepare_working_memory_chunks(
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    erase_b: torch.Tensor,
    write_w: torch.Tensor,
    chunk_size: int = 32,
    use_triton: bool = True,
) -> Dict[str, torch.Tensor]:
    """Precompute chunkwise WY Delta-rule memory states S_before and intra-chunk u_saved in FP32.

    Supports both standard square states (D_v == D_k, eligible for SRAM-fused Triton recurrence)
    and rectangular KDA grouped-channel-decay states (D_v = dh // G, D_k = dh) bit-equivalently!
    """
    with torch.amp.autocast(device_type=k.device.type, enabled=False):
        k = k.float()
        v = v.float()
        alpha = alpha.float()
        erase_b = erase_b.float()
        write_w = write_w.float()

        B, H, L, D_k = k.shape
        D_v = v.size(-1)
        pad_len = (chunk_size - (L % chunk_size)) % chunk_size
        if pad_len > 0:
            k = F.pad(k, (0, 0, 0, pad_len))
            v = F.pad(v, (0, 0, 0, pad_len))
            alpha = F.pad(alpha, (0, pad_len), value=1.0)
            erase_b = F.pad(erase_b, (0, pad_len), value=0.0)
            write_w = F.pad(write_w, (0, pad_len), value=0.0)

        L_pad = k.shape[2]
        num_chunks = L_pad // chunk_size
        C = chunk_size
        if C > 64:
            raise ValueError(f"chunk_size={C} exceeds supported max 64 for exact doubling.")

        k_c = k.view(B, H, num_chunks, C, D_k)
        v_c = v.view(B, H, num_chunks, C, D_v)
        a_c = alpha.view(B, H, num_chunks, C)
        b_c = erase_b.view(B, H, num_chunks, C)
        w_c = write_w.view(B, H, num_chunks, C)

        log_a = torch.log(a_c.clamp(min=1e-5))
        g = torch.cumsum(log_a, dim=-1)
        tril_mask = torch.tril(torch.ones(C, C, device=k.device, dtype=torch.bool))
        strict_tril = torch.tril(torch.ones(C, C, device=k.device, dtype=torch.bool), diagonal=-1)
        decay_mat = torch.exp((g.unsqueeze(-1) - g.unsqueeze(-2)).clamp(max=0.0)).masked_fill(~tril_mask, 0.0)

        k_b = k_c * b_c.unsqueeze(-1)
        v_w = v_c * w_c.unsqueeze(-1)

        kk = torch.matmul(k_b, k_c.transpose(-1, -2))
        A = (kk * decay_mat).masked_fill(~strict_tril, 0.0)

        eye_C = torch.eye(C, device=k.device, dtype=torch.float32).view(1, 1, 1, C, C)
        X = -A
        T = eye_C + X
        if C > 2:
            X = torch.matmul(X, X)
            T = torch.matmul(T, eye_C + X)
        if C > 4:
            X = torch.matmul(X, X)
            T = torch.matmul(T, eye_C + X)
        if C > 8:
            X = torch.matmul(X, X)
            T = torch.matmul(T, eye_C + X)
        if C > 16:
            X = torch.matmul(X, X)
            T = torch.matmul(T, eye_C + X)
        if C > 32:
            X = torch.matmul(X, X)
            T = torch.matmul(T, eye_C + X)

        U_c = torch.matmul(T, v_w)
        Wg_c = torch.matmul(T, k_b * torch.exp(g).unsqueeze(-1))

        if use_triton:
            S_before, S_last, u_saved = fused_chunk_state_recurrence(k_c, U_c, Wg_c, g)
        else:
            S = torch.zeros(B, H, D_v, D_k, device=k.device, dtype=torch.float32)
            S_before_list = []
            u_list = []
            for c_idx in range(num_chunks):
                S_before_list.append(S)
                k_i = k_c[:, :, c_idx]
                u_raw = U_c[:, :, c_idx]
                wg_i = Wg_c[:, :, c_idx]

                u_i = u_raw - torch.matmul(wg_i, S.transpose(-1, -2))
                u_list.append(u_i)

                g_last = g[:, :, c_idx, -1:]
                decay_to_end = torch.exp((g_last - g[:, :, c_idx]).clamp(max=0.0)).unsqueeze(-1)
                S = torch.exp(g_last).unsqueeze(-1) * S + torch.matmul((u_i * decay_to_end).transpose(-1, -2), k_i)
            S_before = torch.stack(S_before_list, dim=2)
            S_last = S
            u_saved = torch.stack(u_list, dim=2)

        return {
            "S_before": S_before,   # (B, H, num_chunks, D_v, D_k)
            "S_last": S_last,       # (B, H, D_v, D_k) exact state at L-1
            "u_saved": u_saved,     # (B, H, num_chunks, C, D_v)
            "k_c": k_c,
            "decay_mat": decay_mat,
            "exp_g": torch.exp(g).unsqueeze(-1),
            "pad_len": pad_len,
            "orig_len": L,
            "chunk_size": C,
            "num_chunks": num_chunks,
        }


def read_working_memory_chunks(q: torch.Tensor, cache: Dict[str, torch.Tensor]) -> torch.Tensor:
    """Zero-loop parallel associative read y_t = S_t @ q_t from precomputed working memory cache."""
    with torch.amp.autocast(device_type=q.device.type, enabled=False):
        q = q.float()
        B, H, L, D = q.shape
        pad_len = int(cache["pad_len"])
        if pad_len > 0:
            q = F.pad(q, (0, 0, 0, pad_len))
        num_chunks = int(cache["num_chunks"])
        C = int(cache["chunk_size"])
        q_c = q.view(B, H, num_chunks, C, D)

        y_prior = cache["exp_g"] * torch.matmul(q_c, cache["S_before"].transpose(-1, -2))
        q_k = torch.matmul(q_c, cache["k_c"].transpose(-1, -2)) * cache["decay_mat"]
        y_local = torch.matmul(q_k, cache["u_saved"])
        D_v = cache["u_saved"].size(-1)
        y = (y_prior + y_local).reshape(B, H, num_chunks * C, D_v)
        return y[:, :, : int(cache["orig_len"]), :]


def chunked_delta_rule_decoupled(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    erase_b: torch.Tensor,
    write_w: torch.Tensor,
    chunk_size: int = 32,
) -> torch.Tensor:
    """Exact Chunkwise Parallel WY Delta-Rule with Decoupled Erase (b) & Write (w) Gates (true FP32).

    Computes bit-equivalently to the step recurrence:
        S_prev = alpha_t * S_{t-1}
        u_t    = write_w_t * v_t - erase_b_t * (S_prev @ k_t)
        S_t    = S_prev + u_t @ k_t^T
        y_t    = S_t @ q_t
    """
    cache = _prepare_working_memory_chunks(k, v, alpha, erase_b, write_w, chunk_size=chunk_size)
    return read_working_memory_chunks(q, cache)


class DeltaProductMixer(nn.Module):
    """Zero-Attention DeltaProduct + Decoupled Gated DeltaNet-2 Sequence Mixer.

    When num_householder=1 and decoupled=False, reduces to standard Matrix-FHRR.
    When num_householder=2 and decoupled=True, performs 2 generalized Householder
    steps per token with independent erase (b) and write (w) gates, yielding
    rank-2 state transitions while keeping strictly O(1) inference memory.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int = 8,
        chunk_size: int = 32,
        num_householder: int = 2,
        decoupled_gates: bool = True,
        max_erase: float = 0.95,
        max_write: float = 1.0,
        num_decay_groups: int = 1,
        use_triton: bool = True,
    ):
        super().__init__()
        assert d_model % num_heads == 0
        assert num_householder >= 1
        assert (d_model // num_heads) % num_decay_groups == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.num_decay_groups = num_decay_groups
        self.group_v_dim = self.head_dim // num_decay_groups
        self.use_triton = use_triton
        # Smaller chunk size when n_h > 1 keeps WY inverse well-conditioned and prevents grad explosion
        self.chunk_size = min(chunk_size, 16) if num_householder > 1 else chunk_size
        self.num_householder = num_householder
        self.decoupled_gates = decoupled_gates
        self.max_erase = max_erase
        self.max_write = max_write

        self.conv = nn.Conv1d(d_model, d_model, kernel_size=4, padding=3, groups=d_model)
        self.to_q = nn.Linear(d_model, d_model, bias=False)
        # Produce n_h keys & values per token for rank-n_h Householder product transitions
        self.to_k = nn.Linear(d_model, d_model * num_householder, bias=False)
        self.to_v = nn.Linear(d_model, d_model * num_householder, bias=False)

        self.to_alpha = nn.Linear(d_model, num_heads * num_decay_groups, bias=True)
        self.to_erase = nn.Linear(d_model, num_heads * num_householder, bias=True)
        self.to_write = (
            nn.Linear(d_model, num_heads * num_householder, bias=True)
            if decoupled_gates
            else None
        )

        self.to_gate = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_norm = RMSNorm(self.head_dim)
        self.head_norm = RMSNorm(self.head_dim)

        self.reset_gate_biases()

    def reset_gate_biases(self) -> None:
        """Preserve calibrated retention/erase/write gate biases (multi-timescale when G > 1)."""
        if self.num_decay_groups == 1:
            nn.init.constant_(self.to_alpha.bias, 3.5)
        else:
            # KDA-inspired multi-timescale decay spectrum per head: fast syntax -> persistent entity memory!
            with torch.no_grad():
                grid = torch.linspace(1.5, 4.8, self.num_decay_groups, device=self.to_alpha.bias.device)
                self.to_alpha.bias.copy_(grid.repeat(self.num_heads))
        nn.init.constant_(self.to_erase.bias, -1.0)
        if self.to_write is not None:
            nn.init.constant_(self.to_write.bias, -0.5)

    def forward(self, x: torch.Tensor, return_cache: bool = False):
        B, L, D = x.shape
        H, dh, nh, G = self.num_heads, self.head_dim, self.num_householder, self.num_decay_groups
        dv = self.group_v_dim
        c = F.silu(self.conv(x.transpose(1, 2))[:, :, :L].transpose(1, 2))

        q_tok = F.normalize(self.to_q(c).view(B, L, H, dh).float(), p=2, dim=-1)  # (B, L, H, dh)
        k_all = F.normalize(self.to_k(c).view(B, L, nh, H, dh).float(), p=2, dim=-1)  # (B, L, nh, H, dh)
        v_all = self.v_norm(self.to_v(c).view(B, L, nh, H, dh)).float()

        alpha_tok = torch.sigmoid(self.to_alpha(c).float()).clamp(min=0.05, max=0.999).view(B, L, H, G)
        erase_all = self.max_erase * torch.sigmoid(self.to_erase(c).view(B, L, nh, H).float())
        if self.decoupled_gates and self.to_write is not None:
            write_all = self.max_write * torch.sigmoid(self.to_write(c).view(B, L, nh, H).float())
        else:
            write_all = erase_all

        if G == 1:
            alpha_h = alpha_tok.squeeze(-1)  # (B, L, H)
            if nh == 1:
                q_seq = q_tok.transpose(1, 2)
                k_seq = k_all[:, :, 0].transpose(1, 2)
                v_seq = v_all[:, :, 0].transpose(1, 2)
                a_seq = alpha_h.transpose(1, 2)
                b_seq = erase_all[:, :, 0].transpose(1, 2)
                w_seq = write_all[:, :, 0].transpose(1, 2)
                cache = _prepare_working_memory_chunks(k_seq, v_seq, a_seq, b_seq, w_seq, chunk_size=self.chunk_size, use_triton=self.use_triton)
                cache["num_householder"] = 1
                cache["num_decay_groups"] = 1
                y = read_working_memory_chunks(q_seq, cache)
            else:
                q_exp = q_tok.unsqueeze(2).expand(B, L, nh, H, dh).reshape(B, L * nh, H, dh).transpose(1, 2)
                k_seq = k_all.reshape(B, L * nh, H, dh).transpose(1, 2)
                v_seq = v_all.reshape(B, L * nh, H, dh).transpose(1, 2)
                a_sub = torch.ones((B, L, nh, H), device=x.device, dtype=torch.float32)
                a_sub[:, :, 0, :] = alpha_h
                a_seq = a_sub.reshape(B, L * nh, H).transpose(1, 2)
                b_seq = erase_all.reshape(B, L * nh, H).transpose(1, 2)
                w_seq = write_all.reshape(B, L * nh, H).transpose(1, 2)
                cache = _prepare_working_memory_chunks(k_seq, v_seq, a_seq, b_seq, w_seq, chunk_size=self.chunk_size, use_triton=self.use_triton)
                cache["num_householder"] = nh
                cache["num_decay_groups"] = 1
                y_full = read_working_memory_chunks(q_exp, cache)
                y = y_full[:, :, nh - 1 :: nh, :]
        else:
            # KDA Grouped Channel-Wise Decay: H*G effective value-group heads, IDENTICAL O(1) total state size!
            HG = H * G
            q_g = q_tok.unsqueeze(3).expand(B, L, H, G, dh).reshape(B, L, HG, dh)
            k_g = k_all.unsqueeze(4).expand(B, L, nh, H, G, dh).reshape(B, L, nh, HG, dh)
            v_g = v_all.view(B, L, nh, H, G, dv).reshape(B, L, nh, HG, dv)
            b_g = erase_all.unsqueeze(4).expand(B, L, nh, H, G).reshape(B, L, nh, HG)
            w_g = write_all.unsqueeze(4).expand(B, L, nh, H, G).reshape(B, L, nh, HG)
            a_g = alpha_tok.reshape(B, L, HG)

            if nh == 1:
                cache = _prepare_working_memory_chunks(
                    k_g[:, :, 0].transpose(1, 2), v_g[:, :, 0].transpose(1, 2),
                    a_g.transpose(1, 2), b_g[:, :, 0].transpose(1, 2), w_g[:, :, 0].transpose(1, 2),
                    chunk_size=self.chunk_size, use_triton=self.use_triton,
                )
                cache["num_householder"] = 1
                cache["num_decay_groups"] = G
                y_g = read_working_memory_chunks(q_g.transpose(1, 2), cache)  # (B, H*G, L, dv)
            else:
                q_exp = q_g.unsqueeze(2).expand(B, L, nh, HG, dh).reshape(B, L * nh, HG, dh).transpose(1, 2)
                a_sub = torch.ones((B, L, nh, HG), device=x.device, dtype=torch.float32)
                a_sub[:, :, 0, :] = a_g
                cache = _prepare_working_memory_chunks(
                    k_g.reshape(B, L * nh, HG, dh).transpose(1, 2),
                    v_g.reshape(B, L * nh, HG, dv).transpose(1, 2),
                    a_sub.reshape(B, L * nh, HG).transpose(1, 2),
                    b_g.reshape(B, L * nh, HG).transpose(1, 2),
                    w_g.reshape(B, L * nh, HG).transpose(1, 2),
                    chunk_size=self.chunk_size, use_triton=self.use_triton,
                )
                cache["num_householder"] = nh
                cache["num_decay_groups"] = G
                y_full = read_working_memory_chunks(q_exp, cache)
                y_g = y_full[:, :, nh - 1 :: nh, :]
            # Fold grouped value channels back to (B, H, L, dh) & reshape S_last cleanly to (B, H, dh, dh)
            y = y_g.view(B, H, G, L, dv).permute(0, 1, 3, 2, 4).contiguous().view(B, H, L, dh)
            cache["S_last"] = cache["S_last"].view(B, H, G, dv, dh).reshape(B, H, dh, dh)

        y = self.head_norm(y.to(x.dtype)).transpose(1, 2).contiguous().view(B, L, D)
        out = self.out_proj(y * F.silu(self.to_gate(x)))
        if return_cache:
            return out, cache
        return out

    @torch.no_grad()
    def step(
        self, x_t: torch.Tensor, conv_state: torch.Tensor, mem_state: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Strictly O(1) zero-KV-cache recurrent decoding step (exact match to forward for G >= 1)."""
        B, D = x_t.shape
        H, dh, nh, G = self.num_heads, self.head_dim, self.num_householder, self.num_decay_groups
        dv = self.group_v_dim

        win = torch.cat([conv_state, x_t.unsqueeze(-1)], dim=-1)
        new_conv_state = win[:, :, 1:].contiguous()
        w_conv = self.conv.weight.squeeze(1)
        c = F.silu((win * w_conv.unsqueeze(0)).sum(dim=-1) + self.conv.bias.unsqueeze(0))

        q = F.normalize(self.to_q(c).view(B, H, dh).float(), p=2, dim=-1)
        k_all = F.normalize(self.to_k(c).view(B, nh, H, dh).float(), p=2, dim=-1)
        v_all = self.v_norm(self.to_v(c).view(B, nh, H, dh)).float()
        alpha = torch.sigmoid(self.to_alpha(c).float()).clamp(min=0.05, max=0.999)
        erase_all = self.max_erase * torch.sigmoid(self.to_erase(c).view(B, nh, H).float())
        if self.decoupled_gates and self.to_write is not None:
            write_all = self.max_write * torch.sigmoid(self.to_write(c).view(B, nh, H).float())
        else:
            write_all = erase_all

        if G == 1:
            alpha_v = alpha.view(B, H, 1, 1)
            S = mem_state
            for m in range(nh):
                S_prev = alpha_v * S if m == 0 else S
                k_m = k_all[:, m]
                v_m = v_all[:, m]
                b_m = erase_all[:, m].unsqueeze(-1)
                w_m = write_all[:, m].unsqueeze(-1)
                sk = torch.einsum("bhdj,bhj->bhd", S_prev, k_m)
                u_m = w_m * v_m - b_m * sk
                S = S_prev + torch.einsum("bhd,bhj->bhdj", u_m, k_m)
            y = torch.einsum("bhdj,bhj->bhd", S, q)
            new_mem = S
        else:
            # Exact grouped channel decay in-place on identical (B, H, dh, dh) state tensor!
            alpha_g = alpha.view(B, H, G, 1, 1)
            S_g = mem_state.view(B, H, G, dv, dh)
            for m in range(nh):
                S_prev = alpha_g * S_g if m == 0 else S_g
                k_m = k_all[:, m]                          # (B, H, dh)
                v_m = v_all[:, m].view(B, H, G, dv)        # (B, H, G, dv)
                b_m = erase_all[:, m].view(B, H, 1, 1)
                w_m = write_all[:, m].view(B, H, 1, 1)
                sk = torch.einsum("bhgdj,bhj->bhgd", S_prev, k_m)
                u_m = w_m * v_m - b_m * sk
                S_g = S_prev + torch.einsum("bhgd,bhj->bhgdj", u_m, k_m)
            y = torch.einsum("bhgdj,bhj->bhgd", S_g, q).reshape(B, H, dh)
            new_mem = S_g.reshape(B, H, dh, dh)

        y = self.head_norm(y.to(x_t.dtype)).reshape(B, D)
        out = self.out_proj(y * F.silu(self.to_gate(x_t)))
        return out, new_conv_state, new_mem

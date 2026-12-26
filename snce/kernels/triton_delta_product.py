"""Fused 2D-Tiled Triton Chunkwise WY DeltaProduct Kernel (P1-2 + Phase 7A) with PyTorch Fallback.

Fuses the HBM-heavy inter-chunk state recurrence of `DeltaProductMixer` into on-chip SRAM
registers via Triton on Linux/CUDA GPUs across ALL head dimensions (d_head = 16..256!):
  - Standard single-tile path (`DV * DK <= 4096`, e.g. `d_head <= 64`): keeps full `(DV, DK)`
    state S in SRAM registers for one `(batch, head)` block.
  - Phase 7A 2D Value-Tiled path (`DV * DK > 4096`, e.g. `d_head = 128` or `256` used in
    417M / 1.5B / 7B foundation models!): exploits the exact mathematical separability of
    `u_i[:, dv] = u_raw[:, dv] - wg_i @ S[dv, :]^T` along the value axis `DV`. Launches
    `grid = (BH, NT)` blocks of tile height `BDV = 32` (`32 x 128` FP32 state = only 16 KB
    SRAM, well inside RTX 6000 Ada's 101 KB hardware limit!) with 100% deterministic tile
    reduction in backward (zero atomic races!).

When Triton is unavailable (CPU or Windows), falls back bit-equivalently to true-FP32 PyTorch.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False


def triton_available(device: torch.device) -> bool:
    return HAS_TRITON and device.type == "cuda"


if HAS_TRITON:

    @triton.jit
    def _chunk_state_recurrence_tiled_fwd_kernel(
        K_ptr,         # (BH, NC, C, DK) fp32
        U_raw_ptr,     # (BH, NC, C, DV) fp32
        WG_ptr,        # (BH, NC, C, DK) fp32
        G_ptr,         # (BH, NC, C) fp32
        S_bef_ptr,     # (BH, NC, DV, DK) fp32 output
        S_last_ptr,    # (BH, DV, DK) fp32 output
        U_out_ptr,     # (BH, NC, C, DV) fp32 output
        S_init_ptr,    # (BH, DV, DK) fp32 optional initial state
        NC,
        C: tl.constexpr,
        BDV: tl.constexpr,
        DK: tl.constexpr,
        HAS_INIT: tl.constexpr,
        stride_k_bh, stride_k_nc, stride_k_c, stride_k_d,
        stride_u_bh, stride_u_nc, stride_u_c, stride_u_d,
        stride_g_bh, stride_g_nc, stride_g_c,
        stride_sb_bh, stride_sb_nc, stride_sb_dv, stride_sb_dk,
        stride_sl_bh, stride_sl_dv, stride_sl_dk,
    ):
        """2D Value-Tiled SRAM-resident inter-chunk forward recurrence (supports d_head up to 256 & streaming S_init!)."""
        bh = tl.program_id(0)
        tv = tl.program_id(1)
        offs_c = tl.arange(0, C)
        offs_dv = tv * BDV + tl.arange(0, BDV)
        offs_dk = tl.arange(0, DK)

        if HAS_INIT:
            si_ptrs = (
                S_init_ptr
                + bh * stride_sl_bh
                + offs_dv[:, None] * stride_sl_dv
                + offs_dk[None, :] * stride_sl_dk
            )
            S = tl.load(si_ptrs)
        else:
            S = tl.zeros((BDV, DK), dtype=tl.float32)

        for nc in range(0, NC):
            sb_ptrs = (
                S_bef_ptr
                + bh * stride_sb_bh
                + nc * stride_sb_nc
                + offs_dv[:, None] * stride_sb_dv
                + offs_dk[None, :] * stride_sb_dk
            )
            tl.store(sb_ptrs, S)

            base_ck = bh * stride_k_bh + nc * stride_k_nc + offs_c[:, None] * stride_k_c + offs_dk[None, :] * stride_k_d
            base_cv = bh * stride_u_bh + nc * stride_u_nc + offs_c[:, None] * stride_u_c + offs_dv[None, :] * stride_u_d
            k_i = tl.load(K_ptr + base_ck)          # (C, DK)
            wg_i = tl.load(WG_ptr + base_ck)        # (C, DK)
            u_raw = tl.load(U_raw_ptr + base_cv)    # (C, BDV)

            # u_i = u_raw - wg_i @ S^T : (C, DK) @ (DK, BDV) -> (C, BDV)
            u_i = u_raw - tl.dot(wg_i, tl.trans(S), allow_tf32=False)
            tl.store(U_out_ptr + base_cv, u_i)

            g_base = bh * stride_g_bh + nc * stride_g_nc
            g_i = tl.load(G_ptr + g_base + offs_c * stride_g_c)
            g_last = tl.load(G_ptr + g_base + (C - 1) * stride_g_c)

            diff_g = tl.minimum(g_last - g_i, 0.0)
            decay_to_end = tl.exp(diff_g)[:, None]
            u_dec = u_i * decay_to_end

            # S = exp(g_last) * S + u_dec^T @ k_i : (BDV, C) @ (C, DK) -> (BDV, DK)
            S = tl.exp(g_last) * S + tl.dot(tl.trans(u_dec), k_i, allow_tf32=False)

        sl_ptrs = (
            S_last_ptr
            + bh * stride_sl_bh
            + offs_dv[:, None] * stride_sl_dv
            + offs_dk[None, :] * stride_sl_dk
        )
        tl.store(sl_ptrs, S)

    @triton.jit
    def _chunk_state_recurrence_tiled_bwd_kernel(
        K_ptr,           # (BH, NC, C, DK)
        WG_ptr,          # (BH, NC, C, DK)
        G_ptr,           # (BH, NC, C)
        S_bef_ptr,       # (BH, NC, DV, DK)
        U_saved_ptr,     # (BH, NC, C, DV)
        dS_bef_ptr,      # (BH, NC, DV, DK)
        dU_out_ptr,      # (BH, NC, C, DV)
        dS_last_ptr,     # (BH, DV, DK)
        dK_part_ptr,     # (BH, NT, NC, C, DK) deterministic partial grad wrt k_c
        dU_raw_ptr,      # (BH, NC, C, DV) exact full grad wrt U_c
        dWG_part_ptr,    # (BH, NT, NC, C, DK) deterministic partial grad wrt Wg_c
        dG_part_ptr,     # (BH, NT, NC, C) deterministic partial grad wrt g
        dS_init_ptr,     # (BH, DV, DK) optional grad wrt S_init
        NC,
        C: tl.constexpr,
        BDV: tl.constexpr,
        DK: tl.constexpr,
        HAS_INIT: tl.constexpr,
        stride_k_bh, stride_k_nc, stride_k_c, stride_k_d,
        stride_u_bh, stride_u_nc, stride_u_c, stride_u_d,
        stride_g_bh, stride_g_nc, stride_g_c,
        stride_sb_bh, stride_sb_nc, stride_sb_dv, stride_sb_dk,
        stride_sl_bh, stride_sl_dv, stride_sl_dk,
        stride_dkp_bh, stride_dkp_nt, stride_dkp_nc, stride_dkp_c, stride_dkp_d,
        stride_dgp_bh, stride_dgp_nt, stride_dgp_nc, stride_dgp_c,
    ):
        """2D Value-Tiled deterministic reverse-mode recurrence (zero atomics, supports d_head up to 256!)."""
        bh = tl.program_id(0)
        tv = tl.program_id(1)
        offs_c = tl.arange(0, C)
        offs_dv = tv * BDV + tl.arange(0, BDV)
        offs_dk = tl.arange(0, DK)

        sl_ptrs = (
            dS_last_ptr
            + bh * stride_sl_bh
            + offs_dv[:, None] * stride_sl_dv
            + offs_dk[None, :] * stride_sl_dk
        )
        dS = tl.load(sl_ptrs)  # (BDV, DK)

        for rev in range(0, NC):
            nc = NC - 1 - rev
            base_ck = bh * stride_k_bh + nc * stride_k_nc + offs_c[:, None] * stride_k_c + offs_dk[None, :] * stride_k_d
            base_cv = bh * stride_u_bh + nc * stride_u_nc + offs_c[:, None] * stride_u_c + offs_dv[None, :] * stride_u_d
            base_dkp = (
                bh * stride_dkp_bh
                + tv * stride_dkp_nt
                + nc * stride_dkp_nc
                + offs_c[:, None] * stride_dkp_c
                + offs_dk[None, :] * stride_dkp_d
            )
            sb_ptrs = (
                S_bef_ptr
                + bh * stride_sb_bh
                + nc * stride_sb_nc
                + offs_dv[:, None] * stride_sb_dv
                + offs_dk[None, :] * stride_sb_dk
            )
            dsb_ptrs = (
                dS_bef_ptr
                + bh * stride_sb_bh
                + nc * stride_sb_nc
                + offs_dv[:, None] * stride_sb_dv
                + offs_dk[None, :] * stride_sb_dk
            )

            k_i = tl.load(K_ptr + base_ck)          # (C, DK)
            wg_i = tl.load(WG_ptr + base_ck)        # (C, DK)
            u_i = tl.load(U_saved_ptr + base_cv)    # (C, BDV)
            S_prev = tl.load(sb_ptrs)               # (BDV, DK)
            dS_bef_in = tl.load(dsb_ptrs)           # (BDV, DK)
            dU_in = tl.load(dU_out_ptr + base_cv)   # (C, BDV)

            g_base = bh * stride_g_bh + nc * stride_g_nc
            g_i = tl.load(G_ptr + g_base + offs_c * stride_g_c)
            g_last = tl.load(G_ptr + g_base + (C - 1) * stride_g_c)
            exp_gl = tl.exp(g_last)
            diff_g = g_last - g_i
            clamped_mask = diff_g <= 0.0
            decay_to_end = tl.exp(tl.minimum(diff_g, 0.0))
            u_dec = u_i * decay_to_end[:, None]     # (C, BDV)

            # du_dec = k_i @ dS^T : (C, DK) @ (DK, BDV) -> (C, BDV)
            # dk_i   = u_dec @ dS : (C, BDV) @ (BDV, DK) -> (C, DK)
            du_dec = tl.dot(k_i, tl.trans(dS), allow_tf32=False)
            dk_i = tl.dot(u_dec, dS, allow_tf32=False)
            tl.store(dK_part_ptr + base_dkp, dk_i)

            d_decay = tl.sum(du_dec * u_i, axis=1)
            d_diff = tl.where(clamped_mask, d_decay * decay_to_end, 0.0)
            dg_i = -d_diff
            dg_last_extra = tl.sum(dS * S_prev) * exp_gl + tl.sum(d_diff)
            dg_i = dg_i + tl.where(offs_c == (C - 1), dg_last_extra, 0.0)
            dgp_ptrs = (
                dG_part_ptr
                + bh * stride_dgp_bh
                + tv * stride_dgp_nt
                + nc * stride_dgp_nc
                + offs_c * stride_dgp_c
            )
            tl.store(dgp_ptrs, dg_i)

            dU_tot = dU_in + du_dec * decay_to_end[:, None]  # (C, BDV)
            tl.store(dU_raw_ptr + base_cv, dU_tot)

            # dwg_i = -dU_tot @ S_prev : (C, BDV) @ (BDV, DK) -> (C, DK)
            dwg_i = -tl.dot(dU_tot, S_prev, allow_tf32=False)
            tl.store(dWG_part_ptr + base_dkp, dwg_i)

            # dS = dS_bef_in + exp_gl * dS - dU_tot^T @ wg_i : (BDV, C) @ (C, DK) -> (BDV, DK)
            dS = dS_bef_in + exp_gl * dS - tl.dot(tl.trans(dU_tot), wg_i, allow_tf32=False)

        if HAS_INIT:
            dsi_ptrs = (
                dS_init_ptr
                + bh * stride_sl_bh
                + offs_dv[:, None] * stride_sl_dv
                + offs_dk[None, :] * stride_sl_dk
            )
            tl.store(dsi_ptrs, dS)


def _select_bdv_tile(dv: int, dk: int, c: int = 16) -> int:
    """Pick largest power-of-2 value tile BDV <= dv that stays strictly below 101 KB SMEM in BOTH fwd & bwd."""
    bdv = min(dv, 64)
    # In backward, SMEM holds (C, DK), (C, BDV), (BDV, DK) tiles; keep total working set small!
    max_s_elems = 2048 if (c >= 32 and dk >= 128) else 4096
    while bdv > 16 and (bdv * dk > max_s_elems):
        bdv //= 2
    return bdv


class _TritonChunkStateRecurrence(torch.autograd.Function):
    """Autograd wrapper around the 2D-Tiled SRAM-fused Triton chunk state recurrence (fwd + exact bwd)."""

    @staticmethod
    def forward(
        ctx,
        k_c: torch.Tensor,
        U_c: torch.Tensor,
        Wg_c: torch.Tensor,
        g: torch.Tensor,
        S_init: Optional[torch.Tensor] = None,
    ):
        B, H, NC, C, DK = k_c.shape
        DV = U_c.size(-1)
        BH = B * H
        BDV = _select_bdv_tile(DV, DK, C)
        NT = DV // BDV
        has_init = S_init is not None

        k_flat = k_c.contiguous().view(BH, NC, C, DK)
        u_flat = U_c.contiguous().view(BH, NC, C, DV)
        wg_flat = Wg_c.contiguous().view(BH, NC, C, DK)
        g_flat = g.contiguous().view(BH, NC, C)

        S_bef = torch.empty((BH, NC, DV, DK), device=k_c.device, dtype=torch.float32)
        S_last = torch.empty((BH, DV, DK), device=k_c.device, dtype=torch.float32)
        u_saved = torch.empty((BH, NC, C, DV), device=k_c.device, dtype=torch.float32)
        S_init_flat = S_init.contiguous().to(torch.float32).view(BH, DV, DK) if has_init else S_last

        fwd_stages = 2 if (DK <= 128) else 1
        _chunk_state_recurrence_tiled_fwd_kernel[(BH, NT)](
            k_flat, u_flat, wg_flat, g_flat, S_bef, S_last, u_saved, S_init_flat,
            NC, C=C, BDV=BDV, DK=DK, HAS_INIT=has_init,
            stride_k_bh=k_flat.stride(0), stride_k_nc=k_flat.stride(1), stride_k_c=k_flat.stride(2), stride_k_d=k_flat.stride(3),
            stride_u_bh=u_flat.stride(0), stride_u_nc=u_flat.stride(1), stride_u_c=u_flat.stride(2), stride_u_d=u_flat.stride(3),
            stride_g_bh=g_flat.stride(0), stride_g_nc=g_flat.stride(1), stride_g_c=g_flat.stride(2),
            stride_sb_bh=S_bef.stride(0), stride_sb_nc=S_bef.stride(1), stride_sb_dv=S_bef.stride(2), stride_sb_dk=S_bef.stride(3),
            stride_sl_bh=S_last.stride(0), stride_sl_dv=S_last.stride(1), stride_sl_dk=S_last.stride(2),
            num_stages=fwd_stages,
        )
        ctx.save_for_backward(k_flat, wg_flat, g_flat, S_bef, u_saved)
        ctx.meta = (B, H, NC, C, DV, DK, BDV, NT, has_init)
        return S_bef.view(B, H, NC, DV, DK), S_last.view(B, H, DV, DK), u_saved.view(B, H, NC, C, DV)

    @staticmethod
    def backward(ctx, grad_S_bef: torch.Tensor, grad_S_last: torch.Tensor, grad_u_saved: torch.Tensor):
        k_flat, wg_flat, g_flat, S_bef, u_saved = ctx.saved_tensors
        B, H, NC, C, DV, DK, BDV, NT, has_init = ctx.meta
        BH = B * H

        dSb = (
            torch.zeros((BH, NC, DV, DK), device=k_flat.device, dtype=torch.float32)
            if grad_S_bef is None
            else grad_S_bef.contiguous().view(BH, NC, DV, DK)
        )
        dSl = (
            torch.zeros((BH, DV, DK), device=k_flat.device, dtype=torch.float32)
            if grad_S_last is None
            else grad_S_last.contiguous().view(BH, DV, DK)
        )
        dUo = (
            torch.zeros((BH, NC, C, DV), device=k_flat.device, dtype=torch.float32)
            if grad_u_saved is None
            else grad_u_saved.contiguous().view(BH, NC, C, DV)
        )

        dK_part = torch.empty((BH, NT, NC, C, DK), device=k_flat.device, dtype=torch.float32)
        dU_raw = torch.empty_like(u_saved)
        dWG_part = torch.empty((BH, NT, NC, C, DK), device=k_flat.device, dtype=torch.float32)
        dG_part = torch.empty((BH, NT, NC, C), device=k_flat.device, dtype=torch.float32)
        dS_init_flat = torch.empty((BH, DV, DK), device=k_flat.device, dtype=torch.float32) if has_init else dSl

        # Keep backward SMEM strictly <= 66 KB (hardware limit 101 KB on Ada) for d_head=128 & 256!
        bwd_stages = 2 if (DK <= 64) else 1
        _chunk_state_recurrence_tiled_bwd_kernel[(BH, NT)](
            k_flat, wg_flat, g_flat, S_bef, u_saved, dSb, dUo, dSl,
            dK_part, dU_raw, dWG_part, dG_part, dS_init_flat,
            NC, C=C, BDV=BDV, DK=DK, HAS_INIT=has_init,
            stride_k_bh=k_flat.stride(0), stride_k_nc=k_flat.stride(1), stride_k_c=k_flat.stride(2), stride_k_d=k_flat.stride(3),
            stride_u_bh=u_saved.stride(0), stride_u_nc=u_saved.stride(1), stride_u_c=u_saved.stride(2), stride_u_d=u_saved.stride(3),
            stride_g_bh=g_flat.stride(0), stride_g_nc=g_flat.stride(1), stride_g_c=g_flat.stride(2),
            stride_sb_bh=S_bef.stride(0), stride_sb_nc=S_bef.stride(1), stride_sb_dv=S_bef.stride(2), stride_sb_dk=S_bef.stride(3),
            stride_sl_bh=dSl.stride(0), stride_sl_dv=dSl.stride(1), stride_sl_dk=dSl.stride(2),
            stride_dkp_bh=dK_part.stride(0), stride_dkp_nt=dK_part.stride(1), stride_dkp_nc=dK_part.stride(2), stride_dkp_c=dK_part.stride(3), stride_dkp_d=dK_part.stride(4),
            stride_dgp_bh=dG_part.stride(0), stride_dgp_nt=dG_part.stride(1), stride_dgp_nc=dG_part.stride(2), stride_dgp_c=dG_part.stride(3),
            num_stages=bwd_stages,
        )
        dK = dK_part[:, 0] if NT == 1 else dK_part.sum(dim=1)
        dWG = dWG_part[:, 0] if NT == 1 else dWG_part.sum(dim=1)
        dG = dG_part[:, 0] if NT == 1 else dG_part.sum(dim=1)
        return (
            dK.view(B, H, NC, C, DK),
            dU_raw.view(B, H, NC, C, DV),
            dWG.view(B, H, NC, C, DK),
            dG.view(B, H, NC, C),
            dS_init_flat.view(B, H, DV, DK) if has_init else None,
        )


def fused_chunk_state_recurrence(
    k_c: torch.Tensor,
    U_c: torch.Tensor,
    Wg_c: torch.Tensor,
    g: torch.Tensor,
    S_init: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run 2D-Tiled SRAM-fused Triton chunk state recurrence for power-of-2 C >= 16 and DV, DK in [16, 256]."""
    C, DK = k_c.size(-2), k_c.size(-1)
    DV = U_c.size(-1)
    is_pow2 = lambda n: (n > 0) and ((n & (n - 1)) == 0)
    if (
        triton_available(k_c.device)
        and is_pow2(C) and is_pow2(DV) and is_pow2(DK)
        and 16 <= C <= 64 and 16 <= DV <= 256 and 16 <= DK <= 256
        and (_select_bdv_tile(DV, DK, C) * DK <= 4096)
    ):
        return _TritonChunkStateRecurrence.apply(k_c, U_c, Wg_c, g, S_init)

    # Exact PyTorch fallback
    B, H, NC, _, _ = k_c.shape
    S = (
        torch.zeros(B, H, DV, DK, device=k_c.device, dtype=torch.float32)
        if S_init is None
        else S_init.to(device=k_c.device, dtype=torch.float32)
    )
    S_before_list, u_list = [], []
    for c_idx in range(NC):
        S_before_list.append(S)
        k_i = k_c[:, :, c_idx]
        u_raw = U_c[:, :, c_idx]
        wg_i = Wg_c[:, :, c_idx]
        u_i = u_raw - torch.matmul(wg_i, S.transpose(-1, -2))
        u_list.append(u_i)
        g_last = g[:, :, c_idx, -1:]
        decay_to_end = torch.exp((g_last - g[:, :, c_idx]).clamp(max=0.0)).unsqueeze(-1)
        S = torch.exp(g_last).unsqueeze(-1) * S + torch.matmul((u_i * decay_to_end).transpose(-1, -2), k_i)
    return torch.stack(S_before_list, dim=2), S, torch.stack(u_list, dim=2)

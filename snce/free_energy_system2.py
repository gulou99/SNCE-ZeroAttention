"""SNCE-FreeEnergy (Route B): Unified Scalar Free-Energy System 2 Reasoning & Cognitive Engine.

Unifies Memory, Reasoning, and Learning under a single latent Free-Energy landscape
E_phi(c, z) >= 0 (synthesizing StepJEPA + Energy-Based Transformers + Recurrent Depth
on top of DeltaProduct + SIGReg-Anchored Adaptive-EMA Multi-Domain Schema Isolation):

  - Memory:   DeltaProductMixer (rank-n_h Householder product + decoupled erase/write)
              + Frozen Layer-0 SIGReg anchor + Adaptive Causal EMA K-domain routing.
  - System 2: High free energy E(c, z0) triggers iterative latent refinement combining
              explicit gradient descent (-eta * grad_z E) with a weight-tied Recurrent
              Think Block, stopping automatically when energy flattens (Adaptive Halting).
  - Learning: The exact same energy drives OOD/novel-domain detection (Auto-Bank),
              SEAL energy-filtered self-editing, and generative Sleep Consolidation.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .delta_product import (
    DeltaProductMixer,
    _prepare_working_memory_chunks,
    read_working_memory_chunks,
)
from .hybrid_block import MLACausalAttention
from .jepa import ChunkJEPAPredictor, SIGRegLoss
from .matrix_fhrr import RMSNorm
from .multi_domain_bank import MultiDomainSchemaBank, causal_running_stats


class FreeEnergyVerifier(nn.Module):
    """Differentiable scalar Free-Energy function E_phi(c, z) >= 0 (StepJEPA + EBT).

    Combines:
      1. StepJEPA predictive discrepancy: 1 - cos(Pred(c), z)
      2. EBT compatibility energy barrier: softplus(MLP([c, z, c * z, |c - z|]))
    Low energy indicates logically consistent context-thought compatibility;
    high energy flags logical contradiction, high uncertainty, or novel domains.
    """

    def __init__(self, d_model: int, hidden_mult: float = 1.0):
        super().__init__()
        self.d_model = d_model
        hidden = max(64, int(d_model * hidden_mult))

        # StepJEPA latent transition predictor: c -> expected z
        self.step_pred = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, hidden, bias=False),
            nn.SiLU(),
            nn.Linear(hidden, d_model, bias=False),
        )

        # EBT scalar energy head over rich interaction features [c, z, c*z, |c-z|]
        self.ebt_net = nn.Sequential(
            nn.LayerNorm(d_model * 4),
            nn.Linear(d_model * 4, hidden, bias=False),
            nn.SiLU(),
            nn.Linear(hidden, 1, bias=True),
        )

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, context: torch.Tensor, thought: torch.Tensor) -> torch.Tensor:
        """Return non-negative scalar free energy per token: shape (B, L) in true FP32."""
        with torch.amp.autocast(device_type=context.device.type, enabled=False):
            c = context.float()
            z = thought.float()

            # 1) StepJEPA cosine discrepancy energy in [0, 2]
            pred_z = c + self.step_pred(c)
            e_jepa = 1.0 - (F.normalize(pred_z, p=2, dim=-1) * F.normalize(z, p=2, dim=-1)).sum(dim=-1)

            # 2) EBT compatibility barrier in (0, inf)
            c_n = F.layer_norm(c, (self.d_model,))
            z_n = F.layer_norm(z, (self.d_model,))
            feat = torch.cat([c_n, z_n, c_n * z_n, (c_n - z_n).abs()], dim=-1)
            e_ebt = F.softplus(self.ebt_net(feat).squeeze(-1))

            return 0.5 * e_jepa + 0.5 * e_ebt


class RecurrentThinkCell(nn.Module):
    """Weight-tied System 2 refinement cell directly re-querying System 1's 2D Matrix Memory S_{L-1}.

    Mirrors Prefrontal-Hippocampal Iterative Recall (Zero duplicate memory state!):
      - System 1's final DeltaProductMixer builds the high-precision 2D associative memory S_{L-1}.
      - At each System 2 thinking step k, RecurrentThinkCell generates a new query q(z_k)
        from the current latent thought z_k and directly re-queries S_{L-1}:
            r_k = S_{L-1} @ q(z_k)
        enabling true multi-hop pointer chasing and zero-shot OOD depth scaling with ZERO
        extra KV-cache or duplicate memory matrices!
      - A learned sigmoid update gate g_k blends retention vs transition so terminal states
        form crisp fixed points for Adaptive Energy Halting.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int = 4,
        hidden_mult: float = 2.0,
        chunk_size: int = 16,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.chunk_size = min(chunk_size, 16)
        hidden = max(64, int(d_model * hidden_mult))

        # Iterative re-query head into System 1's shared 2D associative memory S_{L-1}
        self.norm_z = RMSNorm(d_model)
        self.wm_to_q = nn.Linear(d_model, d_model, bias=False)
        self.wm_gate = nn.Linear(d_model, d_model, bias=False)
        self.wm_head_norm = RMSNorm(self.head_dim)
        self.wm_out_proj = nn.Linear(d_model, d_model, bias=False)

        # Gated state-transition FFN: allows replacing intermediate pointer z_k with next node r_k
        # while keeping terminal fixed-point states intact (g_k -> 0 when no outgoing match!)
        self.norm_r = RMSNorm(d_model)
        self.norm_c = RMSNorm(d_model)
        self.update_gate = nn.Linear(d_model * 2, d_model, bias=True)
        self.in_proj = nn.Linear(d_model * 3, hidden * 2, bias=False)
        self.out_proj = nn.Linear(hidden, d_model, bias=False)
        self.res_scale = nn.Parameter(torch.tensor(1.0))

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        self.reset_gate_biases()

    def reset_gate_biases(self) -> None:
        nn.init.constant_(self.update_gate.bias, 0.0)

    def forward(
        self,
        context: torch.Tensor,
        z: torch.Tensor,
        wm_cache: Optional[Dict[str, torch.Tensor]] = None,
        wm_state_step: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, L, D = z.shape
        H, dh = self.num_heads, self.head_dim
        zn = self.norm_z(z)
        q = F.normalize(self.wm_to_q(zn).view(B, L, H, dh).float(), p=2, dim=-1)

        if wm_cache is not None:
            nh = int(wm_cache.get("num_householder", 1))
            G = int(wm_cache.get("num_decay_groups", 1))
            if G == 1:
                if nh == 1:
                    r = read_working_memory_chunks(q.transpose(1, 2), wm_cache)
                else:
                    q_exp = q.unsqueeze(2).expand(B, L, nh, H, dh).reshape(B, L * nh, H, dh).transpose(1, 2)
                    r_full = read_working_memory_chunks(q_exp, wm_cache)
                    r = r_full[:, :, nh - 1 :: nh, :]
            else:
                HG = H * G
                dv = dh // G
                q_g = q.unsqueeze(3).expand(B, L, H, G, dh).reshape(B, L, HG, dh)
                if nh == 1:
                    r_g = read_working_memory_chunks(q_g.transpose(1, 2), wm_cache)
                else:
                    q_exp = q_g.unsqueeze(2).expand(B, L, nh, HG, dh).reshape(B, L * nh, HG, dh).transpose(1, 2)
                    r_full = read_working_memory_chunks(q_exp, wm_cache)
                    r_g = r_full[:, :, nh - 1 :: nh, :]
                r = r_g.view(B, H, G, L, dv).permute(0, 1, 3, 2, 4).contiguous().view(B, H, L, dh)
            r = self.wm_head_norm(r.to(z.dtype)).transpose(1, 2).contiguous().view(B, L, D)
        elif wm_state_step is not None:
            # Recurrent / single-query mode: L == 1, wm_state_step has shape (B, H, dh, dh)
            r = torch.einsum("bhdj,bhj->bhd", wm_state_step, q[:, 0])
            r = self.wm_head_norm(r.to(z.dtype)).reshape(B, 1, D)
        else:
            r = torch.zeros_like(z)

        r_proj = self.wm_out_proj(r)
        rn = self.norm_r(r_proj)
        inp = torch.cat([self.norm_c(context), zn, rn], dim=-1)
        a, b = self.in_proj(inp).chunk(2, dim=-1)
        cand = r_proj + self.out_proj(F.silu(a) * b)
        # Gated transition: when g->1 replaces z with cand (pointer hop), when g->0 preserves z (fixed point!)
        g = torch.sigmoid(self.update_gate(torch.cat([zn, rn], dim=-1)))
        return self.res_scale * g * (cand - z)


class FreeEnergySystem2(nn.Module):
    """Unified System 2 Energy-Guided Latent Reasoning Engine with Adaptive Halting.

    Runs K steps of explicit gradient-based energy minimization + weight-tied
    recurrent refinement:
        g_k     = grad_z E_phi(c, z_k)
        z_{k+1} = Norm(z_k - eta * unit(g_k) + ThinkCell(c, z_k))

    At inference, adaptive halting skips System 2 completely when E(c, z_0) < energy_thresh,
    and stops early once energy drop delta_E < halt_delta.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int = 4,
        chunk_size: int = 16,
        grad_step_size: float = 0.15,
        energy_margin: float = 1.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.grad_step_size = grad_step_size
        self.energy_margin = energy_margin
        self.verifier = FreeEnergyVerifier(d_model)
        self.think_cell = RecurrentThinkCell(d_model, num_heads=num_heads, chunk_size=chunk_size)
        self.step_norm = RMSNorm(d_model)
        self.target_proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.eye_(self.target_proj.weight)

    def energy(self, context: torch.Tensor, thought: torch.Tensor) -> torch.Tensor:
        return self.verifier(context, thought)

    def _energy_grad(self, context_sg: torch.Tensor, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute scalar energy E(c, z) and RMS-normalized gradient dE/dz cleanly in FP32."""
        with torch.enable_grad(), torch.amp.autocast(device_type=z.device.type, enabled=False):
            z_var = z.detach().float().requires_grad_(True)
            e = self.verifier(context_sg.float(), z_var)
            grad = torch.autograd.grad(e.sum(), z_var, create_graph=False)[0]
        grad_rms = grad / (grad.pow(2).mean(dim=-1, keepdim=True).sqrt() + 1e-5)
        return e.detach(), grad_rms.to(z.dtype)

    def refine(
        self,
        context: torch.Tensor,
        num_steps: int = 0,
        adaptive_halt: bool = False,
        energy_thresh: float = 0.35,
        halt_delta: float = 0.015,
        state_delta_thresh: Optional[float] = None,
        use_energy_grad: bool = True,
        wm_cache: Optional[Dict[str, torch.Tensor]] = None,
        wm_state_step: Optional[torch.Tensor] = None,
        last_token_only: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, object]]:
        """Iteratively refine System 1 latent state `context` via Free-Energy descent + S_{L-1} Re-Querying.

        When `state_delta_thresh` is provided alongside `adaptive_halt=True`, enables Phase 7B
        **Dual-Condition Fixed-Point Convergence Halting**:
          - Always executes at least 1 probe step so fixed-point stability `rms(z_1 - z_0)` is
            explicitly verified before halting (no premature step-0 exit on raw energy alone);
          - Steps k >= 1: halts ONLY when BOTH `E_k < energy_thresh` AND the latent thought state
            has converged to a fixed point (`rms(z_k - z_{k-1}) < state_delta_thresh`), preventing
            premature halting during active multi-hop pointer transitions while preserving ~99% OOD!
        """
        if last_token_only and context.size(1) > 1:
            if wm_state_step is None and wm_cache is not None:
                wm_state_step = wm_cache["S_last"]
            wm_cache = None
            ctx_work = context[:, -1:, :]
        else:
            ctx_work = context

        c_sg = ctx_work.detach()
        z = ctx_work
        e0 = self.verifier(c_sg, z)
        energies = [e0.detach()]
        states = [z]
        state_deltas: List[torch.Tensor] = []

        B, Lw, _ = ctx_work.shape
        steps_per_tok = torch.zeros((B, Lw), device=context.device, dtype=torch.float32)

        if num_steps <= 0:
            return context, {
                "energies": energies,
                "states": states,
                "state_deltas": state_deltas,
                "steps_per_tok": steps_per_tok,
                "steps_executed": 0.0,
                "e_initial": float(e0.mean().item()),
                "e_final": float(e0.mean().item()),
            }

        # Per-token active mask for adaptive halting (True = still thinking).
        # When Dual-Condition Fixed-Point Convergence (`state_delta_thresh`) is enabled,
        # always execute a probe step first so we verify ||z_1 - z_0||_rms < state_delta_thresh
        # instead of exiting prematurely at step 0 on raw uncalibrated energy alone!
        if adaptive_halt and state_delta_thresh is None:
            active = e0.detach() >= energy_thresh  # (B, Lw)
        else:
            active = torch.ones((B, Lw), device=context.device, dtype=torch.bool)

        prev_e = e0.detach()

        for _ in range(num_steps):
            if adaptive_halt and not bool(active.any().item()):
                break

            if use_energy_grad:
                _, g_rms = self._energy_grad(c_sg, z)
                grad_step = -self.grad_step_size * g_rms
            else:
                grad_step = torch.zeros_like(z)

            z_prev = z
            delta = grad_step + self.think_cell(ctx_work, z, wm_cache=wm_cache, wm_state_step=wm_state_step)
            z_cand = self.step_norm(z + delta)

            mask_f = active.unsqueeze(-1).to(z.dtype)
            z = mask_f * z_cand + (1.0 - mask_f) * z
            steps_per_tok = steps_per_tok + active.float()

            dz_rms = (z_cand.detach().float() - z_prev.detach().float()).pow(2).mean(dim=-1).sqrt()
            state_deltas.append(dz_rms)

            e_cur = self.verifier(c_sg, z)
            energies.append(e_cur.detach())
            states.append(z)

            if adaptive_halt:
                drop = prev_e - e_cur.detach()
                if state_delta_thresh is not None:
                    # Dual-condition fixed-point convergence: keep thinking if EITHER energy is high
                    # OR the latent state is still actively moving (mid-hop pointer transition)!
                    converged = (e_cur.detach() < energy_thresh) & (dz_rms < state_delta_thresh)
                    still_need = (~converged) & (drop >= halt_delta)
                else:
                    still_need = (e_cur.detach() >= energy_thresh) & (drop >= halt_delta)
                active = active & still_need
            prev_e = e_cur.detach()

        if last_token_only and context.size(1) > 1:
            z_out = torch.cat([context[:, :-1, :], z], dim=1)
        else:
            z_out = z

        return z_out, {
            "energies": energies,
            "states": states,
            "state_deltas": state_deltas,
            "steps_per_tok": steps_per_tok.detach(),
            "steps_executed": float(steps_per_tok.mean().item()),
            "e_initial": float(energies[0].mean().item()),
            "e_final": float(energies[-1].mean().item()),
        }

    @staticmethod
    def calibrate_halting_threshold(
        e_solved: torch.Tensor,
        e_unsolved: torch.Tensor,
        solved_quantile: float = 0.85,
        unsolved_quantile: float = 0.20,
        log_mix: float = 0.35,
    ) -> float:
        """Calibrate adaptive energy halting threshold in log-energy space (immune to high-E outliers).

        Places the halting boundary cleanly between the upper tail of converged solved states
        and the lower tail of still-unsolved intermediate states.
        """
        es = e_solved.detach().float().reshape(-1).clamp(min=1e-4)
        eu = e_unsolved.detach().float().reshape(-1).clamp(min=1e-4)
        qs = float(torch.quantile(es, solved_quantile).item())
        qu = float(torch.quantile(eu, unsolved_quantile).item())
        if qu <= qs:
            return round(qs * 1.15, 6)
        thresh = math.exp((1.0 - log_mix) * math.log(qs) + log_mix * math.log(qu))
        return round(thresh, 6)

    def compute_decoupled_halting_loss(
        self,
        context: torch.Tensor,
        states: List[torch.Tensor],
        hops_required: torch.Tensor,
        unsolved_margin: float = 0.50,
        descent_margin: float = 0.02,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Stop-Gradient decoupled stepwise halting calibration loss (P0-2).

        Strictly detaches BOTH `context` and every intermediate thought state `states[k]`
        before calling `self.verifier`, so the halting energy calibrator NEVER distorts
        the multi-hop fixed-point dynamics of `think_cell` (preserving OOD 5-6 hop scaling
        simultaneously with Pareto adaptive halting!).
        """
        c_sg = context.detach()
        device = context.device
        e_cal = torch.zeros((), device=device, dtype=torch.float32)
        e_desc = torch.zeros((), device=device, dtype=torch.float32)
        k_steps = max(1, len(states) - 1)

        e_prev = self.verifier(c_sg, states[0].detach())
        for k_idx in range(len(states)):
            e_k = e_prev if k_idx == 0 else self.verifier(c_sg, states[k_idx].detach())
            solved_k = (hops_required > 0) & (hops_required <= k_idx + 1)
            unsolved_k = hops_required > k_idx + 1
            if solved_k.any():
                e_cal = e_cal + e_k[solved_k].mean()
            if unsolved_k.any():
                e_cal = e_cal + F.relu(unsolved_margin - e_k[unsolved_k]).mean()
            if k_idx > 0 and (hops_required > 1).any():
                e_desc = e_desc + F.relu(e_k[hops_required > 1] - e_prev[hops_required > 1] + descent_margin).mean()
            e_prev = e_k
        return e_cal / max(1, len(states)), e_desc / k_steps

    def compute_energy_shaping_loss(
        self,
        context: torch.Tensor,
        target_emb: torch.Tensor,
        wrong_emb: Optional[torch.Tensor] = None,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Shape a clean EBT + StepJEPA energy valley around true continuations.

        Positive pair (low energy):  (c_t, target_proj(emb(y_true)))
        Hard negatives (high energy):
          1. Shuffled / mismatched target embeddings across batch or sequence
          2. Model's own wrong greedy prediction embeddings (directly penalizing
             confident fluent hallucinations!)
          3. Gaussian-corrupted thought states
        """
        c_sg = context.detach()

        def _norm_tgt(emb: torch.Tensor) -> torch.Tensor:
            t = self.target_proj(emb.detach())
            return t / (t.pow(2).mean(dim=-1, keepdim=True).sqrt() + 1e-5)

        pos_z = self.step_norm(0.25 * c_sg + 0.75 * _norm_tgt(target_emb))

        # Negative 1: cross-batch / cross-position mismatched target
        B, L, D = target_emb.shape
        if B > 1:
            rolled = torch.roll(target_emb.detach(), shifts=1, dims=0)
        else:
            rolled = torch.roll(target_emb.detach(), shifts=max(1, L // 2), dims=1)
        neg_shuf = self.step_norm(0.25 * c_sg + 0.75 * _norm_tgt(rolled))

        # Negative 2: Gaussian perturbation in latent space
        neg_noise = self.step_norm(pos_z + 0.75 * torch.randn_like(pos_z))

        e_pos = self.verifier(c_sg, pos_z)
        e_neg1 = self.verifier(c_sg, neg_shuf)
        e_neg2 = self.verifier(c_sg, neg_noise)

        m = self.energy_margin
        per_tok = e_pos + 0.5 * F.relu(m - e_neg1) + 0.5 * F.relu(m - e_neg2)

        if wrong_emb is not None:
            neg_hard = self.step_norm(0.25 * c_sg + 0.75 * _norm_tgt(wrong_emb))
            e_hard = self.verifier(c_sg, neg_hard)
            per_tok = per_tok + 0.5 * F.relu(m - e_hard)

        if valid_mask is not None:
            vm = valid_mask.float()
            return (per_tok * vm).sum() / vm.sum().clamp(min=1.0)
        return per_tok.mean()


class SNCEFreeEnergyModel(nn.Module):
    """Full Route-B Architecture: DeltaProduct + SIGReg-EMA Isolation + FreeEnergy System 2.

    Every layer uses 100% zero-attention O(1)-memory DeltaProduct (rank-n_h Householder
    transitions with decoupled erase/write gates) paired with dynamically expandable
    Multi-Domain Schema Banks and a unified Free-Energy System 2 reasoning module.
    """

    def __init__(
        self,
        vocab_size: int = 50304,
        d_model: int = 512,
        num_layers: int = 8,
        num_heads: int = 8,
        num_householder: int = 2,
        decoupled_gates: bool = True,
        num_schemas_per_bank: int = 4,
        top_k: int = 2,
        rank: int = 256,
        shared_rank: int = 256,
        tau: float = 6.0,
        max_domains: int = 16,
        sparse_top_m: Optional[int] = 2,
        gate_ema_alpha: Optional[float] = 0.04,
        chunk_size: int = 32,
        use_system2: bool = True,
        max_erase: float = 0.95,
        max_write: float = 1.0,
        num_decay_groups: int = 1,
        attn_every_n: Optional[int] = None,
        mla_kv_rank: Optional[int] = None,
        use_triton: bool = True,
    ):
        super().__init__()
        self.config = dict(
            vocab_size=vocab_size,
            d_model=d_model,
            num_layers=num_layers,
            num_heads=num_heads,
            num_householder=num_householder,
            decoupled_gates=decoupled_gates,
            num_schemas_per_bank=num_schemas_per_bank,
            top_k=top_k,
            rank=rank,
            shared_rank=shared_rank,
            tau=tau,
            max_domains=max_domains,
            sparse_top_m=sparse_top_m,
            gate_ema_alpha=gate_ema_alpha,
            chunk_size=chunk_size,
            use_system2=use_system2,
            max_erase=max_erase,
            max_write=max_write,
            num_decay_groups=num_decay_groups,
            attn_every_n=attn_every_n,
            mla_kv_rank=mla_kv_rank,
            use_triton=use_triton,
        )
        self.d_model = d_model
        self.num_layers = num_layers
        self.max_domains = max_domains
        self.tau = tau
        self.gate_ema_alpha = gate_ema_alpha
        self.attn_every_n = attn_every_n

        def _make_mixer(li: int) -> nn.Module:
            use_mla = (
                attn_every_n is not None
                and attn_every_n >= 2
                and li >= 1
                and li < num_layers - 1
                and (li % attn_every_n == max(1, attn_every_n - 2))
            )
            if use_mla:
                return MLACausalAttention(d_model=d_model, num_heads=num_heads, kv_rank=mla_kv_rank)
            return DeltaProductMixer(
                d_model=d_model,
                num_heads=num_heads,
                chunk_size=chunk_size,
                num_householder=num_householder,
                decoupled_gates=decoupled_gates,
                max_erase=max_erase,
                max_write=max_write,
                num_decay_groups=num_decay_groups,
                use_triton=use_triton,
            )

        self.emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([
            nn.ModuleDict({
                "norm1": RMSNorm(d_model),
                "mixer": _make_mixer(li),
                "norm2": RMSNorm(d_model),
                "schemas": MultiDomainSchemaBank(
                    d_model=d_model,
                    num_schemas_per_bank=num_schemas_per_bank,
                    top_k=top_k,
                    rank=rank,
                    shared_rank=shared_rank,
                    init_domains=1,
                    sparse_top_m=sparse_top_m,
                ),
            })
            for li in range(num_layers)
        ])
        self.norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.emb.weight

        # Unified Free-Energy & JEPA modules
        self.sigreg = SIGRegLoss(num_slices=64, num_knots=17, t_max=3.0)
        self.chunk_jepa = ChunkJEPAPredictor(d_model, chunk_size=chunk_size)
        self.system2 = FreeEnergySystem2(d_model, num_heads=num_heads, chunk_size=min(chunk_size, 16)) if use_system2 else None

        # Frozen Layer-0 diagonal Mahalanobis / Fisher routing buffers (2 KB / domain)
        self.register_buffer("domain_mu", torch.zeros(max_domains, d_model))
        self.register_buffer("domain_var", torch.ones(max_domains, d_model))
        self.register_buffer("domain_tok_count", torch.zeros(max_domains, dtype=torch.long))
        self.register_buffer("num_registered_domains", torch.tensor(0, dtype=torch.long))
        self.register_buffer("disc_W", torch.zeros(max_domains, d_model))
        self.register_buffer("disc_b", torch.zeros(max_domains))
        self.register_buffer("disc_margin", torch.ones(()))
        self.register_buffer("routing_enabled", torch.tensor(False, dtype=torch.bool))

        self.apply(self._init_weights)
        for blk in self.blocks:
            blk["mixer"].reset_gate_biases()
        if self.system2 is not None:
            nn.init.eye_(self.system2.target_proj.weight)
            self.system2.think_cell.reset_gate_biases()

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    @property
    def num_domains(self) -> int:
        return self.blocks[0]["schemas"].num_domains

    def extract_anchor_features(self, x: torch.Tensor) -> torch.Tensor:
        """Strictly invariant frozen Layer-0 pre-schema representation."""
        h = self.emb(x)
        blk0 = self.blocks[0]
        h = h + blk0["mixer"](blk0["norm1"](h))
        return blk0["norm2"](h)

    def _rebuild_discriminant(self) -> None:
        K = int(self.num_registered_domains.item())
        if K < 2:
            return
        mus = self.domain_mu[:K].float()
        vars_ = self.domain_var[:K].float()
        pooled_var = vars_.mean(dim=0) + 1e-3
        inv_var = 1.0 / pooled_var

        W = mus * inv_var.unsqueeze(0)
        b = -0.5 * (mus.pow(2) * inv_var.unsqueeze(0)).sum(dim=-1)

        pair_margins = []
        for i in range(K):
            for j in range(i + 1, K):
                diff = mus[j] - mus[i]
                pair_margins.append(0.5 * torch.sum(diff.pow(2) * inv_var))
        margin = torch.stack(pair_margins).median().clamp(min=1e-4)

        self.disc_W[:K].copy_(W)
        self.disc_b[:K].copy_(b)
        self.disc_margin.copy_(margin)
        self.routing_enabled.fill_(True)

    def compute_domain_gates(
        self, h0_norm: torch.Tensor, ema_alpha: Optional[float] = None
    ) -> torch.Tensor:
        K = int(self.num_registered_domains.item())
        if K <= 1:
            return torch.ones((h0_norm.size(0), h0_norm.size(1), 1), device=h0_norm.device, dtype=torch.float32)
        alpha = self.gate_ema_alpha if ema_alpha is None else ema_alpha
        running = causal_running_stats(h0_norm, ema_alpha=alpha)
        W = self.disc_W[:K].float()
        b = self.disc_b[:K].float()
        margin = self.disc_margin.float().clamp(min=1e-4)
        logits = (torch.einsum("bld,kd->blk", running, W) + b.view(1, 1, K)) / margin
        return F.softmax(self.tau * logits, dim=-1)

    @torch.no_grad()
    def min_mahalanobis_distance(self, x: torch.Tensor) -> torch.Tensor:
        """Compute minimum squared diagonal Mahalanobis distance to all registered domains."""
        K = int(self.num_registered_domains.item())
        h0 = self.extract_anchor_features(x).float().mean(dim=1)  # (B, D)
        if K == 0:
            return torch.zeros((x.size(0),), device=x.device)
        mus = self.domain_mu[:K].float()
        vars_ = self.domain_var[:K].float().clamp(min=1e-3)
        # (B, K) normalized squared Mahalanobis distance per dimension
        dists = ((h0.unsqueeze(1) - mus.unsqueeze(0)).pow(2) / vars_.unsqueeze(0)).mean(dim=-1)
        return dists.min(dim=-1).values

    @torch.no_grad()
    def record_anchor_stats(
        self,
        chunks: torch.Tensor,
        domain_id: int,
        max_batches: int = 60,
        bs: int = 32,
        reset: bool = True,
        pad_id: Optional[int] = None,
    ) -> Dict[str, float]:
        """Record zero-replay (mean, var) statistics of frozen Layer-0 features (optionally ignoring pad_id)."""
        self.eval()
        device = self.emb.weight.device
        s1 = torch.zeros(self.d_model, device=device, dtype=torch.float64)
        s2 = torch.zeros(self.d_model, device=device, dtype=torch.float64)
        cnt = 0
        n_batches = min(max_batches, max(1, (len(chunks) + bs - 1) // bs))
        for bi in range(n_batches):
            b = chunks[bi * bs : (bi + 1) * bs].to(device, non_blocking=True)
            if b.numel() == 0:
                continue
            inp = b[:, :-1] if b.size(1) > 1 else b
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                hn = self.extract_anchor_features(inp).float().double()
            if pad_id is not None:
                valid = (inp != pad_id).unsqueeze(-1).double()
                s1 += (hn * valid).sum(dim=(0, 1))
                s2 += ((hn * hn) * valid).sum(dim=(0, 1))
                cnt += int(valid.sum().item())
            else:
                s1 += hn.sum(dim=(0, 1))
                s2 += (hn * hn).sum(dim=(0, 1))
                cnt += inp.numel()

        old_cnt = 0 if reset else int(self.domain_tok_count[domain_id].item())
        if old_cnt > 0:
            old_mu = self.domain_mu[domain_id].double()
            old_var = self.domain_var[domain_id].double()
            s1 = s1 + old_mu * old_cnt
            s2 = s2 + (old_var + old_mu.pow(2)) * old_cnt
            tot_cnt = old_cnt + cnt
        else:
            tot_cnt = cnt

        mean = (s1 / max(1, tot_cnt)).float()
        var = ((s2 / max(1, tot_cnt)) - mean.double().pow(2)).clamp(min=1e-4).float()
        self.domain_mu[domain_id].copy_(mean)
        self.domain_var[domain_id].copy_(var)
        self.domain_tok_count[domain_id] = tot_cnt
        new_count = max(int(self.num_registered_domains.item()), domain_id + 1)
        self.num_registered_domains.fill_(new_count)
        if new_count >= 2:
            self._rebuild_discriminant()
        return {"domain_id": domain_id, "tokens_profiled": tot_cnt, "new_tokens_added": cnt}

    @torch.no_grad()
    def update_anchor_stats_online(
        self,
        chunks: torch.Tensor,
        domain_id: int,
        max_batches: int = 60,
        bs: int = 32,
        pad_id: Optional[int] = None,
    ) -> Dict[str, float]:
        """Exact running sufficient-statistics merge for online zero-boundary domain streams."""
        return self.record_anchor_stats(
            chunks, domain_id=domain_id, max_batches=max_batches, bs=bs, reset=False, pad_id=pad_id
        )

    @classmethod
    def from_pretrained_10b_schema_iso(
        cls,
        state_dict: Dict[str, torch.Tensor],
        config: Dict,
        gate_ema_alpha: Optional[float] = None,
        use_system2: bool = True,
        max_domains: int = 8,
        sparse_top_m: Optional[int] = 2,
    ) -> "SNCEFreeEnergyModel":
        """Zero-loss upgrade of a pretrained SNCESchemaIsoChatModel / SNCESchemaIsoModel into SNCEFreeEnergyModel.

        Maps MatrixFHRRMixer -> DeltaProductMixer (n_h=1, decoupled erase/write initialized identically from to_beta
        with max_erase=0.5, max_write=0.5) and GatedDualSchemaBank -> 2-domain MultiDomainSchemaBank (Base=0, Chat=1),
        preserving bit-exact forward logits before any Phase-3 reasoning fine-tuning!
        """
        num_schemas = int(config.get("num_schemas", config.get("num_schemas_per_bank", 8)))
        model = cls(
            vocab_size=int(config.get("vocab_size", 50304)),
            d_model=int(config.get("d_model", 1024)),
            num_layers=int(config.get("num_layers", 16)),
            num_heads=int(config.get("num_heads", 8)),
            num_householder=1,
            decoupled_gates=True,
            num_schemas_per_bank=num_schemas,
            top_k=int(config.get("top_k", 2)),
            rank=int(config.get("rank", 512)),
            shared_rank=int(config.get("shared_rank", 384)),
            tau=float(config.get("tau", 6.0)),
            max_domains=max_domains,
            sparse_top_m=sparse_top_m,
            gate_ema_alpha=gate_ema_alpha,
            chunk_size=32,
            use_system2=use_system2,
            max_erase=0.5,
            max_write=0.5,
        )
        # Allocate Domain 1 (Chat Bank 2 from original dual-bank model)
        for blk in model.blocks:
            blk["schemas"].add_domain_bank(warm_start_from=None)

        # Strip optional _orig_mod. prefix if saved from torch.compile
        sd = {k.replace("_orig_mod.", ""): v for k, v in state_dict.items()}
        with torch.no_grad():
            model.emb.weight.copy_(sd["emb.weight"])
            model.norm.weight.copy_(sd["norm.weight"])
            for i, blk in enumerate(model.blocks):
                p = f"blocks.{i}."
                blk["norm1"].weight.copy_(sd[p + "norm1.weight"])
                blk["norm2"].weight.copy_(sd[p + "norm2.weight"])

                mx = blk["mixer"]
                for name in ("conv.weight", "conv.bias", "to_q.weight", "to_k.weight", "to_v.weight",
                             "to_alpha.weight", "to_alpha.bias", "to_gate.weight", "out_proj.weight",
                             "v_norm.weight", "head_norm.weight"):
                    target_t = mx.get_parameter(name)
                    target_t.copy_(sd[p + "mixer." + name])
                # Bit-exact decoupled init from coupled to_beta (erase == write == 0.5 * sigmoid(to_beta))
                mx.to_erase.weight.copy_(sd[p + "mixer.to_beta.weight"])
                mx.to_erase.bias.copy_(sd[p + "mixer.to_beta.bias"])
                mx.to_write.weight.copy_(sd[p + "mixer.to_beta.weight"])
                mx.to_write.bias.copy_(sd[p + "mixer.to_beta.bias"])

                sb = blk["schemas"]
                sb.shared_u.weight.copy_(sd[p + "schemas.shared_u.weight"])
                sb.shared_v.weight.copy_(sd[p + "schemas.shared_v.weight"])
                sb.banks[0].router.weight.copy_(sd[p + "schemas.router1.weight"])
                sb.banks[0].U.copy_(sd[p + "schemas.U1"])
                sb.banks[0].V.copy_(sd[p + "schemas.V1"])
                sb.banks[1].router.weight.copy_(sd[p + "schemas.router2.weight"])
                sb.banks[1].U.copy_(sd[p + "schemas.U2"])
                sb.banks[1].V.copy_(sd[p + "schemas.V2"])

            if "mu1" in sd and "var1" in sd:
                model.domain_mu[0].copy_(sd["mu1"])
                model.domain_var[0].copy_(sd["var1"])
                model.num_registered_domains.fill_(1)
            if "mu2" in sd and "var2" in sd and bool(sd.get("phase2_enabled", torch.tensor(True)).item()):
                model.domain_mu[1].copy_(sd["mu2"])
                model.domain_var[1].copy_(sd["var2"])
                model.num_registered_domains.fill_(2)
                model._rebuild_discriminant()
        return model

    def add_and_activate_domain(self, warm_start_from: Optional[int] = 0) -> Tuple[int, int]:
        """Freeze anchor + prior banks, append new isolated domain bank, unlock only new bank."""
        new_id = self.num_domains
        if new_id >= self.max_domains:
            raise RuntimeError(f"Exceeded max_domains={self.max_domains}")
        for blk in self.blocks:
            blk["schemas"].add_domain_bank(warm_start_from=warm_start_from)

        for p in self.parameters():
            p.requires_grad = False
        trainable = 0
        for blk in self.blocks:
            for p in blk["schemas"].banks[new_id].parameters():
                p.requires_grad = True
                trainable += p.numel()
        return new_id, trainable

    def forward(
        self,
        x: torch.Tensor,
        force_domain: Optional[int] = None,
        think_steps: int = 0,
        adaptive_halt: bool = False,
        energy_thresh: float = 0.35,
        halt_delta: float = 0.015,
        state_delta_thresh: Optional[float] = None,
        return_aux_dict: bool = False,
        compute_jepa: bool = False,
        ema_alpha: Optional[float] = None,
        think_last_token_only: bool = False,
    ):
        """End-to-end forward supporting System 1 (think_steps=0) and System 2 energy refinement."""
        h = self.emb(x)
        tot_aux = torch.zeros((), device=x.device, dtype=torch.float32)
        gate_probs: Optional[torch.Tensor] = None
        h0_anchor: Optional[torch.Tensor] = None

        last_mem_cache: Optional[Dict[str, torch.Tensor]] = None
        need_mem_cache = (self.system2 is not None and think_steps > 0)

        for li, blk in enumerate(self.blocks):
            if need_mem_cache and li == self.num_layers - 1:
                m_out, last_mem_cache = blk["mixer"](blk["norm1"](h), return_cache=True)
            else:
                m_out = blk["mixer"](blk["norm1"](h))
            h = h + m_out
            hn = blk["norm2"](h)
            if li == 0:
                h0_anchor = hn
                if bool(self.routing_enabled.item()) and force_domain is None:
                    gate_probs = self.compute_domain_gates(hn, ema_alpha=ema_alpha)
            s_out, aux = blk["schemas"](hn, gate_probs=gate_probs, force_domain=force_domain)
            h = h + s_out
            tot_aux = tot_aux + aux

        h_sys1 = self.norm(h)
        sys2_trace: Optional[Dict[str, object]] = None
        if self.system2 is not None and think_steps > 0:
            h_final, sys2_trace = self.system2.refine(
                h_sys1,
                num_steps=think_steps,
                adaptive_halt=adaptive_halt,
                energy_thresh=energy_thresh,
                halt_delta=halt_delta,
                state_delta_thresh=state_delta_thresh,
                wm_cache=last_mem_cache,
                last_token_only=think_last_token_only,
            )
        else:
            h_final = h_sys1

        logits = self.lm_head(h_final)
        mean_aux = tot_aux / self.num_layers
        if not return_aux_dict:
            return logits, mean_aux

        info: Dict[str, object] = {
            "aux_loss": mean_aux,
            "h_anchor": h0_anchor,
            "h_sys1": h_sys1,
            "h_final": h_final,
            "sys2_trace": sys2_trace,
        }
        if gate_probs is not None:
            info["gate_probs"] = gate_probs

        if compute_jepa and h0_anchor is not None:
            info["sigreg_loss"] = self.sigreg(h0_anchor)
            info["chunk_jepa_loss"] = 0.5 * self.chunk_jepa(h0_anchor) + 0.5 * self.chunk_jepa(h_sys1)
        else:
            info["sigreg_loss"] = torch.zeros((), device=x.device, dtype=torch.float32)
            info["chunk_jepa_loss"] = torch.zeros((), device=x.device, dtype=torch.float32)

        return logits, info

    @torch.no_grad()
    def compute_novelty_energy(self, x: torch.Tensor) -> torch.Tensor:
        """Unified novelty free energy combining Chunk-JEPA surprise & System-2 residual energy."""
        self.eval()
        _, info = self.forward(x, force_domain=None, think_steps=0, return_aux_dict=True)
        h0 = info["h_anchor"]
        h_s1 = info["h_sys1"]
        surp = self.chunk_jepa.compute_surprise(h0)  # (B,)
        if self.system2 is not None:
            e_s2 = self.system2.energy(h_s1, h_s1).mean(dim=1)  # (B,)
            return 0.5 * surp + 0.5 * e_s2
        return surp

    @torch.no_grad()
    def generate_recurrent(
        self,
        prompt_ids: List[int],
        max_new_tokens: int = 64,
        temperature: float = 0.7,
        top_p: float = 0.9,
        eos_id: int = 50256,
        stop_ids: Optional[List[int]] = None,
        force_domain: Optional[int] = None,
        ema_alpha: Optional[float] = None,
        think_steps: int = 0,
        adaptive_halt: bool = True,
        energy_thresh: float = 0.35,
    ) -> Tuple[List[int], Dict[str, object]]:
        """True O(1) zero-KV-cache decoding with DeltaProduct + Adaptive EMA + System 2 Halting."""
        self.eval()
        device = self.emb.weight.device
        dtype = self.emb.weight.dtype
        L = self.num_layers
        D = self.d_model
        H = self.blocks[0]["mixer"].num_heads
        dh = D // H

        conv_states = [
            None if getattr(blk["mixer"], "is_attention_mixer", False) else torch.zeros(1, D, 3, device=device, dtype=dtype)
            for blk in self.blocks
        ]
        mem_states: List[object] = [
            None if getattr(blk["mixer"], "is_attention_mixer", False) else torch.zeros(1, H, dh, dh, device=device, dtype=torch.float32)
            for blk in self.blocks
        ]
        anchor_state = torch.zeros(D, device=device, dtype=torch.float32)
        anchor_cnt = 0

        alpha = self.gate_ema_alpha if ema_alpha is None else ema_alpha
        K = int(self.num_registered_domains.item())
        use_routing = bool(self.routing_enabled.item()) and force_domain is None and K >= 2
        last_probs: List[float] = [1.0] if K <= 1 else [0.0] * K
        stop_set = set(stop_ids or []) | {eos_id}
        think_step_history: List[float] = []

        def feed(tid: int, allow_think: bool) -> torch.Tensor:
            nonlocal anchor_state, anchor_cnt, last_probs
            x = self.emb(torch.tensor([tid], device=device, dtype=torch.long)).to(dtype)
            gp_t: Optional[torch.Tensor] = None
            for i, blk in enumerate(self.blocks):
                m_out, conv_states[i], mem_states[i] = blk["mixer"].step(
                    blk["norm1"](x), conv_states[i], mem_states[i]
                )
                x = x + m_out
                hn = blk["norm2"](x)
                if i == 0 and use_routing:
                    hf = hn[0].float()
                    anchor_cnt += 1
                    if alpha is None:
                        anchor_state = anchor_state + hf
                        running = anchor_state / anchor_cnt
                    else:
                        lam = max(1.0 / anchor_cnt, float(alpha))
                        anchor_state = hf if anchor_cnt == 1 else (1.0 - lam) * anchor_state + lam * hf
                        running = anchor_state
                    W = self.disc_W[:K].float()
                    b = self.disc_b[:K].float()
                    margin = self.disc_margin.float().clamp(min=1e-4)
                    probs = F.softmax(self.tau * (torch.matmul(W, running) + b) / margin, dim=-1)
                    last_probs = [round(float(v), 4) for v in probs.tolist()]
                    gp_t = probs.view(1, 1, K)
                s_out, _ = blk["schemas"](hn.unsqueeze(1), gate_probs=gp_t, force_domain=force_domain)
                x = x + s_out.squeeze(1)

            h_s1 = self.norm(x).unsqueeze(1)  # (1, 1, D)
            if allow_think and self.system2 is not None and think_steps > 0:
                # Re-query System 1's ALREADY-built O(1) memory state mem_states[-1] (ZERO extra memory!)
                h_out, tr = self.system2.refine(
                    h_s1,
                    num_steps=think_steps,
                    adaptive_halt=adaptive_halt,
                    energy_thresh=energy_thresh,
                    wm_state_step=mem_states[-1],
                )
                think_step_history.append(float(tr["steps_executed"]))
            else:
                h_out = h_s1
            return self.lm_head(h_out).float()[0, 0]

        logits = None
        for idx, tid in enumerate(prompt_ids):
            logits = feed(tid, allow_think=(idx == len(prompt_ids) - 1))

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
            logits = feed(nxt, allow_think=True)

        avg_think = round(sum(think_step_history) / max(1, len(think_step_history)), 2) if think_step_history else 0.0
        return generated, {"last_domain_probs": last_probs, "avg_system2_steps": avg_think}

    @torch.no_grad()
    def generate_recurrent_batch(
        self,
        prompt_ids_list: List[List[int]],
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 0.9,
        eos_id: int = 50256,
        force_domain: Optional[int] = None,
        ema_alpha: Optional[float] = None,
        think_steps: int = 0,
        adaptive_halt: bool = False,
        energy_thresh: float = 0.35,
    ) -> List[List[int]]:
        """Vectorized batched O(1) zero-KV-cache recurrent decoding for high-throughput evaluation."""
        self.eval()
        device = self.emb.weight.device
        dtype = self.emb.weight.dtype
        B = len(prompt_ids_list)
        L_layers = self.num_layers
        D = self.d_model
        H = self.blocks[0]["mixer"].num_heads
        dh = D // H

        max_p = max(len(p) for p in prompt_ids_list)
        # Left-pad prompts so every sequence finishes prompt prefill simultaneously at step max_p - 1!
        p_tensor = torch.full((B, max_p), eos_id, device=device, dtype=torch.long)
        valid_mask = torch.zeros((B, max_p), device=device, dtype=torch.bool)
        for bi, pids in enumerate(prompt_ids_list):
            off = max_p - len(pids)
            p_tensor[bi, off:] = torch.tensor(pids, device=device, dtype=torch.long)
            valid_mask[bi, off:] = True

        conv_states = [
            None if getattr(blk["mixer"], "is_attention_mixer", False) else torch.zeros(B, D, 3, device=device, dtype=dtype)
            for blk in self.blocks
        ]
        mem_states: List[object] = [
            None if getattr(blk["mixer"], "is_attention_mixer", False) else torch.zeros(B, H, dh, dh, device=device, dtype=torch.float32)
            for blk in self.blocks
        ]
        anchor_state = torch.zeros(B, D, device=device, dtype=torch.float32)
        anchor_cnt = torch.zeros(B, 1, device=device, dtype=torch.float32)

        alpha = self.gate_ema_alpha if ema_alpha is None else ema_alpha
        K = int(self.num_registered_domains.item())
        use_routing = bool(self.routing_enabled.item()) and force_domain is None and K >= 2

        def step_batch(tok_ids: torch.Tensor, active_b: torch.Tensor, allow_think: bool) -> torch.Tensor:
            nonlocal anchor_state, anchor_cnt
            act_1 = active_b.unsqueeze(-1)  # (B, 1)
            x = self.emb(tok_ids).to(dtype)
            gp_t: Optional[torch.Tensor] = None
            for i, blk in enumerate(self.blocks):
                if getattr(blk["mixer"], "is_attention_mixer", False):
                    m_out, conv_states[i], mem_states[i] = blk["mixer"].step(
                        blk["norm1"](x), conv_states[i], mem_states[i], active_mask=active_b
                    )
                else:
                    m_out, new_c, new_m = blk["mixer"].step(blk["norm1"](x), conv_states[i], mem_states[i])
                    conv_states[i] = torch.where(act_1.unsqueeze(-1), new_c, conv_states[i])
                    mem_states[i] = torch.where(act_1.view(B, 1, 1, 1), new_m, mem_states[i])
                x = x + m_out
                hn = blk["norm2"](x)
                if i == 0 and use_routing:
                    hf = hn.float()
                    new_cnt = anchor_cnt + act_1.float()
                    if alpha is None:
                        new_anc = anchor_state + hf * act_1.float()
                        running = new_anc / new_cnt.clamp(min=1.0)
                    else:
                        lam = torch.maximum(1.0 / new_cnt.clamp(min=1.0), torch.full_like(new_cnt, float(alpha)))
                        upd = torch.where(new_cnt <= 1.0, hf, (1.0 - lam) * anchor_state + lam * hf)
                        new_anc = torch.where(act_1, upd, anchor_state)
                        running = new_anc
                    anchor_state, anchor_cnt = new_anc, new_cnt
                    W = self.disc_W[:K].float()
                    b = self.disc_b[:K].float()
                    margin = self.disc_margin.float().clamp(min=1e-4)
                    probs = F.softmax(self.tau * (torch.matmul(running, W.t()) + b.unsqueeze(0)) / margin, dim=-1)
                    gp_t = probs.unsqueeze(1)
                s_out, _ = blk["schemas"](hn.unsqueeze(1), gate_probs=gp_t, force_domain=force_domain)
                x = x + s_out.squeeze(1)

            h_s1 = self.norm(x).unsqueeze(1)
            if allow_think and self.system2 is not None and think_steps > 0:
                h_out, _ = self.system2.refine(
                    h_s1,
                    num_steps=think_steps,
                    adaptive_halt=adaptive_halt,
                    energy_thresh=energy_thresh,
                    wm_state_step=mem_states[-1],
                )
            else:
                h_out = h_s1
            return self.lm_head(h_out).float()[:, 0, :]

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits = None
            for t in range(max_p):
                logits = step_batch(p_tensor[:, t], valid_mask[:, t], allow_think=(t == max_p - 1))

            finished = torch.zeros(B, device=device, dtype=torch.bool)
            out_lists: List[List[int]] = [[] for _ in range(B)]
            for _ in range(max_new_tokens):
                if bool(finished.all().item()):
                    break
                if temperature <= 1e-4:
                    nxt = logits.argmax(dim=-1)
                else:
                    l = logits / temperature
                    sorted_l, sorted_i = torch.sort(l, descending=True, dim=-1)
                    cum = torch.cumsum(F.softmax(sorted_l, dim=-1), dim=-1)
                    rm = cum > top_p
                    rm[:, 1:] = rm[:, :-1].clone()
                    rm[:, 0] = False
                    sorted_l = sorted_l.masked_fill(rm, -1e9)
                    samp = torch.multinomial(F.softmax(sorted_l, dim=-1), 1).squeeze(-1)
                    nxt = sorted_i.gather(-1, samp.unsqueeze(-1)).squeeze(-1)

                for bi in range(B):
                    if not finished[bi]:
                        tid = int(nxt[bi].item())
                        if tid == eos_id:
                            finished[bi] = True
                        else:
                            out_lists[bi].append(tid)
                logits = step_batch(nxt, ~finished, allow_think=True)
        return out_lists

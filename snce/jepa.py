"""JEPA-Inspired Latent Regularization and Predictive Objectives for SNCE.

Provides three lightweight, zero-EMA-teacher modules designed for single-GPU
zero-attention sequence models:
  1. SIGRegLoss: Sketched Isotropic Gaussian Regularization (Balestriero & LeCun,
     LeJEPA) via Cramér-Wold random 1D slices + Epps-Pulley characteristic-function
     goodness-of-fit. Encourages decorrelated N(0, I) anchor features so that
     2-4 KB diagonal Fisher / Mahalanobis routing approaches full-covariance Bayes
     optimality.
  2. ChunkJEPAPredictor: Strictly causal chunk-to-chunk latent predictor aligned
     with Matrix-FHRR's C=32 chunk grid, plus online latent-surprise scoring
     (Delta-E_JEPA) for unsupervised domain-shift / OOD detection.
  3. DualViewJEPALoss: LLM-JEPA style dual-view predictive alignment for chat/SFT
     (predicting frozen-backbone assistant latent summaries from user context).
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class SIGRegLoss(nn.Module):
    """Sketched Isotropic Gaussian Regularization (LeJEPA / Epps-Pulley test).

    Enforces z ~ N(0, I_D) across random 1D unit projections without requiring
    an EMA target encoder, negative samples, or O(D^2) covariance matrices.
    """

    def __init__(
        self,
        num_slices: int = 64,
        num_knots: int = 17,
        t_max: float = 3.0,
        max_samples: int = 2048,
    ):
        super().__init__()
        self.num_slices = num_slices
        self.max_samples = max_samples

        # Symmetric integration on [-t_max, t_max] folded onto [0, t_max]
        t = torch.linspace(0.0, t_max, num_knots, dtype=torch.float32)
        dt = t_max / max(1, num_knots - 1)
        weights = torch.full((num_knots,), 2.0 * dt, dtype=torch.float32)
        weights[0] = dt  # t = 0 counted once (half-weight * 2 sides)
        weights[-1] = dt  # endpoint trapezoid weight
        phi = torch.exp(-0.5 * t * t)  # Characteristic function of N(0, 1)

        self.register_buffer("t_grid", t, persistent=False)
        self.register_buffer("int_weights", weights * phi, persistent=False)
        self.register_buffer("phi_target", phi, persistent=False)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Compute batch-size-invariant Epps-Pulley isotropic Gaussian loss.

        Args:
            z: Tensor of shape (..., D).
        """
        D = z.shape[-1]
        x = z.reshape(-1, D).float()
        N = x.shape[0]
        if N < 4:
            return torch.zeros((), device=z.device, dtype=torch.float32)

        if N > self.max_samples:
            idx = torch.randperm(N, device=x.device)[: self.max_samples]
            x = x[idx]

        # Sample M random unit vectors on S^{D-1}
        proj_dirs = torch.randn(D, self.num_slices, device=x.device, dtype=torch.float32)
        proj_dirs = F.normalize(proj_dirs, p=2, dim=0)

        # 1D projections: (N_sub, M)
        u = torch.matmul(x, proj_dirs)

        # Arguments t * u: (K_t, N_sub, M)
        t = self.t_grid.to(x.device).view(-1, 1, 1)
        angles = t * u.unsqueeze(0)

        ecf_re = torch.cos(angles).mean(dim=1)  # (K_t, M)
        ecf_im = torch.sin(angles).mean(dim=1)  # (K_t, M)

        phi = self.phi_target.to(x.device).view(-1, 1)
        w = self.int_weights.to(x.device).view(-1, 1)

        sq_err = (ecf_re - phi).pow(2) + ecf_im.pow(2)
        # Trapezoidal integral over t, averaged across random slices
        return (sq_err * w).sum(dim=0).mean()


class ChunkJEPAPredictor(nn.Module):
    """Strictly causal Chunk-to-Chunk Latent Predictor + Online Latent Surprise.

    Aligned to Matrix-FHRR's chunk grid (default C=32): uses each chunk's summary
    [chunk_mean, chunk_last] to predict the stop-gradient mean latent of the next
    chunk, encouraging 2D matrix memory to retain cross-chunk semantic structure.
    """

    def __init__(self, d_model: int, chunk_size: int = 32, hidden_mult: float = 1.5):
        super().__init__()
        self.d_model = d_model
        self.chunk_size = chunk_size
        hidden = max(64, int(d_model * hidden_mult))

        self.in_norm = nn.LayerNorm(d_model * 2)
        self.fc1 = nn.Linear(d_model * 2, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, d_model, bias=False)
        self.res_proj = nn.Linear(d_model * 2, d_model, bias=False)
        self.out_norm = nn.LayerNorm(d_model)

        nn.init.normal_(self.fc1.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.fc2.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.res_proj.weight, mean=0.0, std=0.02)

    def _chunk_context_and_target(
        self, h: torch.Tensor
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        B, L, D = h.shape
        C = self.chunk_size
        num_chunks = L // C
        if num_chunks < 2:
            return None
        h_trim = h[:, : num_chunks * C, :].view(B, num_chunks, C, D)
        chunk_means = h_trim.mean(dim=2)  # (B, N_c, D)
        chunk_lasts = h_trim[:, :, -1, :]  # (B, N_c, D)

        # Context from chunk c -> predict target chunk c+1 (strictly causal)
        ctx = torch.cat([chunk_means[:, :-1, :], chunk_lasts[:, :-1, :]], dim=-1)
        tgt = chunk_means[:, 1:, :].detach()
        return ctx, tgt

    def predict(self, ctx: torch.Tensor) -> torch.Tensor:
        h = self.in_norm(ctx)
        return self.out_norm(self.res_proj(h) + self.fc2(F.silu(self.fc1(h))))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """Compute chunk-to-chunk latent prediction loss (cosine + smooth L1)."""
        pair = self._chunk_context_and_target(h.float())
        if pair is None:
            return torch.zeros((), device=h.device, dtype=torch.float32)
        ctx, tgt = pair
        pred = self.predict(ctx)

        pred_n = F.normalize(pred, p=2, dim=-1)
        tgt_n = F.normalize(tgt, p=2, dim=-1)
        cos_loss = (1.0 - (pred_n * tgt_n).sum(dim=-1)).mean()
        l1_loss = F.smooth_l1_loss(pred, F.layer_norm(tgt, (self.d_model,)))
        return cos_loss + 0.25 * l1_loss

    @torch.no_grad()
    def compute_surprise(self, h: torch.Tensor) -> torch.Tensor:
        """Return per-sequence latent surprise Delta-E_JEPA in [0, 2]."""
        pair = self._chunk_context_and_target(h.float())
        if pair is None:
            return torch.zeros((h.size(0),), device=h.device, dtype=torch.float32)
        ctx, tgt = pair
        pred = self.predict(ctx)
        pred_n = F.normalize(pred, p=2, dim=-1)
        tgt_n = F.normalize(tgt, p=2, dim=-1)
        # Per-chunk cosine distance averaged over chunks -> shape (B,)
        return (1.0 - (pred_n * tgt_n).sum(dim=-1)).mean(dim=1)


class DualViewJEPALoss(nn.Module):
    """LLM-JEPA dual-view latent alignment loss for conversational/instruction SFT.

    Predicts the frozen-anchor semantic summary of an Assistant response (View 2)
    from the User prompt's final hidden state (View 1).
    """

    def __init__(self, d_model: int, hidden_mult: float = 1.0):
        super().__init__()
        self.d_model = d_model
        hidden = max(64, int(d_model * hidden_mult))
        self.net = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, hidden, bias=False),
            nn.SiLU(),
            nn.Linear(hidden, d_model, bias=False),
        )
        self.out_norm = nn.LayerNorm(d_model)
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(
        self,
        view1_context: torch.Tensor,
        view2_target: torch.Tensor,
    ) -> torch.Tensor:
        """Align predicted latent of View 2 with stop-gradient target View 2.

        Args:
            view1_context: (B, D) context representation (e.g., last user token).
            view2_target:  (B, D) target representation (e.g., mean assistant latent).
        """
        v1 = view1_context.float()
        v2 = view2_target.detach().float()
        pred = self.out_norm(v1 + self.net(v1))
        pred_n = F.normalize(pred, p=2, dim=-1)
        v2_n = F.normalize(v2, p=2, dim=-1)
        cos_loss = (1.0 - (pred_n * v2_n).sum(dim=-1)).mean()
        l1_loss = F.smooth_l1_loss(pred, F.layer_norm(v2, (self.d_model,)))
        return cos_loss + 0.25 * l1_loss


@torch.no_grad()
def measure_representation_geometry(z: torch.Tensor) -> Dict[str, float]:
    """Diagnose isotropy and dimensional collapse of latent representations.

    Returns:
        mean_abs:          Mean absolute coordinate mean (0 for isotropic N(0, I)).
        std_mean:          Average per-dimension std (1 for isotropic N(0, I)).
        off_diag_cov_rms:  RMS of off-diagonal covariance entries (0 = decorrelated).
        effective_rank:    Shannon-entropy effective rank of centered covariance.
        rank_utilization:  effective_rank / D in (0, 1].
    """
    D = z.shape[-1]
    x = z.reshape(-1, D).double()
    N = x.shape[0]
    if N < 4:
        return {
            "mean_abs": 0.0,
            "std_mean": 0.0,
            "off_diag_cov_rms": 0.0,
            "effective_rank": 0.0,
            "rank_utilization": 0.0,
            "degenerate": 1.0,
        }

    mean = x.mean(dim=0)
    xc = x - mean
    cov = torch.matmul(xc.t(), xc) / max(1, N - 1)
    diag = cov.diag().clamp(min=0.0)
    off_mask = ~torch.eye(D, device=x.device, dtype=torch.bool)
    off_rms = torch.sqrt(cov[off_mask].pow(2).mean().clamp(min=0.0))

    # Effective rank via strictly positive eigenvalues of centered covariance (zero-variance safe!)
    eigvals = torch.linalg.eigvalsh(cov).clamp(min=0.0)
    total_var = float(eigvals.sum().item())
    scale_ref = max(1.0, float(mean.pow(2).sum().item()))
    if not math.isfinite(total_var) or total_var <= 1e-10 * scale_ref:
        return {
            "mean_abs": round(float(mean.abs().mean().item()), 4),
            "std_mean": 0.0,
            "off_diag_cov_rms": 0.0,
            "effective_rank": 0.0,
            "rank_utilization": 0.0,
            "degenerate": 1.0,
        }

    pos_eigvals = eigvals[eigvals > 1e-12 * total_var]
    probs = pos_eigvals / pos_eigvals.sum()
    entropy = -(probs * torch.log(probs)).sum().item()
    eff_rank = math.exp(entropy)

    return {
        "mean_abs": round(float(mean.abs().mean().item()), 4),
        "std_mean": round(float(torch.sqrt(diag).mean().item()), 4),
        "off_diag_cov_rms": round(float(off_rms.item()), 4),
        "effective_rank": round(eff_rank, 2),
        "rank_utilization": round(eff_rank / D, 4),
        "degenerate": 0.0,
    }

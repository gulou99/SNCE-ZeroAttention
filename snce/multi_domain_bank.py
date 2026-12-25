"""Multi-Domain Sparse Schema Isolation with SIGReg-Anchored Mahalanobis/EMA Routing & Chunk-JEPA.

Key upgrades over 2-bank SNCE-SchemaIso v3:
  1. Arbitrary K >= 2 sequential domain expansion (add_domain_bank) with zero replay
     and exact 2-KB-per-domain diagonal statistics (mu_k, var_k).
  2. Exact closed-form multi-class pooled-variance Mahalanobis / Fisher gate that
     reduces mathematically identically to SchemaIso v3 when K=2, and approaches
     full-covariance Bayes optimality when anchor features are regularized by SIGReg.
  3. True sparse domain execution (sparse_top_m) so inference compute stays O(top_m)
     instead of scaling linearly with the number of domains K.
  4. Causal EMA running statistics (gate_ema_alpha) with O(1) recurrent state for
     rapid mid-stream domain switching inside long mixed-domain sequences.
  5. Configurable frozen anchor depth (anchor_layers >= 1) + integrated SIGReg,
     Chunk-JEPA future-latent prediction, and online latent surprise detection.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .jepa import ChunkJEPAPredictor, DualViewJEPALoss, SIGRegLoss
from .matrix_fhrr import MatrixFHRRMixer, RMSNorm


def causal_running_stats(h: torch.Tensor, ema_alpha: Optional[float] = None) -> torch.Tensor:
    """Compute strictly causal O(1)-state running summary of h: (B, L, D).

    - If ema_alpha is None: exact running prefix mean (1/t) * sum_{i=1}^t h_i.
    - If ema_alpha in (0, 1): variance-optimal Adaptive Causal EMA:
        lambda_t = max(1 / (t + 1), ema_alpha)
        s_0 = h_0
        s_t = (1 - lambda_t) * s_{t-1} + lambda_t * h_t
      Matches exact prefix mean during warmup (t + 1 <= 1 / ema_alpha) to minimize
      cold-start variance, then transitions smoothly into fixed-window EMA for rapid
      mid-stream domain switching. Numerically identical to step-by-step decoding.
    """
    B, L, D = h.shape
    hf = h.float()
    if ema_alpha is None:
        denom = torch.arange(1, L + 1, device=h.device, dtype=torch.float32).view(1, L, 1)
        return torch.cumsum(hf, dim=1) / denom

    alpha = float(ema_alpha)
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"ema_alpha must be in (0, 1), got {alpha}")
    decay = 1.0 - alpha

    # Warmup phase where 1 / (t + 1) >= alpha -> exact running prefix mean
    warmup_len = min(L, max(1, int(1.0 / alpha)))
    denom_w = torch.arange(1, warmup_len + 1, device=h.device, dtype=torch.float32).view(1, warmup_len, 1)
    prefix = torch.cumsum(hf[:, :warmup_len, :], dim=1) / denom_w
    if L <= warmup_len:
        return prefix

    # Post-warmup phase: exact fixed-alpha EMA starting from state = prefix[:, -1, :]
    outs = [prefix]
    state = prefix[:, -1, :]
    chunk = 512
    for start in range(warmup_len, L, chunk):
        end = min(L, start + chunk)
        c_len = end - start
        hc = hf[:, start:end, :]
        idx = torch.arange(c_len, device=h.device, dtype=torch.float32)
        diff = idx.unsqueeze(1) - idx.unsqueeze(0)
        mask = diff >= 0
        w = torch.zeros((c_len, c_len), device=h.device, dtype=torch.float32)
        w[mask] = alpha * torch.pow(decay, diff[mask])
        prior_w = torch.pow(decay, idx + 1.0).view(1, c_len, 1)
        out_c = prior_w * state.unsqueeze(1) + torch.matmul(w, hc)
        outs.append(out_c)
        state = out_c[:, -1, :]
    return torch.cat(outs, dim=1)


class DomainExpertBank(nn.Module):
    """Single domain's Top-K Sparse Schema Bank (router + low-rank experts U, V)."""

    def __init__(self, d_model: int, num_schemas: int = 4, top_k: int = 2, rank: int = 256):
        super().__init__()
        self.num_schemas = num_schemas
        self.top_k = top_k
        self.router = nn.Linear(d_model, num_schemas, bias=False)
        self.U = nn.Parameter(torch.randn(num_schemas, d_model, rank) * 0.02)
        self.V = nn.Parameter(torch.randn(num_schemas, rank, d_model) * 0.02)

    def forward(self, flat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        logits = self.router(flat)
        probs = F.softmax(logits.float(), dim=-1)
        top_v, top_i = torch.topk(logits, k=self.top_k, dim=-1)
        gates_k = F.softmax(top_v, dim=-1).to(flat.dtype)

        one_hot = torch.zeros_like(probs)
        one_hot.scatter_(1, top_i, 1.0 / self.top_k)
        aux = self.num_schemas * (probs.mean(dim=0) * one_hot.mean(dim=0)).sum()

        G = torch.zeros(flat.shape[0], self.num_schemas, device=flat.device, dtype=flat.dtype)
        G.scatter_(1, top_i, gates_k)
        h = F.silu(torch.einsum("nd,edr->ner", flat, self.U)) * G.unsqueeze(-1)
        return torch.einsum("ner,erd->nd", h, self.V), aux

    @torch.no_grad()
    def copy_from(self, other: "DomainExpertBank") -> None:
        self.router.weight.copy_(other.router.weight)
        self.U.copy_(other.U)
        self.V.copy_(other.V)


class MultiDomainSchemaBank(nn.Module):
    """Dynamically expandable K-domain Schema Bank with true sparse Top-M execution."""

    def __init__(
        self,
        d_model: int,
        num_schemas_per_bank: int = 4,
        top_k: int = 2,
        rank: int = 256,
        shared_rank: int = 256,
        init_domains: int = 1,
        sparse_top_m: Optional[int] = 2,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_schemas_per_bank = num_schemas_per_bank
        self.top_k = top_k
        self.rank = rank
        self.sparse_top_m = sparse_top_m

        self.shared_u = nn.Linear(d_model, shared_rank, bias=False)
        self.shared_v = nn.Linear(shared_rank, d_model, bias=False)
        self.banks = nn.ModuleList([
            DomainExpertBank(d_model, num_schemas_per_bank, top_k, rank)
            for _ in range(init_domains)
        ])

    @property
    def num_domains(self) -> int:
        return len(self.banks)

    def add_domain_bank(self, warm_start_from: Optional[int] = None) -> DomainExpertBank:
        device = self.shared_u.weight.device
        dtype = self.shared_u.weight.dtype
        new_bank = DomainExpertBank(
            self.d_model, self.num_schemas_per_bank, self.top_k, self.rank
        ).to(device=device, dtype=dtype)
        nn.init.normal_(new_bank.router.weight, mean=0.0, std=0.02)
        if warm_start_from is not None:
            new_bank.copy_from(self.banks[warm_start_from])
        self.banks.append(new_bank)
        return new_bank

    def forward(
        self,
        x: torch.Tensor,
        gate_probs: Optional[torch.Tensor] = None,
        force_domain: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, L, D = x.shape
        flat = x.reshape(B * L, D)
        shared_out = self.shared_v(F.silu(self.shared_u(flat)))
        zero_aux = torch.zeros((), device=x.device, dtype=torch.float32)

        if force_domain is not None:
            b_out, aux = self.banks[force_domain](flat)
            # Only return aux_loss for domain 0 pretraining; isolated continual domains keep aux=0
            return (shared_out + b_out).view(B, L, D), (aux if force_domain == 0 else zero_aux)

        if gate_probs is None or self.num_domains == 1:
            b_out, aux = self.banks[0](flat)
            return (shared_out + b_out).view(B, L, D), aux

        K = self.num_domains
        gp = gate_probs.reshape(B * L, K)

        # True sparse domain execution when sparse_top_m < K (avoids O(K) compute growth)
        if self.sparse_top_m is not None and self.sparse_top_m < K:
            top_w, top_idx = torch.topk(gp, k=self.sparse_top_m, dim=-1)
            top_w = (top_w / top_w.sum(dim=-1, keepdim=True).clamp(min=1e-6)).to(flat.dtype)
            blended = torch.zeros_like(flat)
            for k in range(K):
                mask = top_idx == k  # (N, top_m)
                if mask.any():
                    rows, m_pos = torch.where(mask)
                    bk_out, _ = self.banks[k](flat[rows])
                    blended.index_add_(0, rows, bk_out * top_w[rows, m_pos].unsqueeze(-1))
            return (shared_out + blended).view(B, L, D), zero_aux

        # Dense blending when K <= sparse_top_m (e.g., K=2, top_m=2 -> identical to SchemaIso v3)
        gp_cast = gp.to(flat.dtype)
        blended = torch.zeros_like(flat)
        for k in range(K):
            wk = gp_cast[:, k : k + 1]
            # Skip completely inactive domains (useful for fixed_gate_weights ablations)
            if wk.max().item() <= 1e-7:
                continue
            bk_out, _ = self.banks[k](flat)
            blended = blended + wk * bk_out
        return (shared_out + blended).view(B, L, D), zero_aux


class SNCEJEPAModel(nn.Module):
    """SNCE-JEPA: Zero-Attention Matrix-FHRR + SIGReg-Anchored Multi-Domain Fisher/EMA Isolation.

    Unifies:
      - 2D Matrix-FHRR delta-erasure memory (exact chunkwise WY + O(1) recurrent decoding)
      - SIGReg isotropic Gaussian regularization on frozen anchor layer(s)
      - Multi-domain (K >= 2) closed-form diagonal Mahalanobis / Fisher routing
      - Global prefix mean OR O(1) causal EMA gate for mid-stream domain switching
      - Chunk-to-Chunk JEPA future-latent predictor & online OOD surprise scoring
      - Optional Dual-View LLM-JEPA alignment head for SFT
    """

    def __init__(
        self,
        vocab_size: int = 50304,
        d_model: int = 512,
        num_layers: int = 8,
        num_heads: int = 8,
        num_schemas_per_bank: int = 4,
        top_k: int = 2,
        rank: int = 256,
        shared_rank: int = 256,
        tau: float = 5.0,
        anchor_layers: int = 1,
        max_domains: int = 16,
        sparse_top_m: Optional[int] = 2,
        gate_ema_alpha: Optional[float] = None,
        chunk_size: int = 32,
        use_chunk_jepa: bool = True,
        use_dual_view_jepa: bool = False,
    ):
        super().__init__()
        if not (1 <= anchor_layers <= num_layers):
            raise ValueError(f"anchor_layers must be in [1, {num_layers}], got {anchor_layers}")

        self.config = dict(
            vocab_size=vocab_size,
            d_model=d_model,
            num_layers=num_layers,
            num_heads=num_heads,
            num_schemas_per_bank=num_schemas_per_bank,
            top_k=top_k,
            rank=rank,
            shared_rank=shared_rank,
            tau=tau,
            anchor_layers=anchor_layers,
            max_domains=max_domains,
            sparse_top_m=sparse_top_m,
            gate_ema_alpha=gate_ema_alpha,
            chunk_size=chunk_size,
            use_chunk_jepa=use_chunk_jepa,
            use_dual_view_jepa=use_dual_view_jepa,
        )
        self.d_model = d_model
        self.num_layers = num_layers
        self.anchor_layers = anchor_layers
        self.anchor_idx = anchor_layers - 1
        self.max_domains = max_domains
        self.tau = tau
        self.gate_ema_alpha = gate_ema_alpha

        self.emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([
            nn.ModuleDict({
                "norm1": RMSNorm(d_model),
                "mixer": MatrixFHRRMixer(d_model, num_heads=num_heads, chunk_size=chunk_size),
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
            for _ in range(num_layers)
        ])
        self.norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.emb.weight

        # JEPA regularizers & predictors
        self.sigreg = SIGRegLoss(num_slices=64, num_knots=17, t_max=3.0)
        self.chunk_jepa = ChunkJEPAPredictor(d_model, chunk_size=chunk_size) if use_chunk_jepa else None
        self.dual_view_jepa = DualViewJEPALoss(d_model) if use_dual_view_jepa else None

        # Multi-domain diagonal statistics buffers (2 KB/domain @ d=512, zero data replay!)
        self.register_buffer("domain_mu", torch.zeros(max_domains, d_model))
        self.register_buffer("domain_var", torch.ones(max_domains, d_model))
        self.register_buffer("num_registered_domains", torch.tensor(0, dtype=torch.long))
        # Closed-form linear discriminant cache: logits_k(h) = (W_k . h + b_k) / margin_scale
        self.register_buffer("disc_W", torch.zeros(max_domains, d_model))
        self.register_buffer("disc_b", torch.zeros(max_domains))
        self.register_buffer("disc_margin", torch.ones(()))
        self.register_buffer("routing_enabled", torch.tensor(False, dtype=torch.bool))

        self.apply(self._init_weights)
        # Preserve carefully calibrated Matrix-FHRR alpha/beta gate biases
        for blk in self.blocks:
            blk["mixer"].reset_gate_biases()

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
        # Layers from anchor_idx onward hold all active domain banks
        return self.blocks[self.anchor_idx]["schemas"].num_domains

    def extract_anchor_features(self, x: torch.Tensor) -> torch.Tensor:
        """Compute strictly invariant pre-schema features at layer `anchor_idx`."""
        h = self.emb(x)
        for li in range(self.anchor_idx + 1):
            blk = self.blocks[li]
            h = h + blk["mixer"](blk["norm1"](h))
            hn = blk["norm2"](h)
            if li == self.anchor_idx:
                return hn
            # Earlier anchor layers (< anchor_idx) stay strictly frozen on Domain 0
            s_out, _ = blk["schemas"](hn, gate_probs=None, force_domain=0)
            h = h + s_out
        raise RuntimeError("Unreachable")

    def compute_domain_gates(
        self, h_anchor: torch.Tensor, ema_alpha: Optional[float] = None
    ) -> torch.Tensor:
        """Strictly causal O(1)-state multi-domain Mahalanobis / Fisher gate probabilities.

        Returns:
            gate_probs: (B, L, K) where K = num_registered_domains.
        """
        K = int(self.num_registered_domains.item())
        if K <= 1:
            return torch.ones(
                (h_anchor.size(0), h_anchor.size(1), 1),
                device=h_anchor.device,
                dtype=torch.float32,
            )
        alpha = self.gate_ema_alpha if ema_alpha is None else ema_alpha
        running = causal_running_stats(h_anchor, ema_alpha=alpha)  # (B, L, D)
        W = self.disc_W[:K].float()  # (K, D)
        b = self.disc_b[:K].float()  # (K,)
        margin = self.disc_margin.float().clamp(min=1e-4)
        logits = (torch.einsum("bld,kd->blk", running, W) + b.view(1, 1, K)) / margin
        return F.softmax(self.tau * logits, dim=-1)

    def _rebuild_discriminant(self) -> None:
        """Recompute closed-form pooled-variance diagonal Mahalanobis / Fisher weights.

        Mathematical guarantee:
          When K=2, softmax(tau * (W h + b) / margin)[..., 1] is EXACTLY equal to
          sigmoid(tau * (w^T h + b_fisher) / margin_fisher) of SNCE-SchemaIso v3.
        """
        K = int(self.num_registered_domains.item())
        if K < 2:
            return
        mus = self.domain_mu[:K].float()  # (K, D)
        vars_ = self.domain_var[:K].float()  # (K, D)
        pooled_var = vars_.mean(dim=0) + 1e-3  # (D,)
        inv_var = 1.0 / pooled_var

        # Linear Gaussian discriminant: l_k(h) = (mu_k / pooled_var)^T h - 0.5 * sum(mu_k^2 / pooled_var)
        W = mus * inv_var.unsqueeze(0)  # (K, D)
        b = -0.5 * (mus.pow(2) * inv_var.unsqueeze(0)).sum(dim=-1)  # (K,)

        # Margin scale: median pairwise half-Mahalanobis squared distance
        # For K=2, there is only 1 pair -> exact match to 0.5 * w^T (mu2 - mu1)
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

    @torch.no_grad()
    def record_anchor_stats(
        self, chunks: torch.Tensor, domain_id: int, max_batches: int = 60, bs: int = 32
    ) -> Dict[str, float]:
        """Record zero-replay (mean, var) statistics of frozen anchor features for domain_id."""
        if not (0 <= domain_id < self.max_domains):
            raise ValueError(f"domain_id={domain_id} out of range [0, {self.max_domains})")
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
            s1 += hn.sum(dim=(0, 1))
            s2 += (hn * hn).sum(dim=(0, 1))
            cnt += inp.numel()

        mean = (s1 / max(1, cnt)).float()
        var = ((s2 / max(1, cnt)) - mean.double().pow(2)).clamp(min=1e-4).float()
        self.domain_mu[domain_id].copy_(mean)
        self.domain_var[domain_id].copy_(var)
        new_count = max(int(self.num_registered_domains.item()), domain_id + 1)
        self.num_registered_domains.fill_(new_count)
        if new_count >= 2:
            self._rebuild_discriminant()
        return {"domain_id": domain_id, "tokens_profiled": cnt, "mean_norm": round(float(mean.norm().item()), 4)}

    def add_and_activate_domain(
        self, warm_start_from: Optional[int] = 0
    ) -> Tuple[int, int]:
        """Freeze backbone & all previous domains, append a new isolated domain bank, and unlock only it.

        Returns:
            (new_domain_id, trainable_params)
        """
        new_domain_id = self.num_domains
        if new_domain_id >= self.max_domains:
            raise RuntimeError(f"Exceeded max_domains={self.max_domains}")

        for li in range(self.anchor_idx, self.num_layers):
            self.blocks[li]["schemas"].add_domain_bank(warm_start_from=warm_start_from)

        for p in self.parameters():
            p.requires_grad = False

        trainable = 0
        for li in range(self.anchor_idx, self.num_layers):
            bank = self.blocks[li]["schemas"].banks[new_domain_id]
            for p in bank.parameters():
                p.requires_grad = True
                trainable += p.numel()

        if self.dual_view_jepa is not None:
            for p in self.dual_view_jepa.parameters():
                p.requires_grad = True
                trainable += p.numel()

        return new_domain_id, trainable

    def forward(
        self,
        x: torch.Tensor,
        force_domain: Optional[int] = None,
        return_aux_dict: bool = False,
        compute_jepa: bool = False,
        fixed_gate_weights: Optional[torch.Tensor] = None,
        ema_alpha: Optional[float] = None,
    ):
        """Forward pass with optional SIGReg + Chunk-JEPA auxiliary losses and attribution hooks."""
        h = self.emb(x)
        tot_aux = torch.zeros((), device=x.device, dtype=torch.float32)
        gate_probs: Optional[torch.Tensor] = None
        h_anchor: Optional[torch.Tensor] = None

        for li, blk in enumerate(self.blocks):
            h = h + blk["mixer"](blk["norm1"](h))
            hn = blk["norm2"](h)

            if li < self.anchor_idx:
                # Frozen shared prefix layers before anchor point always use Domain 0
                s_out, aux = blk["schemas"](hn, gate_probs=None, force_domain=0)
            else:
                if li == self.anchor_idx:
                    h_anchor = hn
                    if fixed_gate_weights is not None:
                        w = fixed_gate_weights.to(device=x.device, dtype=torch.float32)
                        gate_probs = w.view(1, 1, -1).expand(x.size(0), x.size(1), -1)
                    elif bool(self.routing_enabled.item()) and force_domain is None:
                        gate_probs = self.compute_domain_gates(hn, ema_alpha=ema_alpha)
                s_out, aux = blk["schemas"](hn, gate_probs=gate_probs, force_domain=force_domain)

            h = h + s_out
            tot_aux = tot_aux + aux

        h_final = self.norm(h)
        logits = self.lm_head(h_final)
        mean_aux = tot_aux / self.num_layers

        if not return_aux_dict:
            return logits, mean_aux

        info: Dict[str, torch.Tensor] = {
            "aux_loss": mean_aux,
            "h_anchor": h_anchor,
            "h_final": h_final,
        }
        if gate_probs is not None:
            info["gate_probs"] = gate_probs

        if compute_jepa and h_anchor is not None:
            info["sigreg_loss"] = self.sigreg(h_anchor)
            if self.chunk_jepa is not None:
                # Deep self-supervision: supervise both anchor layer & final representation
                info["chunk_jepa_loss"] = 0.5 * self.chunk_jepa(h_anchor) + 0.5 * self.chunk_jepa(h_final)
            else:
                info["chunk_jepa_loss"] = torch.zeros((), device=x.device, dtype=torch.float32)
        else:
            info["sigreg_loss"] = torch.zeros((), device=x.device, dtype=torch.float32)
            info["chunk_jepa_loss"] = torch.zeros((), device=x.device, dtype=torch.float32)

        return logits, info

    @torch.no_grad()
    def compute_latent_surprise(self, x: torch.Tensor) -> torch.Tensor:
        """Online unsupervised domain-shift / OOD surprise score Delta-E_JEPA per sequence."""
        if self.chunk_jepa is None:
            raise RuntimeError("ChunkJEPAPredictor is disabled on this model.")
        self.eval()
        h_anchor = self.extract_anchor_features(x)
        return self.chunk_jepa.compute_surprise(h_anchor)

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
    ) -> Tuple[List[int], List[float]]:
        """True O(1) memory autoregressive generation with O(1) multi-domain causal gate."""
        self.eval()
        device = self.emb.weight.device
        dtype = self.emb.weight.dtype
        L = self.num_layers
        D = self.d_model
        H = self.blocks[0]["mixer"].num_heads
        dh = D // H

        conv_states = [torch.zeros(1, D, 3, device=device, dtype=dtype) for _ in range(L)]
        mem_states = [torch.zeros(1, H, dh, dh, device=device, dtype=torch.float32) for _ in range(L)]
        anchor_state = torch.zeros(D, device=device, dtype=torch.float32)
        anchor_cnt = 0

        alpha = self.gate_ema_alpha if ema_alpha is None else ema_alpha
        K = int(self.num_registered_domains.item())
        use_routing = bool(self.routing_enabled.item()) and force_domain is None and K >= 2
        last_probs: List[float] = [1.0] if K <= 1 else [0.0] * K
        stop_set = set(stop_ids or []) | {eos_id}

        def feed(tid: int) -> torch.Tensor:
            nonlocal anchor_state, anchor_cnt, last_probs
            x = self.emb(torch.tensor([tid], device=device, dtype=torch.long)).to(dtype)
            gp_t: Optional[torch.Tensor] = None
            for i, blk in enumerate(self.blocks):
                m_out, conv_states[i], mem_states[i] = blk["mixer"].step(
                    blk["norm1"](x), conv_states[i], mem_states[i]
                )
                x = x + m_out
                hn = blk["norm2"](x)
                if i < self.anchor_idx:
                    s_out, _ = blk["schemas"](hn.unsqueeze(1), gate_probs=None, force_domain=0)
                else:
                    if i == self.anchor_idx and use_routing:
                        hf = hn[0].float()
                        if alpha is None:
                            anchor_state = anchor_state + hf
                            anchor_cnt += 1
                            running = anchor_state / anchor_cnt
                        else:
                            anchor_cnt += 1
                            lam = max(1.0 / anchor_cnt, float(alpha))
                            if anchor_cnt == 1:
                                anchor_state = hf
                            else:
                                anchor_state = (1.0 - lam) * anchor_state + lam * hf
                            running = anchor_state
                        W = self.disc_W[:K].float()
                        b = self.disc_b[:K].float()
                        margin = self.disc_margin.float().clamp(min=1e-4)
                        logits_g = (torch.matmul(W, running) + b) / margin
                        probs = F.softmax(self.tau * logits_g, dim=-1)
                        last_probs = [round(float(v), 4) for v in probs.tolist()]
                        gp_t = probs.view(1, 1, K)
                    s_out, _ = blk["schemas"](hn.unsqueeze(1), gate_probs=gp_t, force_domain=force_domain)
                x = x + s_out.squeeze(1)
            return self.lm_head(self.norm(x)).float()[0]

        logits = None
        for tid in prompt_ids:
            logits = feed(tid)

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
            logits = feed(nxt)
        return generated, last_probs

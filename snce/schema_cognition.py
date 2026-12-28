"""Phase 13: Schema-Native Cognitive JEPA Architecture (`SNCESchemaJEPAEngine`).

Directly implements and causally tests the core psychological schema mechanisms highlighted in
cognitive science (Bartlett 1932; Piaget; Rumelhart & Ortony 1977; Gick & Holyoak 1983;
Johnson et al. 1993 Source Monitoring; Ghosh & Gilboa 2014) on top of the ultra-low-latency
12-layer non-generative candidate-scoring platform (`~197M` core / `~356M` total, `0` `lm_head`):

  1. **Orthogonal Structural-vs-Evidential Subspace Factorization (`z_struct ⊥ z_evid`)**:
     Decomposes pooled context & candidate states into:
       - `z_struct` (`D/2`): Abstract relational/role structure subspace regularized by
         **Entity-Invariant JEPA Alignment** (`Pred_struct(z_struct(x)) -> sg(z_struct(x_renamed))`),
         **Candidate Predictive Alignment** (`Pred_cand(z_struct_ctx) -> sg(z_struct_cand^+)`),
         and LeJEPA `SIGReg` anti-collapse.
       - `z_evid` (`D/2`): Evidential provenance & conflict subspace predicting TWO **decoupled**
         cognitive outputs from text alone (zero gold masks at inference!):
           * `source_head`: 4-class (`observed`, `rule_inferred`, `typical_default`, `insufficient_evidence`)
           * `conflict_head`: 3-class (`none`, `schema_conflict`, `text_conflict`)
     Cross-covariance orthogonality penalty `L_orth = ||Cov(z_struct, z_evid)||_F^2` prevents
     surface entity/evidential shortcuts from leaking into relational role representations.

  2. **Evidentially-Gated Schema Energy (`E_schema`)**:
     Explicitly modulates candidate compatibility energy with predicted `(p_source, p_conflict)`
     so omitted facts (`insufficient_evidence`) and text contradictions (`text_conflict`) suppress
     default-completion hallucinations without crippling valid obligation/rule inferences.

  3. **Piagetian Surprise-Consistency Accommodation Gate (`SchemaAccommodationController`)**:
     Separates single conditional exceptions (stored in episodic buffer without overwriting
     general `z_struct` rules -> **Assimilation**) from repeated consistent cross-entity
     evidence (`>= 2` distinct entities shifting `z_struct` coherently -> **Accommodation**,
     updating shared relational rules so brand-new unseen entities transfer immediately while
     untouched control schemas remain preserved).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .jepa import SIGRegLoss
from .jepa_understand import AttentionPool
from .latent_jepa_thinker import ToggleLoRALinear, attach_toggle_lora_


SOURCE_LABELS = ("observed", "rule_inferred", "typical_default", "insufficient_evidence")
CONFLICT_LABELS = ("none", "schema_conflict", "text_conflict")


class SNCESchemaJEPAEngine(nn.Module):
    """Schema-Native 12-Layer JEPA Engine with Decoupled Source/Conflict Heads & Structural Factorization."""

    def __init__(
        self,
        backbone_core: nn.Module,
        d_model: int,
        num_layers: int = 12,
        lora_rank: int = 32,
        lora_alpha: float = 64.0,
        use_schema_factorization: bool = True,
        use_evidential_gate: bool = True,
        use_jepa_scoring: bool = True,
        enable_jepa_predictor: bool = True,
        match_capacity_when_plain: bool = True,
    ):
        super().__init__()
        self.core = backbone_core
        self.d_model = int(d_model)
        self.d_sub = max(32, self.d_model // 2)
        self.num_layers = int(num_layers)
        self.use_schema_factorization = bool(use_schema_factorization)
        self.use_evidential_gate = bool(use_evidential_gate)
        self.use_jepa_scoring = bool(use_jepa_scoring)
        self.has_jepa_predictor = bool(enable_jepa_predictor)

        if hasattr(self.core, "layers") and len(self.core.layers) > num_layers:
            self.core.layers = nn.ModuleList(list(self.core.layers)[:num_layers])
            if hasattr(self.core, "config"):
                self.core.config.num_hidden_layers = num_layers

        dev = next(self.core.parameters()).device
        self.lora_modules: List[ToggleLoRALinear] = attach_toggle_lora_(
            self.core, rank=lora_rank, alpha=lora_alpha, dropout=0.05
        )
        if hasattr(self.core, "norm"):
            for p in self.core.norm.parameters():
                p.requires_grad = True

        self.ctx_pool = AttentionPool(d_model).to(dev)
        self.cand_pool = AttentionPool(d_model).to(dev)

        # Subspace projections: always exist in schema mode; in plain mode we match active parameter count cleanly
        if self.use_schema_factorization:
            self.struct_proj = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, self.d_sub, bias=False),
            ).to(dev)
            self.evid_proj = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, self.d_sub, bias=False),
            ).to(dev)
            j_dim = self.d_sub
        else:
            self.struct_proj = None
            self.evid_proj = None
            j_dim = d_model

        # JEPA Predictors (candidate prediction + entity-invariant structural prediction)
        if self.has_jepa_predictor:
            self.jepa_cand_pred: Optional[nn.Module] = nn.Sequential(
                nn.LayerNorm(j_dim),
                nn.Linear(j_dim, j_dim, bias=False),
                nn.SiLU(),
                nn.Linear(j_dim, j_dim, bias=False),
            ).to(dev)
            nn.init.normal_(self.jepa_cand_pred[-1].weight, mean=0.0, std=0.02)
            self.jepa_energy_weight = nn.Parameter(torch.tensor(0.5, device=dev))
        else:
            self.jepa_cand_pred = None
            self.register_buffer("jepa_energy_weight", torch.tensor(0.0, device=dev))

        if self.use_schema_factorization:
            self.jepa_struct_inv_pred: Optional[nn.Module] = nn.Sequential(
                nn.LayerNorm(self.d_sub),
                nn.Linear(self.d_sub, self.d_sub, bias=False),
                nn.SiLU(),
                nn.Linear(self.d_sub, self.d_sub, bias=False),
            ).to(dev)
            nn.init.normal_(self.jepa_struct_inv_pred[-1].weight, mean=0.0, std=0.02)
        else:
            self.jepa_struct_inv_pred = None

        # Decoupled Source Monitoring (4-class) & Independent Conflict Detection (3-class) heads
        evid_in_dim = self.d_sub if self.use_schema_factorization else d_model
        self.source_head = nn.Sequential(
            nn.LayerNorm(evid_in_dim),
            nn.Dropout(0.10),
            nn.Linear(evid_in_dim, 128),
            nn.SiLU(),
            nn.Linear(128, len(SOURCE_LABELS)),
        ).to(dev)
        self.conflict_head = nn.Sequential(
            nn.LayerNorm(evid_in_dim),
            nn.Dropout(0.10),
            nn.Linear(evid_in_dim, 128),
            nn.SiLU(),
            nn.Linear(128, len(CONFLICT_LABELS)),
        ).to(dev)

        # Compatibility Energy Head E_phi
        # Feature dim: [u_ctx, u_cand, u_ctx * u_cand, |u_ctx - u_cand|] (+ evidential gate probs when enabled)
        gate_dim = (len(SOURCE_LABELS) + len(CONFLICT_LABELS)) if self.use_evidential_gate else 0
        in_e_dim = d_model * 4 + gate_dim
        # Equal-active-capacity matching for plain baseline so param difference is ~0!
        ebt_hidden = 256
        if (not self.use_schema_factorization) and (not self.has_jepa_predictor) and match_capacity_when_plain:
            # Schema mode adds struct_proj (D*D/2) + evid_proj (D*D/2) + 2 predictors (2*(D/2)^2 * 2 = D^2) = 2*D^2
            # Match inside ebt_head: 4*D*extra_h ≈ 2*D^2 => extra_h ≈ D/2
            ebt_hidden = 256 + max(64, d_model // 2)

        self.ebt_head = nn.Sequential(
            nn.LayerNorm(in_e_dim),
            nn.Dropout(0.15),
            nn.Linear(in_e_dim, ebt_hidden),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(ebt_hidden, 1),
        ).to(dev)

        # Evidentially-gated candidate bias (allows source/conflict predictions to directly modulate candidate energy!)
        if self.use_evidential_gate:
            self.evid_gate_mod: Optional[nn.Module] = nn.Sequential(
                nn.Linear(d_model + gate_dim, 128),
                nn.SiLU(),
                nn.Linear(128, 1),
            ).to(dev)
            nn.init.normal_(self.evid_gate_mod[-1].weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.evid_gate_mod[-1].bias)
        else:
            self.evid_gate_mod = None

        self.sigreg = SIGRegLoss(num_slices=64, num_knots=9)

    def count_params(self) -> Dict[str, float]:
        emb_p = sum(p.numel() for p in self.core.embed_tokens.parameters()) if hasattr(self.core, "embed_tokens") else 0
        core_all = sum(p.numel() for p in self.core.parameters())
        head_mods = [
            m
            for m in (
                self.ctx_pool,
                self.cand_pool,
                self.struct_proj,
                self.evid_proj,
                self.jepa_cand_pred,
                self.jepa_struct_inv_pred,
                self.source_head,
                self.conflict_head,
                self.ebt_head,
                self.evid_gate_mod,
            )
            if m is not None
        ]
        head_p = sum(p.numel() for m in head_mods for p in m.parameters()) + (
            1 if isinstance(self.jepa_energy_weight, nn.Parameter) else 0
        )
        trainable_p = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "total_m": round((core_all + head_p) / 1e6, 2),
            "transformer_core_m": round((core_all - emb_p) / 1e6, 2),
            "head_m": round(head_p / 1e6, 2),
            "trainable_m": round(trainable_p / 1e6, 2),
        }

    def trainable_param_groups(self, lr: float) -> List[Dict[str, Any]]:
        lora_p = [p for m in self.lora_modules for p in (m.lora_a.weight, m.lora_b.weight)]
        lora_ids = {id(p) for p in lora_p}
        head_p = [p for p in self.parameters() if p.requires_grad and id(p) not in lora_ids]
        return [
            {"params": lora_p, "lr": lr, "weight_decay": 0.01},
            {"params": head_p, "lr": lr * 2.0, "weight_decay": 0.01},
        ]

    @staticmethod
    def cross_subspace_orthogonality_loss(z_a: torch.Tensor, z_b: torch.Tensor) -> torch.Tensor:
        """Penalize linear correlation between structural (`z_struct`) and evidential (`z_evid`) subspaces."""
        if z_a.size(0) < 4:
            return z_a.new_zeros(())
        a = z_a - z_a.mean(dim=0, keepdim=True)
        b = z_b - z_b.mean(dim=0, keepdim=True)
        a = a / a.std(dim=0, keepdim=True).clamp(min=1e-4)
        b = b / b.std(dim=0, keepdim=True).clamp(min=1e-4)
        cross_cov = torch.matmul(a.t(), b) / max(1, z_a.size(0) - 1)
        return cross_cov.pow(2).mean()

    def encode_pairs(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        ctx_mask: torch.Tensor,
        cand_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        out = self.core(input_ids=input_ids, attention_mask=attention_mask, use_cache=False, return_dict=True)
        h = out.last_hidden_state
        u_ctx = self.ctx_pool(h, ctx_mask)      # strictly causal: depends ONLY on context x!
        u_cand = self.cand_pool(h, cand_mask)   # joint representation of (x, y)

        if self.use_schema_factorization and self.struct_proj is not None and self.evid_proj is not None:
            z_struct_ctx = self.struct_proj(u_ctx)
            z_struct_cand = self.struct_proj(u_cand)
            z_evid_ctx = self.evid_proj(u_ctx)
            z_evid_cand = self.evid_proj(u_cand)
            rep_ctx = torch.cat([z_struct_ctx, z_evid_ctx], dim=-1)
            rep_cand = torch.cat([z_struct_cand, z_evid_cand], dim=-1)
            j_ctx, j_cand = z_struct_ctx, z_struct_cand
        else:
            z_struct_ctx = u_ctx
            z_struct_cand = u_cand
            z_evid_ctx = u_ctx
            z_evid_cand = u_cand
            rep_ctx, rep_cand = u_ctx, u_cand
            j_ctx, j_cand = u_ctx, u_cand

        # Decoupled Source Monitoring & Independent Conflict predictions (strictly from causal context!)
        source_logits = self.source_head(z_evid_ctx)
        conflict_logits = self.conflict_head(z_evid_ctx)
        p_src = F.softmax(source_logits, dim=-1)
        p_conf = F.softmax(conflict_logits, dim=-1)

        # JEPA Predictive Discrepancy on structural subspace
        if self.jepa_cand_pred is not None:
            pred_cand = j_ctx + self.jepa_cand_pred(j_ctx)
            e_jepa = 1.0 - (F.normalize(pred_cand, dim=-1) * F.normalize(j_cand, dim=-1)).sum(dim=-1)
        else:
            pred_cand = j_ctx
            e_jepa = u_ctx.new_zeros(u_ctx.size(0))

        # Main Compatibility Energy Head
        c_n = F.layer_norm(rep_ctx, (rep_ctx.size(-1),))
        y_n = F.layer_norm(rep_cand, (rep_cand.size(-1),))
        feats = [c_n, y_n, c_n * y_n, (c_n - y_n).abs()]
        if self.use_evidential_gate:
            feats.extend([p_src, p_conf])
        e_ebt = self.ebt_head(torch.cat(feats, dim=-1)).squeeze(-1)

        if self.use_evidential_gate and self.evid_gate_mod is not None:
            e_gate = self.evid_gate_mod(torch.cat([y_n, p_src, p_conf], dim=-1)).squeeze(-1)
            e_ebt = e_ebt + e_gate

        if self.use_jepa_scoring and self.jepa_cand_pred is not None:
            energy = e_ebt + F.softplus(self.jepa_energy_weight) * e_jepa
        else:
            energy = e_ebt

        return {
            "energy": energy,
            "u_ctx": u_ctx,
            "u_cand": u_cand,
            "z_struct_ctx": z_struct_ctx,
            "z_struct_cand": z_struct_cand,
            "z_evid_ctx": z_evid_ctx,
            "pred_cand": pred_cand,
            "source_logits": source_logits,
            "conflict_logits": conflict_logits,
        }

    def forward_schema_batch(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        ctx_mask: torch.Tensor,
        cand_mask: torch.Tensor,
        group_sizes: Sequence[int],
        labels: Optional[torch.Tensor] = None,
        source_labels: Optional[torch.Tensor] = None,
        conflict_labels: Optional[torch.Tensor] = None,
        schema_group_ids: Optional[Sequence[int]] = None,
        lambda_jepa: float = 0.6,
        lambda_sigreg: float = 0.15,
        lambda_source: float = 0.5,
        lambda_conflict: float = 0.5,
        lambda_struct_inv: float = 0.4,
        lambda_orth: float = 0.1,
    ) -> Dict[str, Any]:
        """Forward + multi-objective Schema-JEPA loss with strictly causal zero-mask inference."""
        enc = self.encode_pairs(input_ids, attention_mask, ctx_mask, cand_mask)
        energy = enc["energy"]

        group_energies: List[torch.Tensor] = []
        ctx_indices: List[int] = []
        pos_indices: List[int] = []
        offset = 0
        for g_i, g_sz in enumerate(group_sizes):
            group_energies.append(energy[offset : offset + g_sz])
            ctx_indices.append(offset)
            if labels is not None:
                pos_indices.append(offset + int(labels[g_i].item()))
            offset += g_sz

        ctx_idx_t = torch.tensor(ctx_indices, device=energy.device, dtype=torch.long)
        g_src_logits = enc["source_logits"][ctx_idx_t]
        g_conf_logits = enc["conflict_logits"][ctx_idx_t]
        preds = [int(ge.argmin().item()) for ge in group_energies]
        src_preds = g_src_logits.argmax(dim=-1).tolist()
        conf_preds = g_conf_logits.argmax(dim=-1).tolist()

        if labels is None:
            return {
                "preds": preds,
                "source_preds": src_preds,
                "conflict_preds": conf_preds,
                "group_energies": [ge.detach() for ge in group_energies],
                "z_struct_ctx": enc["z_struct_ctx"][ctx_idx_t].detach(),
                "z_evid_ctx": enc["z_evid_ctx"][ctx_idx_t].detach(),
                "u_ctx": enc["u_ctx"][ctx_idx_t].detach(),
                "u_cand": enc["u_cand"].detach(),
            }

        # 1. Contrastive Candidate Energy Ranking Loss
        loss_energy = torch.stack(
            [F.cross_entropy((-ge).unsqueeze(0), labels[g_i : g_i + 1]) for g_i, ge in enumerate(group_energies)]
        ).mean()

        pos_idx_t = torch.tensor(pos_indices, device=energy.device, dtype=torch.long)
        z_sc_ctx = enc["z_struct_ctx"][ctx_idx_t]
        z_sc_pos = enc["z_struct_cand"][pos_idx_t]
        z_ev_ctx = enc["z_evid_ctx"][ctx_idx_t]
        pred_pos = enc["pred_cand"][pos_idx_t]

        # 2. Causal JEPA Predictive Alignment: Pred(z_struct_ctx) -> sg(z_struct_cand^+)
        if lambda_jepa > 0.0 and self.jepa_cand_pred is not None:
            loss_jepa = (
                1.0 - (F.normalize(pred_pos, dim=-1) * F.normalize(z_sc_pos.detach(), dim=-1)).sum(dim=-1)
            ).mean()
        else:
            loss_jepa = loss_energy.new_zeros(())

        # 3. LeJEPA SIGReg Isotropic Regularization
        if lambda_sigreg > 0.0 and z_sc_ctx.size(0) >= 4:
            loss_sigreg = 0.5 * (
                self.sigreg(F.layer_norm(z_sc_ctx, (z_sc_ctx.size(-1),)))
                + self.sigreg(F.layer_norm(z_sc_pos, (z_sc_pos.size(-1),)))
            )
        else:
            loss_sigreg = loss_energy.new_zeros(())

        # 4. Decoupled Source Monitoring Loss (only on items with valid source label >= 0)
        if source_labels is not None and lambda_source > 0.0:
            valid_s = source_labels >= 0
            if valid_s.any():
                loss_source = F.cross_entropy(g_src_logits[valid_s], source_labels[valid_s])
            else:
                loss_source = loss_energy.new_zeros(())
        else:
            loss_source = loss_energy.new_zeros(())

        # 5. Independent Conflict Detection Loss (class-balanced so schema/text conflicts never collapse to majority!)
        if conflict_labels is not None and lambda_conflict > 0.0:
            valid_c = conflict_labels >= 0
            if valid_c.any():
                c_weights = torch.tensor([1.0, 3.0, 3.0], device=g_conf_logits.device, dtype=g_conf_logits.dtype)
                loss_conflict = F.cross_entropy(g_conf_logits[valid_c], conflict_labels[valid_c], weight=c_weights)
            else:
                loss_conflict = loss_energy.new_zeros(())
        else:
            loss_conflict = loss_energy.new_zeros(())

        # 6. Entity-Invariant Relational JEPA Alignment across renamed isomorphic training pairs!
        loss_struct_inv = loss_energy.new_zeros(())
        if (
            self.use_schema_factorization
            and self.jepa_struct_inv_pred is not None
            and lambda_struct_inv > 0.0
            and schema_group_ids is not None
        ):
            by_gid: Dict[int, List[int]] = {}
            for i_g, gid in enumerate(schema_group_ids):
                if gid >= 0:
                    by_gid.setdefault(int(gid), []).append(i_g)
            pair_losses: List[torch.Tensor] = []
            for idxs in by_gid.values():
                if len(idxs) >= 2:
                    i0, i1 = idxs[0], idxs[1]
                    p0 = z_sc_ctx[i0] + self.jepa_struct_inv_pred(z_sc_ctx[i0])
                    p1 = z_sc_ctx[i1] + self.jepa_struct_inv_pred(z_sc_ctx[i1])
                    l01 = 1.0 - (F.normalize(p0, dim=-1) * F.normalize(z_sc_ctx[i1].detach(), dim=-1)).sum()
                    l10 = 1.0 - (F.normalize(p1, dim=-1) * F.normalize(z_sc_ctx[i0].detach(), dim=-1)).sum()
                    pair_losses.append(0.5 * (l01 + l10))
            if pair_losses:
                loss_struct_inv = torch.stack(pair_losses).mean()

        # 7. Subspace Orthogonality (z_struct ⊥ z_evid)
        if self.use_schema_factorization and lambda_orth > 0.0:
            loss_orth = self.cross_subspace_orthogonality_loss(z_sc_ctx, z_ev_ctx)
        else:
            loss_orth = loss_energy.new_zeros(())

        total_loss = (
            loss_energy
            + lambda_jepa * loss_jepa
            + lambda_sigreg * loss_sigreg
            + lambda_source * loss_source
            + lambda_conflict * loss_conflict
            + lambda_struct_inv * loss_struct_inv
            + lambda_orth * loss_orth
        )
        return {
            "loss": total_loss,
            "loss_energy": loss_energy.detach(),
            "loss_jepa": loss_jepa.detach(),
            "loss_sigreg": loss_sigreg.detach(),
            "loss_source": loss_source.detach(),
            "loss_conflict": loss_conflict.detach(),
            "loss_struct_inv": loss_struct_inv.detach(),
            "loss_orth": loss_orth.detach(),
            "preds": preds,
            "source_preds": src_preds,
            "conflict_preds": conf_preds,
            "z_struct_ctx": z_sc_ctx.detach(),
        }

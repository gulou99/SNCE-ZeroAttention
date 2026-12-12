"""Sparse Schema Channel Bank and Dual-Bank Cognitive Schema Isolation Modules."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class SparseSchemaChannelBank(nn.Module):
    """Top-K Sparse Schema Bank with shared residual pathway (for large-scale pretraining)."""

    def __init__(self, d_model: int, num_schemas: int = 8, top_k: int = 2, rank: int = 512, shared_rank: int = 384):
        super().__init__()
        self.num_schemas = num_schemas
        self.top_k = top_k
        self.router = nn.Linear(d_model, num_schemas, bias=False)
        self.U = nn.Parameter(torch.randn(num_schemas, d_model, rank) * 0.02)
        self.V = nn.Parameter(torch.randn(num_schemas, rank, d_model) * 0.02)
        self.shared_u = nn.Linear(d_model, shared_rank, bias=False)
        self.shared_v = nn.Linear(shared_rank, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, L, D = x.shape
        flat = x.reshape(B * L, D)
        logits = self.router(flat)
        probs = F.softmax(logits.float(), dim=-1)
        top_v, top_i = torch.topk(logits, k=self.top_k, dim=-1)
        gates_k = F.softmax(top_v, dim=-1).to(flat.dtype)

        one_hot = torch.zeros_like(probs)
        one_hot.scatter_(1, top_i, 1.0 / self.top_k)
        aux_loss = self.num_schemas * (probs.mean(dim=0) * one_hot.mean(dim=0)).sum()

        G = torch.zeros(flat.shape[0], self.num_schemas, device=flat.device, dtype=flat.dtype)
        G.scatter_(1, top_i, gates_k)
        out = self.shared_v(F.silu(self.shared_u(flat)))
        h = F.silu(torch.einsum("nd,edr->ner", flat, self.U)) * G.unsqueeze(-1)
        out = out + torch.einsum("ner,erd->nd", h, self.V)
        return out.view(B, L, D), aux_loss


class GatedDualSchemaBank(nn.Module):
    """Domain-Isolated Schema Bank driven by a Frozen Layer-0 Invariant Fisher Cognitive Gate."""

    def __init__(
        self,
        d_model: int,
        num_schemas_per_bank: int = 4,
        top_k: int = 2,
        rank: int = 256,
        shared_rank: int = 256,
    ):
        super().__init__()
        self.num_schemas = num_schemas_per_bank
        self.top_k = top_k
        self.shared_u = nn.Linear(d_model, shared_rank, bias=False)
        self.shared_v = nn.Linear(shared_rank, d_model, bias=False)

        self.router1 = nn.Linear(d_model, num_schemas_per_bank, bias=False)
        self.U1 = nn.Parameter(torch.randn(num_schemas_per_bank, d_model, rank) * 0.02)
        self.V1 = nn.Parameter(torch.randn(num_schemas_per_bank, rank, d_model) * 0.02)

        self.router2 = nn.Linear(d_model, num_schemas_per_bank, bias=False)
        self.U2 = nn.Parameter(torch.randn(num_schemas_per_bank, d_model, rank) * 0.02)
        self.V2 = nn.Parameter(torch.randn(num_schemas_per_bank, rank, d_model) * 0.02)

    def _run_bank(
        self, flat: torch.Tensor, router: nn.Linear, U: nn.Parameter, V: nn.Parameter
    ) -> Tuple[torch.Tensor, torch.Tensor]:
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

    def forward(
        self, x: torch.Tensor, g2: Optional[torch.Tensor] = None, force_bank: Optional[int] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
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
        blended = (1.0 - g2_flat) * b1_out + g2_flat * b2_out
        return (shared_out + blended).view(B, L, D), torch.zeros((), device=x.device, dtype=torch.float32)

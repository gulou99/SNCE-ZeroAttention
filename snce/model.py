"""Full Zero-Attention SNCE Language Models:
  - SNCEMatrixModel: Production pretraining & O(1) zero-KV-cache recurrent generation.
  - SNCESchemaIsoModel: Frozen Layer-0 Invariant Fisher Cognitive Schema Isolation for continual adaptation.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .fisher_schema_bank import GatedDualSchemaBank, SparseSchemaChannelBank
from .matrix_fhrr import MatrixFHRRMixer, RMSNorm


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


class SNCEMatrixModel(nn.Module):
    """100% Zero-Attention SNCE-Matrix-Chat Language Model (O(1) Inference State)."""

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
        for m in self.modules():
            if isinstance(m, MatrixFHRRMixer):
                m.reset_gate_biases()

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.emb(x)
        tot_aux = torch.zeros((), device=x.device, dtype=torch.float32)
        for blk in self.blocks:
            h, aux = blk(h)
            tot_aux = tot_aux + aux
        return self.lm_head(self.norm(h)), tot_aux / len(self.blocks)

    @torch.no_grad()
    def generate_recurrent(
        self,
        prompt_ids: List[int],
        max_new_tokens: int = 64,
        temperature: float = 0.7,
        top_p: float = 0.9,
        eos_id: int = 50256,
        stop_ids: Optional[List[int]] = None,
    ) -> List[int]:
        """True O(1) memory autoregressive generation with ZERO KV cache."""
        self.eval()
        device = self.emb.weight.device
        dtype = self.emb.weight.dtype
        L = self.config["num_layers"]
        D = self.config["d_model"]
        H = self.config["num_heads"]
        dh = D // H

        conv_states = [torch.zeros(1, D, 3, device=device, dtype=dtype) for _ in range(L)]
        mem_states = [torch.zeros(1, H, dh, dh, device=device, dtype=torch.float32) for _ in range(L)]
        stop_set = set(stop_ids or []) | {eos_id}

        def feed(tid: int) -> torch.Tensor:
            x = self.emb(torch.tensor([tid], device=device, dtype=torch.long)).to(dtype)
            for i, blk in enumerate(self.blocks):
                x, conv_states[i], mem_states[i] = blk.step(x, conv_states[i], mem_states[i])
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
        return generated


class SNCESchemaIsoModel(nn.Module):
    """SNCE-SchemaIso v3: Frozen Layer-0 Invariant Fisher Cognitive Gate for Zero-Replay Continual Adaptation."""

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
    ):
        super().__init__()
        self.d_model = d_model
        self.tau = tau
        self.emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([
            nn.ModuleDict({
                "norm1": RMSNorm(d_model),
                "mixer": MatrixFHRRMixer(d_model, num_heads=num_heads),
                "norm2": RMSNorm(d_model),
                "schemas": GatedDualSchemaBank(d_model, num_schemas_per_bank, top_k, rank, shared_rank),
            })
            for _ in range(num_layers)
        ])
        self.norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.emb.weight

        self.register_buffer("mu1", torch.zeros(d_model))
        self.register_buffer("var1", torch.ones(d_model))
        self.register_buffer("mu2", torch.zeros(d_model))
        self.register_buffer("var2", torch.ones(d_model))
        self.register_buffer("fisher_w", torch.zeros(d_model))
        self.register_buffer("fisher_b", torch.zeros(()))
        self.register_buffer("fisher_margin", torch.ones(()))
        self.register_buffer("phase2_enabled", torch.tensor(False, dtype=torch.bool))
        self.apply(SNCEMatrixModel._init_weights)
        for m in self.modules():
            if isinstance(m, MatrixFHRRMixer):
                m.reset_gate_biases()

    def compute_invariant_gate(self, h0_norm: torch.Tensor) -> torch.Tensor:
        """Strictly causal O(1)-state Fisher discriminant gate on frozen Layer-0 features."""
        L = h0_norm.size(1)
        denom = torch.arange(1, L + 1, device=h0_norm.device, dtype=torch.float32).view(1, L, 1)
        causal_mean = torch.cumsum(h0_norm.float(), dim=1) / denom
        z = (torch.einsum("bld,d->bl", causal_mean, self.fisher_w.float()) + self.fisher_b.float()) / self.fisher_margin.float()
        return torch.sigmoid(self.tau * z)

    def forward(self, x: torch.Tensor, force_bank: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.emb(x)
        tot_aux = torch.zeros((), device=x.device, dtype=torch.float32)
        g2: Optional[torch.Tensor] = None
        for li, blk in enumerate(self.blocks):
            h = h + blk["mixer"](blk["norm1"](h))
            hn = blk["norm2"](h)
            if li == 0 and bool(self.phase2_enabled.item()) and force_bank in (None, 0):
                g2 = self.compute_invariant_gate(hn)
            s_out, aux = blk["schemas"](hn, g2=g2, force_bank=force_bank)
            h = h + s_out
            tot_aux = tot_aux + aux
        return self.lm_head(self.norm(h)), tot_aux / len(self.blocks)

    @torch.no_grad()
    def record_layer0_stats(self, chunks: torch.Tensor, slot: int, max_batches: int = 60, bs: int = 32) -> None:
        """Record zero-replay (mean, var) statistics of frozen Layer-0 features (2 KB total)."""
        self.eval()
        device = self.emb.weight.device
        s1 = torch.zeros(self.d_model, device=device, dtype=torch.float64)
        s2 = torch.zeros(self.d_model, device=device, dtype=torch.float64)
        cnt = 0
        blk0 = self.blocks[0]
        for bi in range(min(max_batches, max(1, len(chunks) // bs))):
            b = chunks[bi * bs : (bi + 1) * bs].to(device)
            h = self.emb(b[:, :-1])
            h = h + blk0["mixer"](blk0["norm1"](h))
            hn = blk0["norm2"](h).float().double()
            s1 += hn.sum(dim=(0, 1))
            s2 += (hn * hn).sum(dim=(0, 1))
            cnt += b[:, :-1].numel()
        mean = (s1 / max(1, cnt)).float()
        var = ((s2 / max(1, cnt)) - mean.double().pow(2)).clamp(min=1e-4).float()
        if slot == 1:
            self.mu1.copy_(mean)
            self.var1.copy_(var)
        else:
            self.mu2.copy_(mean)
            self.var2.copy_(var)

    def freeze_and_activate_phase2(self, warm_start: bool = False) -> int:
        """Freeze Phase-1 backbone + Bank 1, compute closed-form Fisher gate, unlock Bank 2."""
        pooled_var = 0.5 * (self.var1 + self.var2) + 1e-3
        diff = self.mu2 - self.mu1
        w = diff / pooled_var
        b = -0.5 * torch.dot(w, self.mu1 + self.mu2)
        margin = (0.5 * torch.dot(w, diff)).clamp(min=1e-4)
        self.fisher_w.copy_(w)
        self.fisher_b.copy_(b)
        self.fisher_margin.copy_(margin)
        self.phase2_enabled.fill_(True)

        if warm_start:
            with torch.no_grad():
                for blk in self.blocks:
                    sb = blk["schemas"]
                    sb.router2.weight.copy_(sb.router1.weight)
                    sb.U2.copy_(sb.U1)
                    sb.V2.copy_(sb.V1)

        for p in self.parameters():
            p.requires_grad = False
        trainable = 0
        for blk in self.blocks:
            sb = blk["schemas"]
            for p in [sb.router2.weight, sb.U2, sb.V2]:
                p.requires_grad = True
                trainable += p.numel()
        return trainable

    @torch.no_grad()
    def generate_recurrent(
        self,
        prompt_ids: List[int],
        max_new_tokens: int = 64,
        temperature: float = 0.7,
        top_p: float = 0.9,
        eos_id: int = 50256,
        stop_ids: Optional[List[int]] = None,
        force_bank: Optional[int] = None,
    ) -> Tuple[List[int], float]:
        """True O(1) memory autoregressive generation with O(1) running-mean Layer-0 Fisher gate."""
        self.eval()
        device = self.emb.weight.device
        dtype = self.emb.weight.dtype
        L = len(self.blocks)
        D = self.d_model
        H = self.blocks[0]["mixer"].num_heads
        dh = D // H

        conv_states = [torch.zeros(1, D, 3, device=device, dtype=dtype) for _ in range(L)]
        mem_states = [torch.zeros(1, H, dh, dh, device=device, dtype=torch.float32) for _ in range(L)]
        l0_sum = torch.zeros(D, device=device, dtype=torch.float32)
        l0_cnt = 0
        last_g2 = 0.0

        stop_set = set(stop_ids or []) | {eos_id}
        use_fisher = bool(self.phase2_enabled.item()) and force_bank in (None, 0)

        def feed(tid: int) -> torch.Tensor:
            nonlocal l0_sum, l0_cnt, last_g2
            x = self.emb(torch.tensor([tid], device=device, dtype=torch.long)).to(dtype)
            g2_t: Optional[torch.Tensor] = None
            for i, blk in enumerate(self.blocks):
                m_out, conv_states[i], mem_states[i] = blk["mixer"].step(
                    blk["norm1"](x), conv_states[i], mem_states[i]
                )
                x = x + m_out
                hn = blk["norm2"](x)
                if i == 0 and use_fisher:
                    l0_sum = l0_sum + hn[0].float()
                    l0_cnt += 1
                    c_mean = l0_sum / l0_cnt
                    z = (
                        torch.dot(c_mean, self.fisher_w.float()) + self.fisher_b.float()
                    ) / self.fisher_margin.float()
                    g2_val = torch.sigmoid(self.tau * z)
                    last_g2 = float(g2_val.item())
                    g2_t = g2_val.view(1, 1)
                s_out, _ = blk["schemas"](hn.unsqueeze(1), g2=g2_t, force_bank=force_bank)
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
        return generated, round(last_g2, 4)

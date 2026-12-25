"""Phase 7C: In-Session Instant Fast-Weight TTT Slot + O(1) Episodic High-Entropy Span Store.

Closes two fundamental zero-attention gaps simultaneously while keeping Layer-0 and all
permanent domain banks 100% bit-exact invariant (`AnchorBitExact = True`):

  1. `InSessionFastWeightTTT` (Titans / TTT-E2E inspired):
       Bridges the latency gap between single-pass reading and asynchronous Bank-k SEAL
       consolidation. Attaches a tiny, resettable low-rank fast-weight residual (`A @ B`,
       0.2%–0.5% params, zero-initialized) at the final representation before `lm_head`.
       When reading brand-new private prose in a live session, performs instant millisecond-
       scale **surprise-gated TTT gradient steps** (updating ONLY on the highest-surprisal
       Top-q tokens, e.g. novel names/codes/facts) — internalizing new session facts
       immediately with ZERO permanent weight drift (`reset()` restores bit-exact state!).

  2. `EpisodicSpanStore` (100% Zero-Attention O(1) Verbatim Copy Companion):
       Patches the fixed-state information-theoretic verbatim-copy wall on ultra-long
       documents (4K–1M tokens) WITHOUT adding O(T^2) self-attention. During streaming
       prefill, automatically extracts short context-keyed high-surprisal/rare-token spans
       (UUIDs, passkeys, identifiers, verification codes) into an O(1) hash/cosine table and
       supports exact associative span recall during decoding.
"""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .free_energy_system2 import SNCEFreeEnergyModel


class InSessionFastWeightTTT(nn.Module):
    """Resettable Surprise-Gated Fast-Weight TTT Adapter for Instant In-Session Learning.

    Sits cleanly between `h_sys1` and `lm_head`:
        h_adapted = h_sys1 + scale * (h_sys1 @ down) @ up
    Initialized to exact zero (`up = 0`), so prior to reading new session documents the
    model output is bit-for-bit identical to the frozen base checkpoint. All permanent
    weights (Layer-0, mixers, all domain banks) stay strictly frozen!
    """

    def __init__(self, d_model: int, rank: int = 32, scale: float = 1.0):
        super().__init__()
        self.d_model = d_model
        self.rank = rank
        self.scale = scale
        self.down = nn.Linear(d_model, rank, bias=False)
        self.up = nn.Linear(rank, d_model, bias=False)
        self.reset()

    def reset(self) -> None:
        """Instantly clear session fast weights back to exact zero (zero permanent drift)."""
        nn.init.normal_(self.down.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.up.weight)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + self.scale * self.up(F.silu(self.down(h)))

    def ingest_session_stream(
        self,
        model: SNCEFreeEnergyModel,
        doc_tokens: torch.Tensor,
        device: torch.device,
        domain_id: int = 1,
        ttt_steps: int = 6,
        lr: float = 3.0e-2,
        surprise_top_q: float = 0.35,
        pad_id: Optional[int] = 50256,
    ) -> Dict[str, float]:
        """Perform instant surprise-gated TTT gradient steps on live incoming session text.

        Precomputes frozen `h_sys1` in ONE single O(L) forward pass, then updates ONLY this
        tiny `(2 * d_model * rank)` fast-weight slot in milliseconds — 100% isolated from
        every permanent model parameter!
        """
        t0 = time.time()
        model.eval()
        self.to(device)
        x = doc_tokens[:, :-1].to(device)
        y = doc_tokens[:, 1:].to(device)

        with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            _, info = model(x, force_domain=domain_id, think_steps=0, return_aux_dict=True)
            h_base = info["h_sys1"].detach()  # (B, T, D)
            base_lg = model.lm_head(h_base)
            V = base_lg.size(-1)
            tok_nll = F.cross_entropy(
                base_lg.float().reshape(-1, V), y.reshape(-1),
                ignore_index=(pad_id if pad_id is not None else -100),
                reduction="none",
            ).view(x.size(0), -1)

        valid = (y != pad_id) if pad_id is not None else torch.ones_like(y, dtype=torch.bool)
        # Surprise-gated mask: focus fast-weight capacity on high-surprisal novel tokens (entities/codes/facts)!
        mask_w = torch.zeros_like(tok_nll)
        for b in range(x.size(0)):
            vb = valid[b]
            if not vb.any():
                continue
            vals = tok_nll[b][vb]
            k = max(1, int(math.ceil(vals.numel() * surprise_top_q)))
            thresh = torch.topk(vals, k=k).values.min()
            # High weight (1.0) on high-surprisal entity tokens + gentle anchor (0.15) on surrounding syntax
            mask_w[b] = torch.where(vb & (tok_nll[b] >= thresh), 1.0, torch.where(vb, 0.15, 0.0))

        init_nll = float((tok_nll[valid].mean().item()) if valid.any() else 0.0)
        opt = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=0.0)
        self.train()
        final_nll = init_nll
        for _ in range(ttt_steps):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                h_ad = self.forward(h_base)
                lg = model.lm_head(h_ad)
                per_tok = F.cross_entropy(lg.float().reshape(-1, V), y.reshape(-1), reduction="none").view(x.size(0), -1)
                loss = (per_tok * mask_w).sum() / mask_w.sum().clamp(min=1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
            opt.step()
            final_nll = float((per_tok.detach()[valid].mean().item()) if valid.any() else 0.0)

        self.eval()
        return {
            "ttt_steps": ttt_steps,
            "fast_params_k": round(sum(p.numel() for p in self.parameters()) / 1e3, 1),
            "init_session_nll": round(init_nll, 4),
            "post_ttt_session_nll": round(final_nll, 4),
            "elapsed_ms": round(1000.0 * (time.time() - t0), 2),
        }

    @torch.no_grad()
    def score_with_fast_weights(
        self, model: SNCEFreeEnergyModel, x: torch.Tensor, y: torch.Tensor, domain_id: int = 1
    ) -> float:
        """Evaluate causal masked PPL with active session fast weights applied."""
        model.eval()
        self.eval()
        device = x.device
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            _, info = model(x, force_domain=domain_id, think_steps=0, return_aux_dict=True)
            lg = model.lm_head(self.forward(info["h_sys1"]))
        ce = F.cross_entropy(lg.float().reshape(-1, lg.size(-1)), y.reshape(-1), ignore_index=-100)
        return round(math.exp(min(20.0, float(ce.item()))), 2)


class EpisodicSpanStore:
    """100% Zero-Attention O(1) High-Entropy Verbatim Span Store (Needle-in-a-Haystack Companion).

    During linear O(T) streaming prefill, indexes rare/high-entropy key-value spans
    (e.g. exact passkeys, UUIDs, entity codes, key->value pairs) using exact prefix-gram
    hashing + dense key cosine fallback in O(1) lookup time. Zero attention matrices,
    zero O(T) KV-cache growth over boilerplate tokens!
    """

    def __init__(self, key_gram: int = 3, max_entries: int = 2048):
        self.key_gram = key_gram
        self.max_entries = max_entries
        self._table: Dict[Tuple[int, ...], int] = {}
        self._surprisals: Dict[Tuple[int, ...], float] = {}
        self._dense_keys: List[torch.Tensor] = []
        self._dense_vals: List[int] = []

    def clear(self) -> None:
        self._table.clear()
        self._surprisals.clear()
        self._dense_keys.clear()
        self._dense_vals.clear()

    def __len__(self) -> int:
        return len(self._table)

    def index_sequence(
        self,
        token_ids: List[int],
        token_surprisals: Optional[List[float]] = None,
        surprisal_percentile: float = 0.85,
        span_window: int = 1,
        key_embeddings: Optional[torch.Tensor] = None,
    ) -> int:
        """Index ONLY high-surprisal (rare/novel entity) transitions & short verbatim spans into the O(1) store.

        When a token triggers a high-surprisal spike (strictly above median / top quantile),
        opens a brief `span_window`-token episodic encoding window so multi-token passkeys,
        UUIDs, and identifiers are stored verbatim without admitting flat-surprisal boilerplate.
        """
        n = len(token_ids)
        if n <= self.key_gram:
            return 0

        if token_surprisals is not None and len(token_surprisals) == n - 1:
            s_t = torch.tensor(token_surprisals, dtype=torch.float32)
            n_cand = max(1, n - self.key_gram)
            top_k = max(1, int(math.ceil(n_cand * max(1e-4, 1.0 - surprisal_percentile))))
            thresh = float(torch.quantile(s_t, surprisal_percentile).item())
            # Prefer strictly above threshold (avoids admitting entire flat-surprisal sequences on ties!)
            strict_pos = [
                (float(token_surprisals[p - 1]), p)
                for p in range(self.key_gram, n)
                if float(token_surprisals[p - 1]) > thresh
            ]
            if strict_pos:
                trigger_pos = sorted(strict_pos, key=lambda item: item[0], reverse=True)[: min(top_k, self.max_entries)]
            else:
                all_pos = [(float(token_surprisals[p - 1]), p) for p in range(self.key_gram, n)]
                trigger_pos = sorted(all_pos, key=lambda item: item[0], reverse=True)[: min(top_k, self.max_entries)]
            selected: Dict[int, float] = {}
            for trig_s, p in trigger_pos:
                for off in range(max(1, span_window)):
                    q = p + off
                    if q < n:
                        # Inherit trigger surprisal for immediate verbatim continuation tokens
                        cand_s = max(float(token_surprisals[q - 1]), trig_s - 0.01 * off)
                        if q not in selected or cand_s > selected[q]:
                            selected[q] = cand_s
            ordered_items = sorted(selected.items(), key=lambda kv: kv[0])
        else:
            ordered_items = [(p, 1.0) for p in range(self.key_gram, n)]

        added = 0
        for pos, surp in ordered_items:
            key_t = tuple(int(v) for v in token_ids[pos - self.key_gram : pos])
            val_t = int(token_ids[pos])
            if key_t not in self._table or surp >= self._surprisals.get(key_t, -1e9):
                self._table[key_t] = val_t
                self._surprisals[key_t] = surp
                if key_embeddings is not None and pos - 1 < key_embeddings.size(0):
                    self._dense_keys.append(F.normalize(key_embeddings[pos - 1].detach().float().cpu(), p=2, dim=-1))
                    self._dense_vals.append(val_t)
                added += 1
            if len(self._table) > self.max_entries:
                # Evict the lowest-surprisal key so rare needles are NEVER displaced by boilerplate!
                weakest = min(self._surprisals.items(), key=lambda kv: kv[1])[0]
                del self._table[weakest]
                del self._surprisals[weakest]
        return added

    def lookup(
        self,
        recent_tokens: List[int],
        query_embedding: Optional[torch.Tensor] = None,
        cos_thresh: float = 0.92,
    ) -> Optional[int]:
        """O(1) exact prefix-gram lookup with optional dense cosine fallback."""
        if len(recent_tokens) >= self.key_gram:
            key_t = tuple(int(v) for v in recent_tokens[-self.key_gram :])
            if key_t in self._table:
                return self._table[key_t]
        if query_embedding is not None and self._dense_keys:
            q = F.normalize(query_embedding.detach().float().cpu(), p=2, dim=-1)
            K = torch.stack(self._dense_keys, dim=0)
            sims = torch.matmul(K, q)
            best_val, best_idx = sims.max(dim=0)
            if float(best_val.item()) >= cos_thresh:
                return self._dense_vals[int(best_idx.item())]
        return None

    def apply_logit_boost(
        self,
        logits: torch.Tensor,
        recent_tokens: List[int],
        boost: float = 12.0,
        query_embedding: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Apply exact O(1) verbatim span logit boost when a high-entropy key matches."""
        hit = self.lookup(recent_tokens, query_embedding=query_embedding)
        if hit is not None and 0 <= hit < logits.size(-1):
            out = logits.clone()
            out[..., hit] = out[..., hit] + boost
            return out
        return logits

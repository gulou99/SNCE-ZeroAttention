"""Autonomous Cognitive Learning Engines for SNCE-FreeEnergy (Route B).

Implements the three self-evolving learning loops grounded in cognitive psychology
and 2025-2026 frontier literature:
  1. OnlineDomainDiscoveryController:
       Monitors unified Free Energy + anchor Mahalanobis distance on an unlabeled
       continual stream and autonomously triggers new isolated Bank allocation
       with ZERO human task boundaries.
  2. SEALSelfEditEngine (MIT SEAL, arXiv:2506.10943):
       Evaluates candidate self-generated study notes / reasoning rewrites via
       Free-Energy reduction (and optional verifiable correctness), admitting only
       high-value self-edits to update the isolated domain bank.
  3. SleepConsolidationEngine (Language Models Need Sleep, arXiv:2606.03979):
       Zero-real-replay offline consolidation: each isolated domain bank generates
       synthetic pseudo-replay rollouts, and their combined logit + latent knowledge
       is distilled back into the shared core while keeping Layer-0 strictly frozen.
"""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .free_energy_system2 import SNCEFreeEnergyModel


class OnlineDomainDiscoveryController:
    """Unsupervised Zero-Boundary Novel-Domain Detector driven by Friston Free Energy
    (Layer-0 Anchor Mahalanobis Complexity + System-2 Energy + Predictive-Coding Full/Tail Surprisal)."""

    def __init__(
        self,
        energy_z_thresh: float = 2.0,
        mahal_thresh: float = 1.35,
        surprisal_z_thresh: Optional[float] = None,
        tail_surprisal_z_thresh: Optional[float] = None,
        tail_q: float = 0.20,
        patience_batches: int = 3,
    ):
        self.energy_z_thresh = energy_z_thresh
        self.mahal_thresh = mahal_thresh
        self.surprisal_z_thresh = surprisal_z_thresh
        self.tail_surprisal_z_thresh = tail_surprisal_z_thresh
        self.tail_q = tail_q
        self.patience_batches = patience_batches

        self.baseline_energy_mean: float = 0.0
        self.baseline_energy_std: float = 1.0
        self.baseline_mahal_mean: float = 1.0
        self.baseline_mahal_std: float = 0.2
        self.baseline_nll_mean: float = 5.0
        self.baseline_nll_std: float = 1.0
        self.baseline_tail_nll_mean: float = 8.0
        self.baseline_tail_nll_std: float = 1.0
        self.per_domain_tail_stats: Dict[int, Tuple[float, float]] = {}
        self._streak: int = 0
        self._buffer: List[torch.Tensor] = []

    @staticmethod
    @torch.no_grad()
    def _batch_token_nll(model: SNCEFreeEnergyModel, chunks: torch.Tensor, device: torch.device) -> torch.Tensor:
        """Per-token causal cross-entropy of shape (B, T) under current auto-routed banks."""
        x = chunks[:, :-1].to(device)
        y = chunks[:, 1:].to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            lg, _ = model(x, force_domain=None, think_steps=0)
        tok_ce = F.cross_entropy(
            lg.float().reshape(-1, lg.size(-1)), y.reshape(-1), reduction="none"
        ).view(x.size(0), -1)
        return tok_ce.cpu()

    @staticmethod
    @torch.no_grad()
    def _batch_surprisal(model: SNCEFreeEnergyModel, chunks: torch.Tensor, device: torch.device) -> torch.Tensor:
        """Per-sequence predictive-coding surprisal (mean token NLL)."""
        return OnlineDomainDiscoveryController._batch_token_nll(model, chunks, device).mean(dim=1)

    @staticmethod
    @torch.no_grad()
    def _batch_tail_surprisal(
        model: SNCEFreeEnergyModel, chunks: torch.Tensor, device: torch.device, tail_q: float = 0.20
    ) -> torch.Tensor:
        """Per-sequence entity-tail surprisal: mean NLL over the top-q highest-surprisal tokens.

        Filters out ~80% predictable same-language boilerplate so sparse novel entities
        (names, codes, private projects) produce a sharp, undiluted novelty signal.
        """
        tok_ce = OnlineDomainDiscoveryController._batch_token_nll(model, chunks, device)
        k = max(1, int(math.ceil(tok_ce.size(1) * tail_q)))
        return torch.topk(tok_ce, k=k, dim=1).values.mean(dim=1)

    @torch.no_grad()
    def calibrate(self, model: SNCEFreeEnergyModel, id_chunks: torch.Tensor, device: torch.device, bs: int = 32) -> Dict[str, float]:
        """Calibrate in-distribution free-energy, Mahalanobis, and full/entity-tail surprisal stats."""
        model.eval()
        e_vals, m_vals, nll_vals, tail_vals = [], [], [], []
        need_nll = (self.surprisal_z_thresh is not None) or (self.tail_surprisal_z_thresh is not None)
        for i in range(0, min(len(id_chunks), 256), bs):
            chunk_b = id_chunks[i : i + bs]
            if chunk_b.size(0) == 0:
                continue
            b = chunk_b[:, :-1].to(device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                e_vals.append(model.compute_novelty_energy(b).float().cpu())
                m_vals.append(model.min_mahalanobis_distance(b).float().cpu())
            if need_nll:
                tok_ce = self._batch_token_nll(model, chunk_b, device)
                if self.surprisal_z_thresh is not None:
                    nll_vals.append(tok_ce.mean(dim=1))
                if self.tail_surprisal_z_thresh is not None:
                    k = max(1, int(math.ceil(tok_ce.size(1) * self.tail_q)))
                    tail_vals.append(torch.topk(tok_ce, k=k, dim=1).values.mean(dim=1))

        e_all = torch.cat(e_vals)
        m_all = torch.cat(m_vals)
        self.baseline_energy_mean = float(e_all.mean().item())
        self.baseline_energy_std = max(0.02, float(e_all.std().item()))
        self.baseline_mahal_mean = float(m_all.mean().item())
        self.baseline_mahal_std = max(0.05, float(m_all.std().item()))
        if nll_vals:
            nll_all = torch.cat(nll_vals)
            self.baseline_nll_mean = float(nll_all.mean().item())
            self.baseline_nll_std = max(0.15, float(nll_all.std().item()))
        if tail_vals:
            tail_all = torch.cat(tail_vals)
            self.baseline_tail_nll_mean = float(tail_all.mean().item())
            self.baseline_tail_nll_std = max(0.15, float(tail_all.std().item()))
        self.per_domain_tail_stats.clear()
        self._streak = 0
        self._buffer.clear()
        out = {
            "energy_mean": round(self.baseline_energy_mean, 4),
            "energy_std": round(self.baseline_energy_std, 4),
            "mahal_mean": round(self.baseline_mahal_mean, 4),
            "mahal_std": round(self.baseline_mahal_std, 4),
        }
        if nll_vals:
            out["nll_mean"] = round(self.baseline_nll_mean, 4)
            out["nll_std"] = round(self.baseline_nll_std, 4)
        if tail_vals:
            out["tail_nll_mean"] = round(self.baseline_tail_nll_mean, 4)
            out["tail_nll_std"] = round(self.baseline_tail_nll_std, 4)
        return out

    @torch.no_grad()
    def calibrate_per_domain_tail(
        self,
        model: SNCEFreeEnergyModel,
        domain_chunks: Dict[int, torch.Tensor],
        device: torch.device,
        bs: int = 16,
    ) -> Dict[int, Dict[str, float]]:
        """Calibrate batch-level entity-tail surprisal stats PER known domain (eliminates multimodal pooling bias).

        Uses batch-mean statistics (size `bs`) so `observe_batch` compares batch-mean tail NLL
        against the matched routed domain's true batch-level distribution rather than a bimodal
        pooled single-sequence std.
        """
        model.eval()
        self.per_domain_tail_stats.clear()
        summary: Dict[int, Dict[str, float]] = {}
        for dom_id, chunks in domain_chunks.items():
            b_means = []
            for i in range(0, len(chunks), bs):
                cb = chunks[i : i + bs]
                if cb.size(0) == 0:
                    continue
                t_val = self._batch_tail_surprisal(model, cb, device, tail_q=self.tail_q)
                b_means.append(float(t_val.mean().item()))
            if b_means:
                arr = torch.tensor(b_means, dtype=torch.float32)
                mu = float(arr.mean().item())
                sd = max(0.12, float(arr.std(unbiased=False).item()))
                self.per_domain_tail_stats[int(dom_id)] = (mu, sd)
                summary[int(dom_id)] = {"tail_batch_mean": round(mu, 4), "tail_batch_std": round(sd, 4)}
        return summary

    @torch.no_grad()
    def observe_batch(
        self, model: SNCEFreeEnergyModel, batch_chunks: torch.Tensor, device: torch.device
    ) -> Tuple[bool, Dict[str, float]]:
        """Inspect an unlabeled stream batch; return True when sustained novel domain is detected."""
        model.eval()
        inp = batch_chunks[:, :-1].to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            e_score = float(model.compute_novelty_energy(inp).mean().item())
            m_dist = float(model.min_mahalanobis_distance(inp).mean().item())

        z_e = (e_score - self.baseline_energy_mean) / self.baseline_energy_std
        rel_m = m_dist / max(1e-4, self.baseline_mahal_mean)
        nll_score, z_nll, tail_score, z_tail = 0.0, 0.0, 0.0, 0.0
        surprisal_anom, tail_anom = False, False
        if (self.surprisal_z_thresh is not None) or (self.tail_surprisal_z_thresh is not None):
            tok_ce = self._batch_token_nll(model, batch_chunks, device)
            if self.surprisal_z_thresh is not None:
                nll_score = float(tok_ce.mean().item())
                z_nll = (nll_score - self.baseline_nll_mean) / self.baseline_nll_std
                surprisal_anom = z_nll >= self.surprisal_z_thresh
            if self.tail_surprisal_z_thresh is not None:
                k = max(1, int(math.ceil(tok_ce.size(1) * self.tail_q)))
                tail_score = float(torch.topk(tok_ce, k=k, dim=1).values.mean().item())
                if self.per_domain_tail_stats:
                    # Compare against the nearest routed known domain's batch-level tail NLL distribution!
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        h0_b = model.extract_anchor_features(inp)
                        gp_b = model.compute_domain_gates(h0_b)
                    routed_dom = int(gp_b[:, -1, :].mean(dim=0).argmax().item())
                    if routed_dom in self.per_domain_tail_stats:
                        t_mu, t_sd = self.per_domain_tail_stats[routed_dom]
                    else:
                        # Conservative fallback: highest known domain mean
                        t_mu, t_sd = max(self.per_domain_tail_stats.values(), key=lambda kv: kv[0])
                    z_tail = (tail_score - t_mu) / t_sd
                else:
                    # Batch-level standard error scales by 1 / sqrt(B)
                    b_se = max(0.12, self.baseline_tail_nll_std / math.sqrt(max(1, batch_chunks.size(0))))
                    z_tail = (tail_score - self.baseline_tail_nll_mean) / b_se
                tail_anom = z_tail >= self.tail_surprisal_z_thresh

        is_anomalous = (
            (z_e >= self.energy_z_thresh)
            or (rel_m >= self.mahal_thresh)
            or surprisal_anom
            or tail_anom
        )
        if is_anomalous:
            self._streak += 1
            self._buffer.append(batch_chunks.detach().cpu())
        else:
            self._streak = 0
            self._buffer.clear()

        triggered = self._streak >= self.patience_batches
        obs = {
            "energy": round(e_score, 4),
            "energy_z": round(z_e, 2),
            "mahal_ratio": round(rel_m, 3),
            "streak": self._streak,
            "triggered": triggered,
        }
        if self.surprisal_z_thresh is not None:
            obs["surprisal_nll"] = round(nll_score, 4)
            obs["surprisal_z"] = round(z_nll, 2)
        if self.tail_surprisal_z_thresh is not None:
            obs["tail_nll"] = round(tail_score, 4)
            obs["tail_z"] = round(z_tail, 2)
        return triggered, obs

    def pop_buffered_chunks(self) -> torch.Tensor:
        out = torch.cat(self._buffer, dim=0)
        self._buffer.clear()
        self._streak = 0
        return out


class SEALSelfEditEngine:
    """Energy- & Verification-Filtered SEAL Self-Editing Adapter (MIT SEAL inspired).

    Scores candidate self-generated reasoning notes / rewrites by their Free-Energy
    quality (lower post-refinement energy & higher energy drop under System 2, or
    optional external verifier reward) and admits only top-scoring edits into the
    target isolated domain bank.
    """

    @staticmethod
    @torch.no_grad()
    def filter_candidates_by_free_energy(
        model: SNCEFreeEnergyModel,
        candidate_chunks: torch.Tensor,
        device: torch.device,
        keep_fraction: float = 0.5,
        think_steps: int = 2,
        verifier_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        bs: int = 32,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Score candidate self-edit sequences and keep the highest-quality subset."""
        model.eval()
        scores_list = []
        e_inits, e_finals = [], []

        for i in range(0, len(candidate_chunks), bs):
            b = candidate_chunks[i : i + bs].to(device)
            inp, tgt = b[:, :-1], b[:, 1:]
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits, info = model(
                    inp,
                    force_domain=0,
                    think_steps=think_steps,
                    adaptive_halt=False,
                    return_aux_dict=True,
                )
                # Compute System-2 energy consistency of candidate sequence
                if model.system2 is not None and info["sys2_trace"] is not None:
                    tr = info["sys2_trace"]
                    e0 = tr["energies"][0].mean(dim=1)  # (B,)
                    ef = tr["energies"][-1].mean(dim=1)  # (B,)
                    # Prefer candidates that are coherent (low final energy) & informative (non-trivial)
                    ce_per_seq = F.cross_entropy(
                        logits.float().reshape(-1, logits.size(-1)),
                        tgt.reshape(-1),
                        reduction="none",
                    ).view(b.size(0), -1).mean(dim=1)
                    # ZPD + Free-Energy score: low final energy, positive energy drop, moderate NLL
                    score = -ef + 0.5 * (e0 - ef) - 0.05 * ce_per_seq
                    e_inits.append(e0.cpu())
                    e_finals.append(ef.cpu())
                else:
                    ce_per_seq = F.cross_entropy(
                        logits.float().reshape(-1, logits.size(-1)),
                        tgt.reshape(-1),
                        reduction="none",
                    ).view(b.size(0), -1).mean(dim=1)
                    score = -ce_per_seq

                if verifier_fn is not None:
                    score = score + 2.0 * verifier_fn(b).to(score.device).float()
            scores_list.append(score.cpu())

        all_scores = torch.cat(scores_list)
        k_keep = max(1, int(round(len(candidate_chunks) * keep_fraction)))
        top_idx = torch.topk(all_scores, k=k_keep).indices
        selected = candidate_chunks[top_idx]

        stats = {
            "total_candidates": int(len(candidate_chunks)),
            "kept_candidates": int(k_keep),
            "mean_score_all": round(float(all_scores.mean().item()), 4),
            "mean_score_kept": round(float(all_scores[top_idx].mean().item()), 4),
        }
        if e_finals:
            ef_all = torch.cat(e_finals)
            stats["mean_final_energy_all"] = round(float(ef_all.mean().item()), 4)
            stats["mean_final_energy_kept"] = round(float(ef_all[top_idx].mean().item()), 4)
        return selected, stats


class SleepConsolidationEngine:
    """Zero-Real-Replay Generative Sleep Consolidation (Language Models Need Sleep).

    Breaks the 'frozen-backbone intelligence ceiling':
      1. Dreaming / Pseudo-Replay: Samples synthetic token rollouts from each isolated
         domain bank using ONLY short generic seed tokens (ZERO stored historical data).
      2. Upward Distillation: Unfreezes the shared core (shared FFN + deep mixers
         L1..L-1 + Bank 0) while keeping Layer-0 anchor strictly frozen, and distills
         multi-bank teacher logits + final hidden states into the shared base model.
    """

    @staticmethod
    @torch.no_grad()
    def sample_pseudo_replay(
        model: SNCEFreeEnergyModel,
        domain_ids: List[int],
        seed_tokens: List[int],
        device: torch.device,
        samples_per_domain: int = 32,
        seq_len: int = 96,
        temperature: float = 0.85,
        top_k_sample: int = 40,
    ) -> Dict[int, torch.Tensor]:
        """Generate synthetic pseudo-replay sequences directly from each domain bank (0 stored real texts)."""
        model.eval()
        dtype = model.emb.weight.dtype
        L = model.num_layers
        D = model.d_model
        H = model.blocks[0]["mixer"].num_heads
        dh = D // H

        replay: Dict[int, torch.Tensor] = {}
        for dom_id in domain_ids:
            B = samples_per_domain
            # Random 1-token start drawn from generic high-frequency seed list
            seed_idx = torch.randint(0, len(seed_tokens), (B,))
            cur_tok = torch.tensor([seed_tokens[i] for i in seed_idx.tolist()], device=device, dtype=torch.long)

            conv_states = [torch.zeros(B, D, 3, device=device, dtype=dtype) for _ in range(L)]
            mem_states = [torch.zeros(B, H, dh, dh, device=device, dtype=torch.float32) for _ in range(L)]

            seqs = [cur_tok]
            for _ in range(seq_len):
                x = model.emb(cur_tok).to(dtype)
                for li, blk in enumerate(model.blocks):
                    m_out, conv_states[li], mem_states[li] = blk["mixer"].step(
                        blk["norm1"](x), conv_states[li], mem_states[li]
                    )
                    x = x + m_out
                    hn = blk["norm2"](x)
                    s_out, _ = blk["schemas"](hn.unsqueeze(1), gate_probs=None, force_domain=dom_id)
                    x = x + s_out.squeeze(1)
                logits = model.lm_head(model.norm(x)).float() / max(0.1, temperature)
                if top_k_sample > 0:
                    tv, ti = torch.topk(logits, k=min(top_k_sample, logits.size(-1)), dim=-1)
                    probs = F.softmax(tv, dim=-1)
                    cur_tok = ti.gather(-1, torch.multinomial(probs, 1)).squeeze(-1)
                else:
                    cur_tok = torch.multinomial(F.softmax(logits, dim=-1), 1).squeeze(-1)
                seqs.append(cur_tok)
            replay[dom_id] = torch.stack(seqs, dim=1).cpu()  # (B, seq_len + 1)
        return replay

    @staticmethod
    def consolidate_into_base(
        model: SNCEFreeEnergyModel,
        pseudo_replay: Dict[int, torch.Tensor],
        device: torch.device,
        steps: int = 80,
        bs: int = 16,
        lr: float = 1.5e-4,
        distill_temp: float = 2.0,
        latent_weight: float = 0.5,
        update_deep_backbone: bool = False,
        update_shared_ffn: bool = False,
        base_kl_weight: float = 1.0,
        base_replay_boost: int = 1,
        specialist_loss_scale: float = 1.0,
    ) -> Dict[str, float]:
        """Distill knowledge from isolated domain banks back into Bank 0 (and optionally deep shared core).

        Supports KL-Guarded Hierarchical Sleep Consolidation (`base_kl_weight > 1.0`, `base_replay_boost > 1`,
        `update_shared_ffn=True`) to drastically shrink Base-0 capacity-sharing drift while transferring
        specialist skills with ZERO stored real texts.

        Strictly keeps `emb` and Layer-0 mixer/norms FROZEN so anchor Mahalanobis
        routing remains 100% invariant after sleep!
        """
        # Cache teacher logits & hidden states per domain before modifying shared weights
        model.eval()
        cached_pairs: List[Tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        with torch.no_grad():
            for dom_id, seqs in pseudo_replay.items():
                dom_batches: List[Tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]] = []
                for i in range(0, len(seqs), bs):
                    b = seqs[i : i + bs].to(device)
                    inp = b[:, :-1]
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        t_logits, t_info = model(inp, force_domain=dom_id, return_aux_dict=True)
                    dom_batches.append((
                        int(dom_id),
                        inp.cpu(),
                        t_logits.detach().to(torch.float16).cpu(),
                        t_info["h_sys1"].detach().to(torch.float16).cpu(),
                    ))
                repeat_n = max(1, int(base_replay_boost)) if dom_id == 0 else 1
                for _ in range(repeat_n):
                    cached_pairs.extend(dom_batches)

        if not cached_pairs:
            return {"sleep_steps": 0, "avg_kl_loss": 0.0, "avg_latent_loss": 0.0}

        # Unlock Bank 0 (shared general schema bank) + optionally deep shared FFN (li >= 1) / mixers
        # STRICTLY keep emb, blocks.0.norm1, blocks.0.mixer, blocks.0.norm2, and banks 1..K-1 FROZEN!
        for p in model.parameters():
            p.requires_grad = False

        sleep_params: List[nn.Parameter] = []
        for li, blk in enumerate(model.blocks):
            sb = blk["schemas"]
            for p in sb.banks[0].parameters():
                p.requires_grad = True
                sleep_params.append(p)
            if (update_shared_ffn or update_deep_backbone) and li >= 1:
                for p in list(sb.shared_u.parameters()) + list(sb.shared_v.parameters()):
                    p.requires_grad = True
                    sleep_params.append(p)
            if update_deep_backbone and li >= 1:
                for p in blk["mixer"].parameters():
                    p.requires_grad = True
                    sleep_params.append(p)

        opt = torch.optim.AdamW(sleep_params, lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
        tot_kl, tot_lat = 0.0, 0.0
        n_batches = len(cached_pairs)

        model.train()
        for step in range(steps):
            dom_id, inp_c, t_log_c, t_h_c = cached_pairs[step % n_batches]
            inp = inp_c.to(device)
            t_logits = t_log_c.to(device).float()
            t_h = t_h_c.to(device).float()

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                s_logits, s_info = model(inp, force_domain=0, return_aux_dict=True)
                s_log_p = F.log_softmax(s_logits.float() / distill_temp, dim=-1)
                t_p = F.softmax(t_logits / distill_temp, dim=-1)
                kl = F.kl_div(s_log_p, t_p, reduction="batchmean") * (distill_temp ** 2) / inp.size(1)

                s_hn = F.normalize(s_info["h_sys1"].float(), p=2, dim=-1)
                t_hn = F.normalize(t_h, p=2, dim=-1)
                lat_loss = (1.0 - (s_hn * t_hn).sum(dim=-1)).mean()
                w_dom = base_kl_weight if dom_id == 0 else specialist_loss_scale
                loss = w_dom * (kl + latent_weight * lat_loss)

            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(sleep_params, 1.0)
            if torch.isfinite(gn) and torch.isfinite(loss):
                opt.step()

            tot_kl += float(kl.item())
            tot_lat += float(lat_loss.item())

        # Re-freeze after sleep consolidation
        for p in model.parameters():
            p.requires_grad = False
        model.eval()
        return {
            "sleep_steps": steps,
            "trainable_sleep_params_m": round(sum(p.numel() for p in sleep_params) / 1e6, 2),
            "avg_kl_loss": round(tot_kl / max(1, steps), 4),
            "avg_latent_loss": round(tot_lat / max(1, steps), 4),
        }

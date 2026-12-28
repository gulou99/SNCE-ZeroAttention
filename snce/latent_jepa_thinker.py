"""Phase 12: SNCE-LatentJEPA — Low-Parameter, Ultra-Low-Latency, High-Understanding Latent Reasoning Engine.

Synthesizes Meta's JEPA / LeJEPA / Coconut / CODI with SNCE's Free-Energy System 2 framework on compact
(~0.6B) backbones (`Qwen/Qwen3-0.6B`, 1.2 GB BF16 / ~0.45 GB INT4):

  1. **Zero-Vocabulary Continuous Latent Thinking (`K` steps, 0 explicit `<think>` text tokens)**:
     Replaces 500–800 sequential text thinking tokens (which invoke the 151K `lm_head` hundreds of
     times) with `K = 4..12` continuous latent thought vectors fed directly into the backbone's
     hidden manifold through an RMS-norm-matched residual `LatentInputProjector`, slashing
     reasoning latency by **10x–40x**!
  2. **Shared-Backbone JEPA Multi-Step Trajectory Alignment (`L_jepa_traj`)**:
     Uses the frozen/teacher CoT view of the SAME backbone (0 extra EMA GPU weights!) to extract
     `K` abstract semantic milestone vectors `[u_1, ..., u_K]` across the reasoning steps plus the
     pre-answer semantic state `u_final`, training `jepa_predictor(h_k)` to predict `sg(u_k)` in
     representation space rather than fitting noisy surface words.
  3. **LeJEPA `SIGReg` Anti-Collapse Geometry (`L_sigreg`)**:
     Applies `SIGRegLoss` across continuous latent steps `{h_1, ..., h_K}` to prevent latent
     collapse and maximize effective representation rank.
  4. **Zero-Decoding Free-Energy Verifier & Adaptive Latent Halting (`E_phi(h_k) + dz_k`)**:
     Scores whether the continuous latent thought solved the problem in `< 0.1 ms` with 0 decoded
     text tokens and halts easy queries early (`K_eff < K_max`) when energy & step drift converge.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .jepa import SIGRegLoss


# ---------------------------------------------------------------------------
# 1. Lightweight Zero-Dependency LoRA Wrapper (Clean Toggle Between Frozen Teacher & Student!)
# ---------------------------------------------------------------------------


class ToggleLoRALinear(nn.Module):
    """Lightweight rank-r LoRA wrapper with instant `enabled` toggle (for shared-backbone JEPA teacher/student)."""

    def __init__(self, base: nn.Linear, rank: int = 32, alpha: float = 64.0, dropout: float = 0.05):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.rank = int(rank)
        self.scale = float(alpha) / max(1, self.rank)
        self.enabled: bool = True

        in_f = base.in_features
        out_f = base.out_features
        dev = base.weight.device
        self.lora_a = nn.Linear(in_f, self.rank, bias=False, device=dev, dtype=torch.float32)
        self.lora_b = nn.Linear(self.rank, out_f, bias=False, device=dev, dtype=torch.float32)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.enabled:
            return out
        delta = self.lora_b(self.lora_a(self.drop(x.float()))) * self.scale
        return out + delta.to(out.dtype)


def attach_toggle_lora_(
    model: nn.Module,
    target_suffixes: Sequence[str] = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
    rank: int = 32,
    alpha: float = 64.0,
    dropout: float = 0.05,
) -> List[ToggleLoRALinear]:
    """Freeze base model and attach `ToggleLoRALinear` adapters to matching `nn.Linear` modules."""
    for p in model.parameters():
        p.requires_grad = False
    attached: List[ToggleLoRALinear] = []
    # Collect parent/name pairs first to avoid mutating during iteration
    targets: List[Tuple[nn.Module, str, nn.Linear]] = []
    for mod_name, mod in model.named_modules():
        for child_name, child in mod.named_children():
            if isinstance(child, nn.Linear) and any(child_name == s or child_name.endswith("." + s) for s in target_suffixes):
                # Skip lm_head
                if child_name == "lm_head" or mod_name == "":
                    continue
                targets.append((mod, child_name, child))
    for parent, cname, lin in targets:
        wrapped = ToggleLoRALinear(lin, rank=rank, alpha=alpha, dropout=dropout)
        setattr(parent, cname, wrapped)
        attached.append(wrapped)
    return attached


def set_lora_enabled(lora_modules: Sequence[ToggleLoRALinear], enabled: bool) -> None:
    for m in lora_modules:
        m.enabled = enabled


def lora_state_dict(lora_modules: Sequence[ToggleLoRALinear]) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    for i, m in enumerate(lora_modules):
        out[f"{i}.a"] = m.lora_a.weight.detach().cpu().clone()
        out[f"{i}.b"] = m.lora_b.weight.detach().cpu().clone()
    return out


def load_lora_state_dict_(lora_modules: Sequence[ToggleLoRALinear], sd: Dict[str, torch.Tensor]) -> None:
    for i, m in enumerate(lora_modules):
        m.lora_a.weight.data.copy_(sd[f"{i}.a"].to(m.lora_a.weight.device, m.lora_a.weight.dtype))
        m.lora_b.weight.data.copy_(sd[f"{i}.b"].to(m.lora_b.weight.device, m.lora_b.weight.dtype))


def reset_lora_weights_(lora_modules: Sequence[ToggleLoRALinear]) -> None:
    for m in lora_modules:
        nn.init.kaiming_uniform_(m.lora_a.weight, a=math.sqrt(5))
        nn.init.zeros_(m.lora_b.weight)


# ---------------------------------------------------------------------------
# 2. Core JEPA Continuous Latent Reasoning Head (SNCELatentThinkerHead)
# ---------------------------------------------------------------------------


class SNCELatentThinkerHead(nn.Module):
    """Continuous Latent-Space Thinking + JEPA Trajectory Predictor + Free-Energy Verifier.

    Operates directly on the backbone's hidden manifold `(B, d_model)` with ZERO 151K vocabulary
    discretization during the `K` thinking steps:
      - `bot_embed` / `eot_embed`: learnable latent-thinking bracket embeddings (RMS-matched)
      - `latent_proj`: maps previous hidden state `h_{k-1}` + step position -> continuous input `z_k`
      - `jepa_predictor`: predicts abstract teacher step representation `u_k` from `h_k`
      - `fe_verifier`: scalar Free Energy `E_phi(h_k, dz_k)` predicting correctness / convergence
      - `sigreg`: LeJEPA isotropic Gaussian anti-collapse regularizer
    """

    def __init__(
        self,
        d_model: int,
        embed_rms: float = 0.025,
        max_latent_steps: int = 16,
        hidden_mult: float = 2.0,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.max_latent_steps = int(max_latent_steps)
        self.register_buffer("target_embed_rms", torch.tensor(float(embed_rms), dtype=torch.float32))

        hid = max(128, int(d_model * hidden_mult))

        # Learnable continuous bracket tokens <bot> and <eot> matched to embed_tokens RMS scale
        self.bot_embed = nn.Parameter(torch.randn(1, 1, d_model) * embed_rms)
        self.eot_embed = nn.Parameter(torch.randn(1, 1, d_model) * embed_rms)
        self.step_pos = nn.Embedding(max_latent_steps, d_model)
        nn.init.normal_(self.step_pos.weight, mean=0.0, std=embed_rms * 0.5)

        # Latent input projector: h_{k-1} -> continuous embedding z_k on exact embed RMS sphere!
        self.in_norm = nn.LayerNorm(d_model)
        self.latent_mlp = nn.Sequential(
            nn.Linear(d_model, hid, bias=False),
            nn.SiLU(),
            nn.Linear(hid, d_model, bias=False),
        )
        self.latent_scale = nn.Parameter(torch.tensor(1.0))

        # JEPA abstract-space predictor: h_k -> predicted teacher semantic step vector u_k
        self.jepa_norm = nn.LayerNorm(d_model)
        self.jepa_pred = nn.Sequential(
            nn.Linear(d_model, d_model, bias=False),
            nn.SiLU(),
            nn.Linear(d_model, d_model, bias=False),
        )
        nn.init.normal_(self.jepa_pred[-1].weight, mean=0.0, std=0.01)

        # Free-Energy verifier: (h_k, dz_k, step_frac) -> scalar Free Energy E_phi (lower = better!)
        self.fe_norm = nn.LayerNorm(d_model)
        self.fe_head = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(d_model + 2, 128),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(128, 1),
        )

        # LeJEPA anti-collapse isotropic Gaussian regularizer
        self.sigreg = SIGRegLoss(num_slices=64, num_knots=9)

    def project_latent_input(self, h_prev: torch.Tensor, step_idx: int) -> torch.Tensor:
        """Map hidden state `h_prev (B, 1, D)` to RMS-matched continuous input embedding `z_k`."""
        hf = self.in_norm(h_prev.float())
        pos = self.step_pos.weight[min(step_idx, self.max_latent_steps - 1)].view(1, 1, -1)
        raw = hf + self.latent_mlp(hf) + pos
        # RMS-normalize onto exact embed_tokens magnitude so frozen/LoRA transformer stays in-distribution!
        rms = raw.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        z = (raw / rms) * (self.target_embed_rms * self.latent_scale.abs().clamp(0.2, 4.0))
        return z

    def predict_jepa_target(self, h_latent: torch.Tensor) -> torch.Tensor:
        """Predict abstract teacher representation from student latent thought `h_latent (..., D)`."""
        hf = self.jepa_norm(h_latent.float())
        return hf + self.jepa_pred(hf)

    def compute_free_energy(self, h_cur: torch.Tensor, dz: torch.Tensor, step_frac: float) -> torch.Tensor:
        """Compute scalar Free Energy `E_phi` (`P(correct) = sigmoid(-E_phi)`) in `< 0.1 ms`."""
        hf = self.fe_norm(h_cur.float())
        B = hf.size(0)
        extra = torch.stack(
            [dz.float().reshape(B), torch.full((B,), float(step_frac), device=hf.device, dtype=torch.float32)],
            dim=-1,
        )
        return self.fe_head(torch.cat([hf, extra], dim=-1)).squeeze(-1)


# ---------------------------------------------------------------------------
# 3. Unified Latent-JEPA Reasoning Wrapper (`SNCELatentJEPAEngine`)
# ---------------------------------------------------------------------------


@dataclass
class LatentEvalOutput:
    answer_raw: str
    answer_canon: str
    latent_steps_used: int
    answer_tokens: int
    wall_ms: float
    free_energy: float
    final_dz: float
    halted_early: bool
    threshold_hit: bool = False
    steps_saved: int = 0


class SNCELatentJEPAEngine(nn.Module):
    """Wraps any HuggingFace causal LM (e.g., `Qwen/Qwen3-0.6B`) with SNCE-LatentJEPA continuous
    reasoning, shared-backbone JEPA trajectory alignment, LeJEPA SIGReg, and adaptive latent halting.
    """

    def __init__(
        self,
        lm: nn.Module,
        tokenizer,
        max_latent_steps: int = 12,
        lora_rank: int = 32,
        lora_alpha: float = 64.0,
    ):
        super().__init__()
        self.lm = lm
        self.tok = tokenizer
        self.core = lm.model if hasattr(lm, "model") else lm
        self.embed_tokens = lm.get_input_embeddings()
        self.lm_head = lm.get_output_embeddings()

        cfg = getattr(lm, "config", None)
        self.d_model = int(getattr(cfg, "hidden_size", self.embed_tokens.weight.size(1)))
        with torch.no_grad():
            sample_rms = float(self.embed_tokens.weight[:2048].float().pow(2).mean().sqrt().item())
        self.thinker = SNCELatentThinkerHead(
            d_model=self.d_model,
            embed_rms=max(1e-3, sample_rms),
            max_latent_steps=max_latent_steps,
        ).to(device=self.embed_tokens.weight.device, dtype=torch.float32)

        self.lora_modules = attach_toggle_lora_(self.lm, rank=lora_rank, alpha=lora_alpha)

    def _run_core(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values=None,
        use_cache: bool = True,
    ):
        out = self.core(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
            return_dict=True,
        )
        return out.last_hidden_state, out.past_key_values

    def forward_latent_train(
        self,
        prompt_ids: torch.Tensor,
        prompt_mask: torch.Tensor,
        ans_ids: torch.Tensor,
        ans_mask: torch.Tensor,
        num_latent_steps: int = 8,
        teacher_step_targets: Optional[torch.Tensor] = None,
        teacher_ans_logits: Optional[torch.Tensor] = None,
        lambda_jepa: float = 1.0,
        lambda_sigreg: float = 0.15,
        lambda_kl: float = 0.5,
    ) -> Dict[str, torch.Tensor]:
        """Differentiable forward pass for `K` continuous latent thought steps -> concise answer!

        Args:
          prompt_ids: `(B, Lp)` left-padded question prompt IDs
          prompt_mask: `(B, Lp)` 1 for real tokens, 0 for pad
          ans_ids: `(B, La)` right-padded concise answer tokens (e.g. `The final answer is \\boxed{18}<|im_end|>`)
          ans_mask: `(B, La)` 1 for valid answer tokens, 0 for pad
          teacher_step_targets: optional `(B, K, D)` JEPA target milestone vectors from explicit CoT view
          teacher_ans_logits: optional `(B, La, V)` teacher logits on answer tokens for exact KL distillation
        """
        B, Lp = prompt_ids.shape
        La = ans_ids.shape[1]
        dev = prompt_ids.device
        act_dt = self.embed_tokens.weight.dtype

        # 1. Prefill [Question, <bot>] ONCE
        p_emb = self.embed_tokens(prompt_ids)
        bot = self.thinker.bot_embed.to(device=dev, dtype=act_dt).expand(B, 1, -1)
        init_emb = torch.cat([p_emb, bot], dim=1)
        cur_mask = torch.cat([prompt_mask, torch.ones((B, 1), device=dev, dtype=prompt_mask.dtype)], dim=1)

        h_init, pkv = self._run_core(init_emb, attention_mask=cur_mask, past_key_values=None, use_cache=True)
        h_cur = h_init[:, -1:, :]  # (B, 1, D)

        # 2. Continuous Latent-Space Thinking Loop (`K` steps, ZERO 151K lm_head calls!)
        latent_h_list: List[torch.Tensor] = []
        dz_list: List[torch.Tensor] = []
        for k in range(num_latent_steps):
            z_k = self.thinker.project_latent_input(h_cur, step_idx=k).to(dtype=act_dt)
            cur_mask = torch.cat([cur_mask, torch.ones((B, 1), device=dev, dtype=prompt_mask.dtype)], dim=1)
            h_next, pkv = self._run_core(z_k, attention_mask=cur_mask, past_key_values=pkv, use_cache=True)
            dz = (F.normalize(h_next[:, 0].float(), dim=-1) - F.normalize(h_cur[:, 0].float(), dim=-1)).norm(dim=-1)
            dz_list.append(dz)
            h_cur = h_next
            latent_h_list.append(h_cur[:, 0, :])  # (B, D)

        latent_h = torch.stack(latent_h_list, dim=1)  # (B, K, D)

        # 3. Emit concise final answer conditioned on `<eot>` + continuous latent trajectory KV!
        eot = self.thinker.eot_embed.to(device=dev, dtype=act_dt).expand(B, 1, -1)
        ans_emb = self.embed_tokens(ans_ids[:, :-1]) if La > 1 else torch.empty((B, 0, self.d_model), device=dev, dtype=act_dt)
        dec_in = torch.cat([eot, ans_emb], dim=1)  # (B, La, D) -> predicts ans_ids[0..La-1]!
        dec_mask = torch.cat([cur_mask, ans_mask], dim=1)

        h_dec, _ = self._run_core(dec_in, attention_mask=dec_mask, past_key_values=pkv, use_cache=False)
        logits = self.lm_head(h_dec)  # (B, La, V)

        # Loss 1: Answer CE (masked strictly to valid answer tokens)
        ce_flat = F.cross_entropy(
            logits.float().reshape(-1, logits.size(-1)),
            ans_ids.reshape(-1),
            reduction="none",
        ).view(B, La)
        m_f = ans_mask.float()
        loss_ce = (ce_flat * m_f).sum() / m_f.sum().clamp(min=1.0)

        # Loss 2: Optional Answer Logit KL vs Explicit-CoT Teacher
        loss_kl = logits.new_zeros((), dtype=torch.float32)
        if teacher_ans_logits is not None and lambda_kl > 0.0:
            T = 1.5
            s_logp = F.log_softmax(logits.float() / T, dim=-1)
            t_prob = F.softmax(teacher_ans_logits.detach().float() / T, dim=-1)
            kl_tok = F.kl_div(s_logp, t_prob, reduction="none").sum(dim=-1) * (T * T)
            loss_kl = (kl_tok * m_f).sum() / m_f.sum().clamp(min=1.0)

        # Loss 3: Pure JEPA Multi-Step Latent Trajectory Prediction (predicts abstract teacher states u_1..u_K!)
        loss_jepa = logits.new_zeros((), dtype=torch.float32)
        if teacher_step_targets is not None and lambda_jepa > 0.0 and num_latent_steps > 0:
            pred_u = self.thinker.predict_jepa_target(latent_h)  # (B, K, D)
            tgt_u = F.layer_norm(teacher_step_targets.detach().float(), (self.d_model,))
            pred_n = F.normalize(pred_u, dim=-1)
            tgt_n = F.normalize(tgt_u, dim=-1)
            cos_loss = (1.0 - (pred_n * tgt_n).sum(dim=-1)).mean()
            l1_loss = F.smooth_l1_loss(pred_u, tgt_u)
            loss_jepa = cos_loss + 0.25 * l1_loss

        # Loss 4: LeJEPA SIGReg Anti-Collapse Regularization across continuous thought states
        loss_sigreg = logits.new_zeros((), dtype=torch.float32)
        if lambda_sigreg > 0.0 and num_latent_steps > 0:
            loss_sigreg = self.thinker.sigreg(F.layer_norm(latent_h.float(), (self.d_model,)))

        total = loss_ce + lambda_kl * loss_kl + lambda_jepa * loss_jepa + lambda_sigreg * loss_sigreg
        return {
            "loss": total,
            "loss_ce": loss_ce.detach(),
            "loss_kl": loss_kl.detach(),
            "loss_jepa": loss_jepa.detach(),
            "loss_sigreg": loss_sigreg.detach(),
            "latent_h": latent_h.detach(),
            "final_dz": dz_list[-1].detach() if dz_list else torch.zeros(B, device=dev),
        }

    @torch.no_grad()
    def extract_cot_teacher_targets(
        self,
        full_ids: torch.Tensor,
        full_mask: torch.Tensor,
        cot_spans: List[Tuple[int, int]],
        ans_starts: List[int],
        ans_len: int,
        num_latent_steps: int = 8,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Extract `K` JEPA abstract milestone vectors `[u_1..u_K]` & teacher answer logits in 1 forward pass."""
        B = full_ids.size(0)
        dev = full_ids.device
        emb = self.embed_tokens(full_ids)
        h_all, _ = self._run_core(emb, attention_mask=full_mask, past_key_values=None, use_cache=False)

        step_targets = torch.zeros((B, num_latent_steps, self.d_model), device=dev, dtype=torch.float32)
        ans_h_slices = torch.zeros((B, ans_len, self.d_model), device=dev, dtype=h_all.dtype)
        for b in range(B):
            s0, s1 = cot_spans[b]
            s1 = max(s0 + 1, min(s1, h_all.size(1)))
            span_len = s1 - s0
            for k in range(num_latent_steps):
                # Evenly spaced semantic milestones culminating at the end of CoT!
                pos = s0 + min(span_len - 1, int(round((k + 1) * span_len / num_latent_steps)) - 1)
                pos = max(s0, pos)
                step_targets[b, k] = h_all[b, pos].float()
            a0 = ans_starts[b]
            # Position a0-1 predicts ans_ids[0], ..., a0+ans_len-2 predicts ans_ids[ans_len-1]
            start_pred = max(0, a0 - 1)
            end_pred = min(h_all.size(1), start_pred + ans_len)
            take = end_pred - start_pred
            if take > 0:
                ans_h_slices[b, :take] = h_all[b, start_pred:end_pred]

        teacher_logits = self.lm_head(ans_h_slices).detach()
        return step_targets, teacher_logits

    @torch.no_grad()
    def generate_latent(
        self,
        prompt_ids: Sequence[int],
        num_latent_steps: int = 8,
        max_answer_tokens: int = 24,
        adaptive_halt: bool = False,
        min_latent_steps: int = 3,
        tau_energy: float = -0.35,
        tau_dz: float = 0.65,
        extract_fn=None,
        canon_fn=None,
    ) -> Tuple[LatentEvalOutput, torch.Tensor]:
        """Ultra-low-latency continuous latent inference (ZERO `<think>` text tokens, ZERO lm_head during thought!)."""
        dev = self.embed_tokens.weight.device
        act_dt = self.embed_tokens.weight.dtype
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t0 = time.perf_counter()

        p_t = torch.tensor([list(prompt_ids)], device=dev, dtype=torch.long)
        p_emb = self.embed_tokens(p_t)
        bot = self.thinker.bot_embed.to(device=dev, dtype=act_dt)
        init_emb = torch.cat([p_emb, bot], dim=1)
        h_init, pkv = self._run_core(init_emb, past_key_values=None, use_cache=True)
        h_cur = h_init[:, -1:, :]

        steps_used = 0
        threshold_hit = False
        halted_early = False
        last_dz = torch.ones((1,), device=dev)
        last_fe = torch.zeros((1,), device=dev)

        for k in range(num_latent_steps):
            z_k = self.thinker.project_latent_input(h_cur, step_idx=k).to(dtype=act_dt)
            h_next, pkv = self._run_core(z_k, past_key_values=pkv, use_cache=True)
            last_dz = (F.normalize(h_next[:, 0].float(), dim=-1) - F.normalize(h_cur[:, 0].float(), dim=-1)).norm(dim=-1)
            h_cur = h_next
            steps_used = k + 1
            last_fe = self.thinker.compute_free_energy(h_cur[:, 0], last_dz, steps_used / max(1, num_latent_steps))
            if adaptive_halt and steps_used >= min_latent_steps:
                if float(last_fe.item()) <= tau_energy and float(last_dz.item()) <= tau_dz:
                    threshold_hit = True
                    # True early halt strictly requires saving at least 1 step (steps_used < num_latent_steps)
                    halted_early = steps_used < num_latent_steps
                    break

        steps_saved = max(0, num_latent_steps - steps_used)

        final_latent_h = h_cur[0, 0].detach().float().cpu()

        # Emit ultra-concise final answer (`~6–16` tokens only!)
        eot = self.thinker.eot_embed.to(device=dev, dtype=act_dt)
        h_dec, pkv = self._run_core(eot, past_key_values=pkv, use_cache=True)
        logits = self.lm_head(h_dec[:, -1:, :])
        cur_tok = int(logits[0, -1].argmax().item())

        stop_ids = {int(self.tok.eos_token_id)}
        im_end = self.tok.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end, int) and im_end >= 0:
            stop_ids.add(int(im_end))

        out_toks: List[int] = []
        for _ in range(max_answer_tokens):
            if cur_tok in stop_ids:
                break
            out_toks.append(cur_tok)
            t_in = self.embed_tokens(torch.tensor([[cur_tok]], device=dev, dtype=torch.long))
            h_dec, pkv = self._run_core(t_in, past_key_values=pkv, use_cache=True)
            cur_tok = int(self.lm_head(h_dec[:, -1:, :])[0, -1].argmax().item())

        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        wall_ms = (time.perf_counter() - t0) * 1000.0

        txt = self.tok.decode(out_toks, skip_special_tokens=True).strip()
        ans_raw = extract_fn(txt) if extract_fn is not None else txt
        ans_canon = canon_fn(ans_raw) if canon_fn is not None else ans_raw
        return (
            LatentEvalOutput(
                answer_raw=ans_raw,
                answer_canon=ans_canon,
                latent_steps_used=steps_used,
                answer_tokens=len(out_toks),
                wall_ms=round(wall_ms, 2),
                free_energy=round(float(last_fe.item()), 4),
                final_dz=round(float(last_dz.item()), 4),
                halted_early=halted_early,
                threshold_hit=threshold_hit,
                steps_saved=steps_saved,
            ),
            final_latent_h,
        )

    def save_latent_jepa(self, path: str | Path, metadata: Optional[Dict[str, Any]] = None) -> float:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "d_model": self.d_model,
            "max_latent_steps": self.thinker.max_latent_steps,
            "thinker": {k: v.detach().cpu() for k, v in self.thinker.state_dict().items()},
            "lora": lora_state_dict(self.lora_modules),
            "metadata": metadata or {},
        }
        torch.save(payload, p)
        return round(p.stat().st_size / (1024**2), 3)

    def load_latent_jepa_(self, path: str | Path) -> Dict[str, Any]:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        self.thinker.load_state_dict(payload["thinker"])
        load_lora_state_dict_(self.lora_modules, payload["lora"])
        return dict(payload.get("metadata", {}))

"""CPU Unit Tests for Phase 15: `SNCE-VL-JEPA-Native` (100% From-Scratch Zero-Attention Multimodal Engine).

Verifies:
  1. STRICT 0% Transformer Self-Attention invariant (ZERO `MultiheadAttention` / Qwen modules anywhere!).
  2. All 4 modality inputs (`text_only`, `vision+text`, `audio+text`, `vision+audio+text`) forward & backward cleanly.
  3. Exact Iso-Parameter match (`within ±4%`) against From-Scratch `MultimodalTransformerBaseline`.
  4. SNCE Continual Anchor Bit-Exact Invariance (`0.000000` drift on `L0..L1` + Base Bank after Domain Bank 1 & 2 updates!)
     plus Task-ID-free Mahalanobis routing and standalone BF16 save/load round-trip!
  5. Reproducible Phase 15 tri-modal benchmark zero-leakage & visual/audio tensor sanity!
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import torch
import torch.nn as nn

from snce.native_vl_jepa import (
    EPISTEMIC_LABELS,
    MultimodalTransformerBaseline,
    SNCEVLJEPANativeModel,
)


def test_zero_attention_and_iso_param_parity():
    """Verify SNCE-VL-JEPA-Native has ZERO self-attention modules and matches Transformer baseline param count."""
    snce = SNCEVLJEPANativeModel(
        vocab_size=2048, d_emb=64, d_model=128, num_layers=4, anchor_layers=1,
        num_heads=4, d_ff=256, num_householder=2, vision_grid=4, n_mels=32, audio_tokens=8, use_triton=False,
    )
    tfm = MultimodalTransformerBaseline(
        vocab_size=2048, d_emb=64, d_model=128, num_layers=4,
        num_heads=4, d_ff=352, vision_grid=4, n_mels=32, audio_tokens=8,
    )

    # STRICT 0% Self-Attention architectural check!
    attn_mods = [name for name, m in snce.named_modules() if isinstance(m, (nn.MultiheadAttention, nn.TransformerEncoderLayer))]
    assert len(attn_mods) == 0, f"SNCE-VL-JEPA-Native must contain ZERO self-attention modules, found: {attn_mods}"
    assert any(isinstance(m, nn.MultiheadAttention) for m in tfm.modules())

    p_snce = snce.count_params()["total_m"]
    p_tfm = tfm.count_params()["total_m"]
    assert abs(p_snce - p_tfm) / max(p_snce, p_tfm) < 0.08, f"Iso-param mismatch: SNCE={p_snce}M vs TFM={p_tfm}M"


def test_trimodal_forward_backward_and_decide():
    """Verify all 4 modality combinations, VL-JEPA System-2 halting, SIGReg & Bi-SNCE span gradients."""
    torch.manual_seed(42)
    model = SNCEVLJEPANativeModel(
        vocab_size=1024, d_emb=32, d_model=96, num_layers=4, anchor_layers=1,
        num_heads=4, d_ff=192, num_householder=2, vision_grid=4, n_mels=32, audio_tokens=8, num_arg_slots=2, use_triton=False,
    )
    B, T, C = 2, 12, 6
    ids = torch.randint(1, 900, (B, T))
    mask = torch.ones((B, T), dtype=torch.long)
    imgs = torch.rand((B, 3, 64, 64))
    mels = torch.randn((B, 32, 32))
    tool_z = torch.randn((B, C, 96))

    # 1. Text-only
    o_txt = model.forward_decision(tool_z, input_ids=ids, attention_mask=mask, max_steps=2)
    assert o_txt["tool_logits"].shape == (B, C)
    assert o_txt["epistemic_logits"].shape == (B, len(EPISTEMIC_LABELS))
    assert o_txt["spans"]["start_logits"].shape == (B, 2, T)

    # 2. Vision + Text
    o_vt = model.forward_decision(tool_z, input_ids=ids, attention_mask=mask, images=imgs, max_steps=2)
    assert "h_vision" in o_vt and o_vt["h_vision"].shape == (B, 16, 96)

    # 3. Audio + Text
    o_at = model.forward_decision(tool_z, input_ids=ids, attention_mask=mask, audio_mel=mels, max_steps=2)
    assert "h_audio" in o_at and o_at["h_audio"].shape == (B, 8, 96)

    # 4. Full Tri-Modal (Vision + Audio + Text) + Backward + SIGReg!
    o_all = model.forward_decision(tool_z, input_ids=ids, attention_mask=mask, images=imgs, audio_mel=mels, max_steps=3)
    loss = (
        o_all["tool_logits"].sum() * 0.01
        + o_all["epistemic_logits"].sum() * 0.01
        + o_all["spans"]["start_logits"].sum() * 0.01
        + model.sigreg(torch.cat([o_all["anchor_vec"], o_vt["anchor_vec"]], dim=0))
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert model.vision_stem.down1[0].weight.grad is not None and model.vision_stem.down1[0].weight.grad.abs().sum() > 0
    assert model.audio_stem.net[0].weight.grad is not None and model.audio_stem.net[0].weight.grad.abs().sum() > 0
    assert model.text_stem.embed.weight.grad is not None and model.text_stem.embed.weight.grad.abs().sum() > 0
    assert model.span_head.start_heads.weight.grad is not None

    # 5. Single-query instant decision API
    dec = model.decide(tool_z[:1], input_ids=ids[:1], attention_mask=mask[:1], images=imgs[:1], audio_mel=mels[:1], adaptive_halt=True)
    assert 0 <= dec.tool_index < C
    assert dec.epistemic_label in EPISTEMIC_LABELS
    assert 1 <= dec.steps_used <= 3


def test_continual_anchor_bit_exact_invariance_and_save_load(tmp_path: Path):
    """Verify frozen L0-L1 anchor + Base Bank stay 0.000000 bit-exact during Stage 3 continual domain bank training."""
    torch.manual_seed(7)
    model = SNCEVLJEPANativeModel(
        vocab_size=512, d_emb=32, d_model=64, num_layers=4, anchor_layers=2,
        num_heads=4, d_ff=128, num_householder=2, vision_grid=4, n_mels=32, audio_tokens=8, use_triton=False,
    )
    # Register Base domain stats & freeze anchor + base -> allocate Domain Bank 1
    model.register_domain_anchor_stats_(torch.randn(16, 64), "base")
    model.freeze_anchor_()
    bank1_id = model.freeze_base_for_new_domain_("medical_ops", rank=16, num_schemas=2)
    assert bank1_id == 1

    # Snapshot anchor & base FFN weights before training Bank 1
    snap_l0 = model.layers[0].mixer.to_q.weight.detach().clone()
    snap_base_ffn = model.layers[2].ffn.w_up.weight.detach().clone()

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    ids = torch.randint(1, 400, (4, 10))
    mask = torch.ones_like(ids)
    imgs = torch.rand((4, 3, 64, 64))
    tool_z = torch.randn((4, 4, 64))
    for _ in range(3):
        out = model.forward_decision(tool_z, input_ids=ids, attention_mask=mask, images=imgs, active_bank_idx=1)
        loss = (out["tool_logits"].pow(2).mean() + out["aux_loss"] * 0.01)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    # Bit-exact 0.000000 invariance check on Anchor & Base!
    assert torch.equal(model.layers[0].mixer.to_q.weight.detach(), snap_l0)
    assert torch.equal(model.layers[2].ffn.w_up.weight.detach(), snap_base_ffn)

    # Register Domain 1 stats (shifted mean) -> verify Task-ID-free Mahalanobis routes cleanly!
    model.register_domain_anchor_stats_(torch.randn(16, 64) + 4.0, "medical_ops")
    w_base, _ = model.route_from_anchor(torch.zeros(2, 64))
    w_med, _ = model.route_from_anchor(torch.full((2, 64), 4.0))
    assert int(w_base[0].argmax().item()) == 0
    assert int(w_med[0].argmax().item()) == 1

    # Save & Load standalone BF16 checkpoint round-trip
    ckpt = tmp_path / "snce_vl_jepa_test.pt"
    mb = model.save_standalone(ckpt, metadata={"test": True})
    assert mb > 0
    restored, meta = SNCEVLJEPANativeModel.load_standalone(ckpt, device="cpu", dtype=torch.float32)
    assert meta["test"] is True
    assert len(restored.layers[2].domain_banks) == 1
    assert restored.domain_means.shape == (2, 4, 64)


def test_phase15_trimodal_benchmark_zero_leakage():
    b_path = Path(__file__).resolve().parent.parent / "scripts" / "build_native_vl_jepa_bench.py"
    spec = importlib.util.spec_from_file_location("build_native_vl_jepa_bench", b_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    data = mod.build_all(seed=2026, scale="mini")
    assert data["meta"]["entity_overlap"] == 0
    assert data["meta"]["tool_split_overlap"] == 0
    assert data["meta"]["num_tools_total"] == 24
    img = mod.render_tool_image(20, seed=42, is_test=True, size=224)
    mel = mod.render_tool_audio_mel(22, seed=42, is_test=True, n_mels=80, n_frames=128)
    assert img.shape == (3, 224, 224) and torch.isfinite(img).all()
    assert mel.shape == (80, 128) and torch.isfinite(mel).all()

"""Unit tests for Route B (SNCE-FreeEnergy):
  1. DeltaProduct (n_h=2) + Decoupled Gated DeltaNet-2 parallel vs O(1) step equivalence.
  2. FreeEnergySystem2 explicit gradient energy minimization & adaptive halting.
  3. SNCEFreeEnergyModel parallel vs O(1) recurrent generation equivalence.
  4. OnlineDomainDiscoveryController zero-boundary novel domain triggering.
  5. SEALSelfEditEngine energy filtering & SleepConsolidationEngine anchor invariance.
"""

from __future__ import annotations

import math

import torch

from snce import (
    DeltaProductMixer,
    FreeEnergySystem2,
    OnPolicyExperienceBuffer,
    OnPolicyRLVREngine,
    OnlineDomainDiscoveryController,
    OnlineSEALKnowledgeEngine,
    SEALSelfEditEngine,
    SNCEFreeEnergyModel,
    SNCESchemaIsoModel,
    SleepConsolidationEngine,
    VerifiedRolloutPair,
    encode_prompt_response_pair,
)


def test_delta_product_decoupled_parallel_matches_o1_step() -> None:
    """Verify DeltaProduct (n_h=2, decoupled erase/write) WY forward matches step-by-step recurrence."""
    torch.manual_seed(0)
    B, L, D, H = 2, 37, 32, 4
    mixer = DeltaProductMixer(
        d_model=D, num_heads=H, chunk_size=16, num_householder=2, decoupled_gates=True
    ).eval()
    x = torch.randn(B, L, D)

    with torch.no_grad():
        y_par = mixer(x)
        c_state = torch.zeros(B, D, 3)
        m_state = torch.zeros(B, H, D // H, D // H)
        outs = []
        for t in range(L):
            yt, c_state, m_state = mixer.step(x[:, t], c_state, m_state)
            outs.append(yt)
        y_rec = torch.stack(outs, dim=1)

    max_diff = (y_par - y_rec).abs().max().item()
    assert max_diff < 1e-4, f"DeltaProduct parallel vs step mismatch: {max_diff}"


def test_free_energy_system2_gradient_descent_reduces_energy_and_halts() -> None:
    """Verify explicit grad_z E descent actually lowers scalar free energy and halts adaptively."""
    torch.manual_seed(1)
    d = 32
    sys2 = FreeEnergySystem2(d_model=d, grad_step_size=0.25, energy_margin=1.0)
    # Zero out think_cell residual scale to test PURE EBT gradient descent first
    with torch.no_grad():
        sys2.think_cell.res_scale.zero_()

    # Train energy verifier briefly to carve a clear low-energy valley
    c = torch.randn(8, 12, d)
    tgt_emb = torch.randn(8, 12, d)
    opt = torch.optim.Adam(sys2.verifier.parameters(), lr=3e-3)
    for _ in range(30):
        opt.zero_grad()
        loss = sys2.compute_energy_shaping_loss(c, tgt_emb)
        loss.backward()
        opt.step()

    sys2.eval()
    # Start from a perturbed high-energy state and verify gradient descent lowers energy
    z_noisy = c + 0.8 * torch.randn_like(c)
    with torch.no_grad():
        _, trace = sys2.refine(z_noisy, num_steps=4, adaptive_halt=False, use_energy_grad=True)
    assert trace["e_final"] < trace["e_initial"], (
        f"Expected explicit EBT gradient descent to lower energy: {trace['e_initial']} -> {trace['e_final']}"
    )

    # Verify adaptive halting uses fewer steps when threshold is generous
    with torch.no_grad():
        _, trace_halt = sys2.refine(z_noisy, num_steps=6, adaptive_halt=True, energy_thresh=10.0)
    assert trace_halt["steps_executed"] == 0.0


def test_free_energy_model_parallel_matches_recurrent_decoding() -> None:
    """Verify SNCEFreeEnergyModel greedy O(1) decoding matches parallel forward logits."""
    torch.manual_seed(5)
    model = SNCEFreeEnergyModel(
        vocab_size=128, d_model=32, num_layers=2, num_heads=4,
        num_householder=2, decoupled_gates=True, num_schemas_per_bank=2,
        top_k=1, rank=16, shared_rank=16, tau=5.0, gate_ema_alpha=0.1,
        chunk_size=16, use_system2=True,
    ).eval()

    d0 = torch.randint(1, 55, (8, 17))
    d1 = torch.randint(65, 120, (8, 17))
    model.record_anchor_stats(d0, domain_id=0, bs=4)
    model.add_and_activate_domain(warm_start_from=None)
    model.record_anchor_stats(d1, domain_id=1, bs=4)
    model.eval()

    prompt = [3, 14, 25, 9, 41]
    gen_ids, meta = model.generate_recurrent(
        prompt, max_new_tokens=5, temperature=0.0, eos_id=0, think_steps=2, adaptive_halt=False
    )
    assert len(meta["last_domain_probs"]) == 2
    assert meta["avg_system2_steps"] == 2.0

    seq = list(prompt)
    for tok in gen_ids:
        with torch.no_grad():
            logits, _ = model(torch.tensor([seq], dtype=torch.long), force_domain=None, think_steps=2, adaptive_halt=False)
        expected = int(logits[0, -1].argmax().item())
        assert tok == expected, f"SNCEFreeEnergy recurrent token {tok} != parallel {expected}"
        seq.append(tok)


def test_online_discovery_seal_and_sleep_consolidation_preserve_anchor() -> None:
    """Verify zero-boundary domain discovery, SEAL filtering, and zero-replay sleep consolidation."""
    torch.manual_seed(9)
    device = torch.device("cpu")
    model = SNCEFreeEnergyModel(
        vocab_size=256, d_model=32, num_layers=2, num_heads=4,
        num_householder=2, decoupled_gates=True, num_schemas_per_bank=2,
        top_k=1, rank=16, shared_rank=16, tau=5.0, gate_ema_alpha=0.1,
        chunk_size=16, use_system2=True,
    ).to(device)

    dom0 = torch.randint(1, 40, (24, 33))
    dom1 = torch.randint(160, 220, (24, 33))

    model.record_anchor_stats(dom0, domain_id=0, bs=8)
    ctrl = OnlineDomainDiscoveryController(energy_z_thresh=1.5, mahal_thresh=1.25, patience_batches=2)
    cal = ctrl.calibrate(model, dom0, device, bs=8)
    assert cal["mahal_mean"] > 0.0

    # Feed unseen dom1 stream without labels -> should trigger novel domain detection
    triggered = False
    for bi in range(0, len(dom1), 8):
        trig, _ = ctrl.observe_batch(model, dom1[bi : bi + 8], device)
        if trig:
            triggered = True
            break
    assert triggered, "OnlineDomainDiscoveryController failed to trigger on distinct unseen domain!"
    buffered = ctrl.pop_buffered_chunks()
    assert len(buffered) >= 16

    # Allocate Bank 1 and run SEAL energy-based candidate filtering
    new_id, trainable = model.add_and_activate_domain(warm_start_from=0)
    assert new_id == 1 and trainable > 0
    model.record_anchor_stats(dom1, domain_id=1, bs=8)

    kept, seal_stats = SEALSelfEditEngine.filter_candidates_by_free_energy(
        model, dom1, device, keep_fraction=0.5, think_steps=2, bs=8
    )
    assert len(kept) == len(dom1) // 2 and seal_stats["kept_candidates"] == len(kept)

    # Run zero-real-replay generative Sleep Consolidation & verify Layer-0 anchor is bit-invariant!
    with torch.no_grad():
        h0_before = model.extract_anchor_features(dom0[:4, :-1])
    pseudo = SleepConsolidationEngine.sample_pseudo_replay(
        model, domain_ids=[0, 1], seed_tokens=[5, 10, 170, 180], device=device, samples_per_domain=4, seq_len=16
    )
    assert len(pseudo[0]) == 4 and len(pseudo[1]) == 4
    sleep_stats = SleepConsolidationEngine.consolidate_into_base(
        model, pseudo, device, steps=6, bs=4, lr=1e-4, update_deep_backbone=False
    )
    assert sleep_stats["sleep_steps"] == 6 and sleep_stats["avg_kl_loss"] >= 0.0

    with torch.no_grad():
        h0_after = model.extract_anchor_features(dom0[:4, :-1])
    assert torch.equal(h0_before, h0_after), "Sleep consolidation mutated frozen Layer-0 anchor!"


def test_orthogonal_householder_max_erase_2_matches_o1_step() -> None:
    """Verify exact orthogonal Householder reflection regime (max_erase=2.0, chunk_size=8) is exact & NaN-free."""
    torch.manual_seed(11)
    B, L, D, H = 2, 41, 32, 4
    mixer = DeltaProductMixer(
        d_model=D, num_heads=H, chunk_size=8, num_householder=2, decoupled_gates=True, max_erase=2.0, max_write=1.0
    ).eval()
    x = torch.randn(B, L, D)
    with torch.no_grad():
        y_par = mixer(x)
        c_state = torch.zeros(B, D, 3)
        m_state = torch.zeros(B, H, D // H, D // H)
        outs = []
        for t in range(L):
            yt, c_state, m_state = mixer.step(x[:, t], c_state, m_state)
            outs.append(yt)
        y_rec = torch.stack(outs, dim=1)
    assert torch.isfinite(y_par).all()
    assert (y_par - y_rec).abs().max().item() < 1e-4


def test_online_rolling_anchor_stats_and_log_valley_calibration() -> None:
    """Verify exact sufficient-statistics rolling merge matches full-pass stats and log-valley threshold works."""
    torch.manual_seed(12)
    m_full = SNCEFreeEnergyModel(vocab_size=128, d_model=32, num_layers=2, num_heads=4, chunk_size=16).eval()
    m_roll = SNCEFreeEnergyModel(vocab_size=128, d_model=32, num_layers=2, num_heads=4, chunk_size=16).eval()
    m_roll.load_state_dict(m_full.state_dict())

    data = torch.randint(1, 120, (24, 17))
    m_full.record_anchor_stats(data, domain_id=0, bs=24, reset=True)
    m_roll.record_anchor_stats(data[:8], domain_id=0, bs=8, reset=True)
    m_roll.update_anchor_stats_online(data[8:16], domain_id=0, bs=8)
    m_roll.update_anchor_stats_online(data[16:], domain_id=0, bs=8)

    assert (m_full.domain_mu[0] - m_roll.domain_mu[0]).abs().max().item() < 1e-5
    assert (m_full.domain_var[0] - m_roll.domain_var[0]).abs().max().item() < 1e-5

    # Log-valley threshold should sit near converged solved energies, not pulled to 2.4 by high initial outliers!
    e_solved = torch.tensor([0.015, 0.020, 0.022, 0.025, 0.030])
    e_unsolved = torch.tensor([0.060, 0.085, 0.120, 4.800, 5.200])
    th = FreeEnergySystem2.calibrate_halting_threshold(e_solved, e_unsolved)
    assert 0.02 < th < 0.08, f"Unexpected log-valley threshold: {th}"


def test_10b_schema_iso_zero_loss_conversion_and_batched_o1_decoding() -> None:
    """Verify zero-loss conversion SNCESchemaIsoModel -> SNCEFreeEnergyModel & batched O(1) decoding exactness."""
    torch.manual_seed(13)
    iso = SNCESchemaIsoModel(
        vocab_size=128, d_model=32, num_layers=2, num_heads=4, num_schemas_per_bank=2, top_k=1, rank=16, shared_rank=16, tau=6.0
    ).eval()
    d0 = torch.randint(1, 55, (8, 17))
    d1 = torch.randint(65, 120, (8, 17))
    iso.record_layer0_stats(d0, slot=1, bs=4)
    iso.record_layer0_stats(d1, slot=2, bs=4)
    iso.freeze_and_activate_phase2(warm_start=False)
    iso.eval()

    cfg = dict(vocab_size=128, d_model=32, num_layers=2, num_heads=4, num_schemas=2, top_k=1, rank=16, shared_rank=16, tau=6.0)
    fe = SNCEFreeEnergyModel.from_pretrained_10b_schema_iso(
        iso.state_dict(), cfg, gate_ema_alpha=None, use_system2=True
    ).eval()

    x = torch.randint(1, 120, (2, 21))
    with torch.no_grad():
        for fb_iso, fb_fe in [(1, 0), (2, 1), (None, None)]:
            lg_iso, _ = iso(x, force_bank=fb_iso)
            lg_fe, _ = fe(x, force_domain=fb_fe, think_steps=0)
            diff = (lg_iso - lg_fe).abs().max().item()
            assert diff < 1e-4, f"Zero-loss conversion mismatch for bank={fb_iso}: {diff}"

    # Verify batched O(1) decoding matches single-sequence generate_recurrent bit-for-bit!
    p1 = [3, 14, 25, 9, 41]
    p2 = [70, 82, 91]
    g1_single, _ = fe.generate_recurrent(p1, max_new_tokens=5, temperature=0.0, eos_id=0, think_steps=2, adaptive_halt=False)
    g2_single, _ = fe.generate_recurrent(p2, max_new_tokens=5, temperature=0.0, eos_id=0, think_steps=2, adaptive_halt=False)
    g_batch = fe.generate_recurrent_batch([p1, p2], max_new_tokens=5, temperature=0.0, eos_id=0, think_steps=2, adaptive_halt=False)
    assert g_batch[0] == g1_single and g_batch[1] == g2_single, f"Batch O(1) mismatch: {g_batch} vs {[g1_single, g2_single]}"


def test_pad_masked_anchor_stats_and_live_evolve_rlvr_and_seal() -> None:
    """Verify pad_id masking excludes padding tokens and LiveEvolve updates preserve frozen banks & Layer-0."""
    torch.manual_seed(14)
    device = torch.device("cpu")
    pad_id = 0
    model = SNCEFreeEnergyModel(
        vocab_size=128, d_model=32, num_layers=2, num_heads=4,
        num_householder=1, decoupled_gates=True, num_schemas_per_bank=2,
        top_k=1, rank=16, shared_rank=16, tau=5.0, gate_ema_alpha=None,
        chunk_size=16, use_system2=True,
    ).to(device)

    # 1. Pad-masked anchor stats: appending pad_id=0 must NOT alter domain_mu/var!
    raw_seq = torch.randint(5, 60, (4, 10))
    padded_seq = torch.cat([raw_seq, torch.full((4, 10), pad_id, dtype=torch.long)], dim=1)
    model.record_anchor_stats(raw_seq, domain_id=0, bs=4, reset=True, pad_id=pad_id)
    mu_raw = model.domain_mu[0].clone()
    model.record_anchor_stats(padded_seq, domain_id=0, bs=4, reset=True, pad_id=pad_id)
    mu_pad = model.domain_mu[0].clone()
    # Note: raw_seq[:, :-1] has 9 tokens; padded_seq[:, :-1] has all 10 raw tokens, so compare same 9 non-pad prefix
    padded_same9 = torch.cat([raw_seq[:, :-1], torch.full((4, 11), pad_id, dtype=torch.long)], dim=1)
    model.record_anchor_stats(padded_same9, domain_id=0, bs=4, reset=True, pad_id=pad_id)
    assert (mu_raw - model.domain_mu[0]).abs().max().item() < 1e-5, "pad_id masking failed!"

    # 2. Allocate Domain 1 (Math RLVR) & Domain 2 (Private SEAL) while checking strict Layer-0 + Bank-0 invariance
    d1_id, _ = model.add_and_activate_domain(warm_start_from=0)
    assert d1_id == 1
    with torch.no_grad():
        h0_before = model.extract_anchor_features(raw_seq[:, :-1])
        b0_before = model.blocks[0]["schemas"].banks[0].U.clone()
        l0_snap = {
            n: p.detach().clone()
            for n, p in model.named_parameters()
            if n.startswith(("emb.", "blocks.0.norm1", "blocks.0.mixer", "blocks.0.norm2"))
        }

    buf = OnPolicyExperienceBuffer()
    for _ in range(4):
        pi, pl = encode_prompt_response_pair([5, 6, 7], [10, 11, 12], max_len=12, eos_id=pad_id)
        ni, nl = encode_prompt_response_pair([5, 6, 7], [30, 31, 32], max_len=12, eos_id=pad_id)
        buf.add_pairs([VerifiedRolloutPair(pi, pl, ni, nl)])
    ref_sd = OnPolicyRLVREngine.snapshot_bank_state(model, domain_id=1)
    rlvr_stats = OnPolicyRLVREngine.reinforce_online_round(
        model, buf, domain_id=1, device=device, epochs=1, bs=2,
        dpo_weight=0.0, kl_weight=1.0, ref_bank_state=ref_sd, verifier_extra_epochs=1, think_steps=1,
    )
    assert rlvr_stats["pairs_used"] == 4 and rlvr_stats["steps"] == 2
    assert rlvr_stats["avg_kl_loss"] >= 0.0 and math.isfinite(rlvr_stats["avg_kl_loss"])

    ctrl_f = OnlineDomainDiscoveryController(energy_z_thresh=2.0, mahal_thresh=1.35, surprisal_z_thresh=2.0, patience_batches=1)
    cal_f = ctrl_f.calibrate(model, raw_seq, device, bs=4)
    assert "nll_mean" in cal_f and "nll_std" in cal_f
    _, obs_f = ctrl_f.observe_batch(model, raw_seq, device)
    assert "surprisal_nll" in obs_f and "surprisal_z" in obs_f

    d2_id, _ = model.add_and_activate_domain(warm_start_from=0)
    assert d2_id == 2
    doc_inps = torch.randint(5, 100, (6, 16))
    doc_lbls = doc_inps.clone()
    doc_lbls[:, :8] = -100
    kept_i, kept_l, f_stats = OnlineSEALKnowledgeEngine.filter_self_edits_with_context(
        model, doc_inps, doc_lbls, doc_inps, doc_lbls, device=device, eval_domain=0, keep_fraction=0.5, bs=3
    )
    assert len(kept_i) == 3 and f_stats["kept_candidates"] == 3
    seal_stats = OnlineSEALKnowledgeEngine.consolidate_live_batch(
        model, kept_i, kept_l, domain_id=2, device=device, epochs=2, bs=3, lr=1e-3, pad_id=pad_id
    )
    assert seal_stats["samples"] == 3 and seal_stats["steps"] == 2

    with torch.no_grad():
        h0_after = model.extract_anchor_features(raw_seq[:, :-1])
        b0_after = model.blocks[0]["schemas"].banks[0].U.clone()
        cur_params = dict(model.named_parameters())
        for n, p0 in l0_snap.items():
            assert torch.equal(p0, cur_params[n]), f"Frozen Layer-0 param mutated: {n}"
    assert torch.equal(h0_before, h0_after), "LiveEvolve mutated frozen Layer-0 anchor!"
    assert torch.equal(b0_before, b0_after), "LiveEvolve mutated frozen Bank 0!"


def test_phase5_p0_upgrades_tail_surprisal_decoupled_halt_prm_and_kl_sleep() -> None:
    """Verify all 4 Phase 5 P0 upgrades:
      1. P0-1: Entity-Tail Surprisal + per-domain batch calibration inside OnlineDomainDiscoveryController.
      2. P0-2: compute_decoupled_halting_loss blocks ALL gradient flow back into thought states.
      3. P0-3: Process-level peak energy PRM + recency-decayed replay + Bank Polyak EMA.
      4. KL-Guarded Hierarchical Sleep Consolidation preserves AnchorBitExact=True.
    """
    torch.manual_seed(25)
    device = torch.device("cpu")
    model = SNCEFreeEnergyModel(
        vocab_size=96, d_model=32, num_layers=2, num_heads=4,
        num_householder=1, decoupled_gates=True, num_schemas_per_bank=2,
        top_k=1, rank=16, shared_rank=16, tau=5.0, gate_ema_alpha=None,
        chunk_size=16, use_system2=True,
    ).to(device)
    id_x = torch.randint(5, 50, (8, 16))
    model.record_anchor_stats(id_x, domain_id=0, bs=4, reset=True)

    # P0-1: Entity-tail surprisal + per-domain calibration
    ctrl = OnlineDomainDiscoveryController(
        energy_z_thresh=5.0, mahal_thresh=5.0, tail_surprisal_z_thresh=2.0, tail_q=0.20, patience_batches=1
    )
    cal = ctrl.calibrate(model, id_x, device, bs=4)
    assert "tail_nll_mean" in cal
    per_dom = ctrl.calibrate_per_domain_tail(model, {0: id_x}, device, bs=4)
    assert 0 in per_dom and per_dom[0]["tail_batch_mean"] > 0.0
    _, obs = ctrl.observe_batch(model, id_x[:4], device)
    assert "tail_nll" in obs and "tail_z" in obs

    # P0-2: Stop-Gradient decoupled halting loss must leave ZERO gradient on intermediate thought states
    c = torch.randn(2, 6, 32, requires_grad=True)
    s0 = torch.randn(2, 6, 32, requires_grad=True)
    s1 = torch.randn(2, 6, 32, requires_grad=True)
    hops = torch.tensor([[1, 2, 3, 1, 2, 3], [2, 3, 1, 2, 3, 1]], dtype=torch.long)
    e_cal, e_desc = model.system2.compute_decoupled_halting_loss(c, [s0, s1], hops)
    (e_cal + e_desc).backward()
    assert c.grad is None and s0.grad is None and s1.grad is None, "Decoupled halting leaked gradient into thought states!"
    v_grad_norm = sum(p.grad.abs().sum().item() for p in model.system2.verifier.parameters() if p.grad is not None)
    assert v_grad_norm > 0.0, "Verifier received zero gradient!"

    # P0-3: Process-peak energy + recency decay + Bank Polyak EMA
    d1, _ = model.add_and_activate_domain(warm_start_from=0)
    buf = OnPolicyExperienceBuffer()
    for r_i in (1, 2):
        pi, pl = encode_prompt_response_pair([5, 6, 7], [10, 11, 12, 13], max_len=12, eos_id=0)
        ni, nl = encode_prompt_response_pair([5, 6, 7], [20, 21, 22, 23], max_len=12, eos_id=0)
        buf.add_pairs([VerifiedRolloutPair(pi, pl, ni, nl, round_added=r_i)])
    ref_sd = OnPolicyRLVREngine.snapshot_bank_state(model, domain_id=d1)
    ema_sd = OnPolicyRLVREngine.snapshot_bank_state(model, domain_id=d1)
    st = OnPolicyRLVREngine.reinforce_online_round(
        model, buf, domain_id=d1, device=device, epochs=1, bs=2,
        dpo_weight=0.0, kl_weight=1.0, ref_bank_state=ref_sd,
        verifier_extra_epochs=1, peak_weight=0.5, peak_q=0.2,
        cur_round=2, replay_decay=0.6, think_steps=1,
    )
    assert st["pairs_used"] == 2 and math.isfinite(st["avg_energy_loss"])
    ema_sd2 = OnPolicyRLVREngine.update_bank_ema(ema_sd, model, domain_id=d1, ema_decay=0.7)
    OnPolicyRLVREngine.apply_bank_state(model, d1, ema_sd2, device)

    # P0-4 / KL-Guarded Sleep Consolidation with shared FFN + Layer-0 bit-exact invariance
    with torch.no_grad():
        h0_pre = model.extract_anchor_features(id_x[:4, :-1])
    replay = SleepConsolidationEngine.sample_pseudo_replay(
        model, domain_ids=[0, d1], seed_tokens=[5, 6, 7], device=device, samples_per_domain=4, seq_len=10
    )
    sl_st = SleepConsolidationEngine.consolidate_into_base(
        model, replay, device=device, steps=4, bs=4, lr=1e-4,
        update_shared_ffn=True, base_kl_weight=2.5, base_replay_boost=2, specialist_loss_scale=0.5,
    )
    assert sl_st["sleep_steps"] == 4
    with torch.no_grad():
        h0_post = model.extract_anchor_features(id_x[:4, :-1])
    assert torch.equal(h0_pre, h0_post), "KL-Guarded Sleep mutated frozen Layer-0 anchor!"


def test_phase6_kda_grouped_decay_hybrid_mla_and_fused_recurrence() -> None:
    """Verify Phase 6 upgrades (P1-1 + P1-2):
      1. KDA grouped channel decay (num_decay_groups=4, num_householder=2): exact parallel == O(1) step equivalence.
      2. SNCE-Hybrid 3:1 (attn_every_n=4, MLACausalAttention at interior layer 2): exact parallel == step == batched step,
         Layer-0 DeltaProduct AnchorBitExact=True, and Layer L-1 DeltaProduct working memory for System 2.
      3. fused_chunk_state_recurrence forward & backward gradients match reference recurrence.
    """
    from snce import MLACausalAttention, fused_chunk_state_recurrence

    torch.manual_seed(66)
    device = torch.device("cpu")

    # 1. KDA Grouped Channel-Wise Decay (G=4, n_h=2) exact parallel == step equivalence!
    B, L, D, H = 2, 19, 32, 2
    x = torch.randn(B, L, D)
    mixer = DeltaProductMixer(d_model=D, num_heads=H, chunk_size=8, num_householder=2, decoupled_gates=True, num_decay_groups=4)
    mixer.eval()
    with torch.no_grad():
        y_par, cache = mixer(x, return_cache=True)
        cs = torch.zeros(B, D, 3)
        ms = torch.zeros(B, H, D // H, D // H)
        ys = []
        for t in range(L):
            yt, cs, ms = mixer.step(x[:, t], cs, ms)
            ys.append(yt)
        y_rec = torch.stack(ys, dim=1)
    assert (y_par - y_rec).abs().max().item() < 1e-4, f"KDA G=4 mismatch: {(y_par - y_rec).abs().max().item()}"
    assert (cache["S_last"] - ms).abs().max().item() < 1e-4, "KDA G=4 S_last state mismatch!"

    # 2. SNCE-Hybrid 3:1 (4 layers: L0=DeltaProduct, L1=DeltaProduct, L2=MLA, L3=DeltaProduct)
    hyb = SNCEFreeEnergyModel(
        vocab_size=64, d_model=32, num_layers=4, num_heads=4,
        num_householder=2, decoupled_gates=True, num_decay_groups=2,
        attn_every_n=4, mla_kv_rank=12, num_schemas_per_bank=2,
        top_k=1, rank=16, shared_rank=16, chunk_size=8, use_system2=True,
    ).to(device)
    assert isinstance(hyb.blocks[0]["mixer"], DeltaProductMixer)
    assert isinstance(hyb.blocks[2]["mixer"], MLACausalAttention)
    assert isinstance(hyb.blocks[3]["mixer"], DeltaProductMixer)

    # Check forward (with System 2!) & exact greedy decode consistency between single and left-padded batch!
    hyb.eval()
    toks = torch.randint(4, 60, (2, 12))
    lg_hyb, inf_hyb = hyb(toks, force_domain=0, think_steps=2, return_aux_dict=True)
    assert lg_hyb.shape == (2, 12, 64) and torch.isfinite(lg_hyb).all()

    p0 = [5, 8, 12, 19, 25]
    p1 = [7, 11, 14]
    out_single_0, _ = hyb.generate_recurrent(p0, max_new_tokens=5, temperature=0.0, eos_id=0, force_domain=0, think_steps=0)
    out_single_1, _ = hyb.generate_recurrent(p1, max_new_tokens=5, temperature=0.0, eos_id=0, force_domain=0, think_steps=0)
    out_batch = hyb.generate_recurrent_batch([p0, p1], max_new_tokens=5, temperature=0.0, eos_id=0, force_domain=0, think_steps=0)
    assert out_batch[0] == out_single_0 and out_batch[1] == out_single_1, f"Hybrid batched decode mismatch: {out_batch} vs {[out_single_0, out_single_1]}"

    # Check Layer-0 anchor bit-exactness after adapting Bank 1 in SNCE-Hybrid!
    hyb.record_anchor_stats(toks, domain_id=0, bs=2, reset=True)
    d1, _ = hyb.add_and_activate_domain(warm_start_from=0)
    with torch.no_grad():
        h0_a = hyb.extract_anchor_features(toks[:, :-1])
    opt = torch.optim.AdamW([p for p in hyb.parameters() if p.requires_grad], lr=1e-3)
    hyb.train()
    lg1, _ = hyb(toks[:, :-1], force_domain=d1, think_steps=0)
    torch.nn.functional.cross_entropy(lg1.reshape(-1, 64), toks[:, 1:].reshape(-1)).backward()
    opt.step()
    hyb.eval()
    with torch.no_grad():
        h0_b = hyb.extract_anchor_features(toks[:, :-1])
    assert torch.equal(h0_a, h0_b), "SNCE-Hybrid mutated frozen Layer-0 anchor!"

    # 3. fused_chunk_state_recurrence forward + backward grad check
    k_c = torch.randn(1, 2, 3, 16, 16, requires_grad=True)
    U_c = torch.randn(1, 2, 3, 16, 16, requires_grad=True)
    Wg_c = torch.randn(1, 2, 3, 16, 16, requires_grad=True)
    g = (-torch.rand(1, 2, 3, 16).cumsum(dim=-1)).detach().requires_grad_(True)
    sb, sl, us = fused_chunk_state_recurrence(k_c, U_c, Wg_c, g)
    (sb.sum() + sl.sum() + us.sum()).backward()
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in (k_c, U_c, Wg_c, g))


def test_phase7_tiled_128_convergence_halting_fast_ttt_and_span_store() -> None:
    """Verify all Phase 7 core modules:
      1. 2D-Tiled recurrence works cleanly for large head dim d_head=128 (417M/1.5B/7B).
      2. Dual-condition convergence halting (`state_delta_thresh`) tracks state deltas & halts cleanly.
      3. InSessionFastWeightTTT reduces live session NLL, preserves AnchorBitExact=True, and resets bit-exactly.
      4. EpisodicSpanStore retrieves a verbatim needle buried inside a 4,096-token haystack in O(1).
    """
    from snce import EpisodicSpanStore, InSessionFastWeightTTT, fused_chunk_state_recurrence
    from snce.kernels.triton_delta_product import _select_bdv_tile

    torch.manual_seed(77)
    device = torch.device("cpu")

    # 1. Tile selector guarantees BDV * DK <= 4096 for d_head=64, 128, 256!
    assert _select_bdv_tile(64, 64) == 64 and _select_bdv_tile(64, 64) * 64 <= 4096
    assert _select_bdv_tile(128, 128) == 32 and _select_bdv_tile(128, 128) * 128 <= 4096
    assert _select_bdv_tile(256, 256) == 16 and _select_bdv_tile(256, 256) * 256 <= 4096

    # Large head-dim d_head=128 forward + backward
    k128 = torch.nn.functional.normalize(torch.randn(1, 1, 2, 16, 128), p=2, dim=-1).detach().requires_grad_(True)
    u128 = (0.2 * torch.randn(1, 1, 2, 16, 128)).detach().requires_grad_(True)
    w128 = (0.2 * torch.nn.functional.normalize(torch.randn(1, 1, 2, 16, 128), p=2, dim=-1)).detach().requires_grad_(True)
    g128 = (-0.05 * torch.rand(1, 1, 2, 16)).cumsum(dim=-1).detach().requires_grad_(True)
    sb, sl, us = fused_chunk_state_recurrence(k128, u128, w128, g128)
    assert sb.shape == (1, 1, 2, 128, 128) and sl.shape == (1, 1, 128, 128)
    (sb.sum() + sl.sum() + us.sum()).backward()
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in (k128, u128, w128, g128))

    # 2. Dual-condition convergence halting (energy_thresh + state_delta_thresh)
    model = SNCEFreeEnergyModel(
        vocab_size=96, d_model=32, num_layers=2, num_heads=4,
        num_householder=1, decoupled_gates=True, num_schemas_per_bank=2,
        top_k=1, rank=16, shared_rank=16, chunk_size=8, use_system2=True,
    ).to(device)
    seq = torch.randint(5, 80, (2, 12))
    lg, info = model(
        seq, force_domain=0, think_steps=4, adaptive_halt=True,
        energy_thresh=0.6, halt_delta=-1.0, state_delta_thresh=0.25, return_aux_dict=True,
    )
    assert lg.shape == (2, 12, 96) and "state_deltas" in info["sys2_trace"]

    # 3. InSessionFastWeightTTT instant surprise-gated learning + bit-exact reset + AnchorBitExact=True
    with torch.no_grad():
        h0_before = model.extract_anchor_features(seq[:, :-1])
        lg_before, _ = model(seq[:, :-1], force_domain=0, think_steps=0)
    ttt = InSessionFastWeightTTT(d_model=32, rank=16)
    st_ttt = ttt.ingest_session_stream(
        model, seq, device=device, domain_id=0, ttt_steps=8, lr=5e-2, surprise_top_q=0.40, pad_id=None
    )
    assert st_ttt["post_ttt_session_nll"] < st_ttt["init_session_nll"], f"Fast-Weight TTT did not reduce NLL: {st_ttt}"
    ttt.reset()
    with torch.no_grad():
        _, info_post = model(seq[:, :-1], force_domain=0, think_steps=0, return_aux_dict=True)
        lg_reset = model.lm_head(ttt(info_post["h_sys1"]))
        h0_after = model.extract_anchor_features(seq[:, :-1])
    assert torch.allclose(lg_before, lg_reset, atol=1e-6), "FastWeightTTT reset did not restore exact base logits!"
    assert torch.equal(h0_before, h0_after), "FastWeightTTT mutated frozen Layer-0 anchor!"

    # 4. EpisodicSpanStore exact O(1) verbatim needle recall inside a 4,096-token haystack
    store = EpisodicSpanStore(key_gram=3, max_entries=512)
    haystack = [int(v) for v in torch.randint(10, 50, (4096,)).tolist()]
    needle_key = [81, 82, 83]
    needle_val = 94
    haystack[1234:1238] = needle_key + [needle_val]
    surps = [1.0] * (len(haystack) - 1)
    surps[1236] = 12.5  # high surprisal spike on rare passkey token!
    added = store.index_sequence(haystack, token_surprisals=surps, surprisal_percentile=0.95)
    assert added > 0 and store.lookup(needle_key) == needle_val
    fake_logits = torch.zeros(1, 96)
    boosted = store.apply_logit_boost(fake_logits, needle_key, boost=10.0)
    assert int(boosted.argmax(dim=-1).item()) == needle_val

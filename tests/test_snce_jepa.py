"""Comprehensive unit tests for SNCE-JEPA upgrades and bug fixes."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from snce import (
    ChunkJEPAPredictor,
    DualViewJEPALoss,
    MatrixFHRRMixer,
    SIGRegLoss,
    SNCEJEPAModel,
    SNCEMatrixModel,
    SNCESchemaIsoModel,
    causal_running_stats,
    measure_representation_geometry,
)


def test_matrix_mixer_gate_biases_preserved_after_init() -> None:
    """Verify _init_weights no longer zeroes out calibrated Matrix-FHRR alpha/beta biases."""
    m1 = SNCEMatrixModel(vocab_size=128, d_model=32, num_layers=2, num_heads=4, num_schemas=4, rank=16, shared_rank=16)
    m2 = SNCESchemaIsoModel(vocab_size=128, d_model=32, num_layers=2, num_heads=4, num_schemas_per_bank=2, rank=16, shared_rank=16)
    m3 = SNCEJEPAModel(vocab_size=128, d_model=32, num_layers=2, num_heads=4, num_schemas_per_bank=2, rank=16, shared_rank=16)

    for model in (m1, m2, m3):
        for mod in model.modules():
            if isinstance(mod, MatrixFHRRMixer):
                assert torch.allclose(mod.to_alpha.bias, torch.full_like(mod.to_alpha.bias, 3.5))
                assert torch.allclose(mod.to_beta.bias, torch.full_like(mod.to_beta.bias, -0.5))


def test_sigreg_distinguishes_collapse_and_improves_isotropy() -> None:
    """Verify SIGRegLoss is near-zero for N(0, I), huge for collapsed/correlated tensors, and decorrelates via SGD."""
    torch.manual_seed(0)
    sigreg = SIGRegLoss(num_slices=64, num_knots=17, t_max=3.0)

    z_iso = torch.randn(1024, 32)
    z_const = torch.ones(1024, 32) * 0.5
    base = torch.randn(1024, 1)
    z_corr = base.repeat(1, 32) + 0.05 * torch.randn(1024, 32)

    l_iso = sigreg(z_iso).item()
    l_const = sigreg(z_const).item()
    l_corr = sigreg(z_corr).item()

    assert l_iso < 0.02, f"Expected tiny SIGReg loss for N(0, I), got {l_iso}"
    assert l_const > l_iso * 20.0, f"SIGReg failed to penalize constant collapse: {l_const} vs {l_iso}"
    assert l_corr > l_iso * 10.0, f"SIGReg failed to penalize correlated features: {l_corr} vs {l_iso}"

    # Verify gradient optimization decorrelates a heavily correlated linear map
    x = torch.randn(512, 16)
    W = torch.nn.Parameter(torch.ones(16, 16) * 0.25 + 0.05 * torch.randn(16, 16))
    g_before = measure_representation_geometry(x @ W)
    opt = torch.optim.Adam([W], lr=0.08)
    for _ in range(80):
        opt.zero_grad()
        loss = sigreg(x @ W)
        loss.backward()
        opt.step()
    g_after = measure_representation_geometry(x @ W)
    assert g_after["off_diag_cov_rms"] < g_before["off_diag_cov_rms"] * 0.35
    assert g_after["effective_rank"] > g_before["effective_rank"] * 1.5


def test_k2_mahalanobis_matches_closed_form_fisher_exactly() -> None:
    """Verify K=2 SNCEJEPAModel multi-domain discriminant is mathematically identical to SchemaIso v3."""
    torch.manual_seed(7)
    d = 32
    iso = SNCESchemaIsoModel(vocab_size=128, d_model=d, num_layers=2, num_heads=4, num_schemas_per_bank=2, top_k=1, rank=16, shared_rank=16, tau=5.0).eval()
    jepa = SNCEJEPAModel(vocab_size=128, d_model=d, num_layers=2, num_heads=4, num_schemas_per_bank=2, top_k=1, rank=16, shared_rank=16, tau=5.0, anchor_layers=1).eval()

    # Copy identical stats into both models
    mu1, var1 = torch.randn(d) * 0.3 - 0.5, torch.rand(d) + 0.5
    mu2, var2 = torch.randn(d) * 0.3 + 0.5, torch.rand(d) + 0.5
    iso.mu1.copy_(mu1); iso.var1.copy_(var1)
    iso.mu2.copy_(mu2); iso.var2.copy_(var2)
    iso.freeze_and_activate_phase2()

    jepa.domain_mu[0].copy_(mu1); jepa.domain_var[0].copy_(var1)
    jepa.domain_mu[1].copy_(mu2); jepa.domain_var[1].copy_(var2)
    jepa.num_registered_domains.fill_(2)
    jepa._rebuild_discriminant()

    h = torch.randn(4, 24, d)
    g2_iso = iso.compute_invariant_gate(h)
    gp_jepa = jepa.compute_domain_gates(h)
    max_diff = (g2_iso - gp_jepa[..., 1]).abs().max().item()
    assert max_diff < 1e-5, f"K=2 discriminant mismatch vs SchemaIso v3: {max_diff}"


def test_causal_ema_matches_step_and_flips_midstream() -> None:
    """Verify parallel causal EMA matches step-by-step recurrence and flips quickly on mid-stream shift."""
    torch.manual_seed(3)
    B, L, D = 2, 600, 16
    alpha = 0.08
    h = torch.randn(B, L, D)

    # Parallel vs exact step-by-step Adaptive Causal EMA recurrence (tests L > 512 chunked path too!)
    par = causal_running_stats(h, ema_alpha=alpha)
    rec = torch.zeros_like(h)
    state = h[:, 0, :]
    rec[:, 0, :] = state
    for t in range(1, L):
        lam = max(1.0 / (t + 1), alpha)
        state = (1.0 - lam) * state + lam * h[:, t, :]
        rec[:, t, :] = state
    assert (par - rec).abs().max().item() < 1e-5

    # Mid-stream domain switch: 200 tokens of Domain 0 (-1), then 60 tokens of Domain 1 (+1)
    d_dom0 = torch.full((1, 200, D), -1.0) + 0.1 * torch.randn(1, 200, D)
    d_dom1 = torch.full((1, 60, D), +1.0) + 0.1 * torch.randn(1, 60, D)
    mixed = torch.cat([d_dom0, d_dom1], dim=1)

    global_mean = causal_running_stats(mixed, ema_alpha=None)
    ema_mean = causal_running_stats(mixed, ema_alpha=0.08)

    # At the end of the 60-token Domain-1 suffix:
    # Global prefix mean is still strongly negative (< -0.4), whereas EMA has flipped cleanly positive (> +0.8)!
    assert global_mean[0, -1].mean().item() < -0.4
    assert ema_mean[0, -1].mean().item() > 0.8


def test_multidomain_k4_isolation_anchor_invariance_and_sparse_routing() -> None:
    """Verify K=4 expansion strictly freezes anchor & prior banks and separates all 4 synthetic domains."""
    torch.manual_seed(42)
    model = SNCEJEPAModel(
        vocab_size=512, d_model=32, num_layers=3, num_heads=4,
        num_schemas_per_bank=2, top_k=1, rank=16, shared_rank=16,
        tau=6.0, anchor_layers=2, max_domains=8, sparse_top_m=2,
        gate_ema_alpha=0.1, chunk_size=16, use_chunk_jepa=True, use_dual_view_jepa=True,
    )

    domains = [
        torch.randint(1 + k * 80, 35 + k * 80, (16, 49))
        for k in range(4)
    ]

    # Register domain 0, then sequentially add domains 1..3
    model.record_anchor_stats(domains[0], domain_id=0, bs=8)
    for k in range(1, 4):
        new_id, trainable = model.add_and_activate_domain(warm_start_from=0)
        assert new_id == k and trainable > 0
        model.record_anchor_stats(domains[k], domain_id=k, bs=8)

        # Verify anchor layers (< anchor_idx) and prior banks (0..k-1) are strictly frozen
        for name, p in model.named_parameters():
            expected_trainable = (
                (f".banks.{k}." in name and not name.startswith("blocks.0."))
                or name.startswith("dual_view_jepa.")
            )
            assert p.requires_grad == expected_trainable, f"Grad leak on {name}: {p.requires_grad}"

    # Verify anchor features remain bit-identical after mutating Domain-3 bank
    model.eval()
    with torch.no_grad():
        h_before = model.extract_anchor_features(domains[0][:, :-1])
        for li in range(model.anchor_idx, model.num_layers):
            model.blocks[li]["schemas"].banks[3].U.add_(0.7)
        h_after = model.extract_anchor_features(domains[0][:, :-1])
    assert torch.equal(h_before, h_after), "Anchor features drifted after later-domain mutation!"

    # Verify all 4 domains route predominantly to their own bank without task IDs
    for k in range(4):
        with torch.no_grad():
            logits, info = model(domains[k][:, :-1], force_domain=None, return_aux_dict=True, compute_jepa=True)
        gp = info["gate_probs"]  # (B, L, 4)
        pred_dom = gp[:, -1, :].argmax(dim=-1)
        acc = (pred_dom == k).float().mean().item()
        assert acc >= 0.85, f"Domain {k} routing accuracy too low: {acc}"
        assert info["sigreg_loss"].item() > 0.0
        assert info["chunk_jepa_loss"].item() > 0.0
        assert logits.shape == (16, 48, 512)

    # Verify DualViewJEPALoss and online surprise API
    dv_loss = model.dual_view_jepa(torch.randn(8, 32), torch.randn(8, 32))
    assert torch.isfinite(dv_loss) and dv_loss.item() > 0.0
    surprise = model.compute_latent_surprise(domains[0][:, :-1])
    assert surprise.shape == (16,) and torch.isfinite(surprise).all()


def test_snce_jepa_parallel_matches_recurrent_generation() -> None:
    """Verify SNCEJEPAModel greedy recurrent generation matches parallel forward logits step-for-step."""
    torch.manual_seed(11)
    model = SNCEJEPAModel(
        vocab_size=128, d_model=32, num_layers=3, num_heads=4,
        num_schemas_per_bank=2, top_k=1, rank=16, shared_rank=16,
        tau=5.0, anchor_layers=2, sparse_top_m=2, gate_ema_alpha=0.15,
        chunk_size=16,
    ).eval()

    d0 = torch.randint(1, 60, (8, 17))
    d1 = torch.randint(65, 120, (8, 17))
    model.record_anchor_stats(d0, domain_id=0, bs=4)
    model.add_and_activate_domain(warm_start_from=None)
    model.record_anchor_stats(d1, domain_id=1, bs=4)
    model.eval()

    prompt = [5, 12, 23, 34, 45, 18]
    gen_ids, probs = model.generate_recurrent(prompt, max_new_tokens=6, temperature=0.0, eos_id=0)
    assert len(probs) == 2 and abs(sum(probs) - 1.0) < 1e-2

    # Check exact token-by-token agreement with parallel forward
    seq = list(prompt)
    for tok in gen_ids:
        with torch.no_grad():
            logits, _ = model(torch.tensor([seq], dtype=torch.long), force_domain=None)
        expected = int(logits[0, -1].argmax().item())
        assert tok == expected, f"Recurrent token {tok} != parallel greedy token {expected}"
        seq.append(tok)

"""Unit tests verifying Matrix-FHRR parallel/recurrent equivalence and Layer-0 Fisher invariance."""

from __future__ import annotations

import torch

from snce import MatrixFHRRMixer, SNCEMatrixModel, SNCESchemaIsoModel


def test_chunked_wy_matches_recurrent_step() -> None:
    """Verify chunked WY parallel forward is numerically equivalent to O(1) step-by-step decoding."""
    torch.manual_seed(0)
    B, L, D, H = 2, 40, 32, 4
    mixer = MatrixFHRRMixer(d_model=D, num_heads=H, chunk_size=16).eval()
    x = torch.randn(B, L, D)

    with torch.no_grad():
        y_par = mixer(x)
        conv_state = torch.zeros(B, D, 3)
        mem_state = torch.zeros(B, H, D // H, D // H)
        outs = []
        for t in range(L):
            yt, conv_state, mem_state = mixer.step(x[:, t], conv_state, mem_state)
            outs.append(yt)
        y_rec = torch.stack(outs, dim=1)

    max_diff = (y_par - y_rec).abs().max().item()
    assert max_diff < 1e-4, f"Parallel vs recurrent mismatch: {max_diff}"


def test_o1_recurrent_generation() -> None:
    """Verify zero-KV-cache autoregressive generation runs end-to-end."""
    torch.manual_seed(1)
    model = SNCEMatrixModel(
        vocab_size=128, d_model=32, num_layers=2, num_heads=4,
        num_schemas=4, top_k=2, rank=16, shared_rank=16,
    ).eval()
    gen = model.generate_recurrent([1, 5, 9], max_new_tokens=8, temperature=0.0, eos_id=0)
    assert isinstance(gen, list)
    assert len(gen) <= 8


def test_layer0_fisher_invariance_and_isolation() -> None:
    """Verify Frozen Layer-0 Fisher gate is strictly invariant to Bank-2 updates and isolates gradients."""
    torch.manual_seed(2)
    model = SNCESchemaIsoModel(
        vocab_size=256, d_model=32, num_layers=2, num_heads=4,
        num_schemas_per_bank=2, top_k=1, rank=16, shared_rank=16, tau=6.0,
    )
    # Two distinct synthetic token-range domains
    d1 = torch.randint(1, 100, (16, 17))
    d2 = torch.randint(150, 250, (16, 17))

    model.record_layer0_stats(d1, slot=1, bs=8)
    model.record_layer0_stats(d2, slot=2, bs=8)
    trainable = model.freeze_and_activate_phase2()
    assert trainable > 0

    # Verify only Bank-2 parameters require grad
    for name, p in model.named_parameters():
        is_bank2 = any(k in name for k in (".router2.", ".U2", ".V2"))
        assert p.requires_grad == is_bank2, f"Unexpected requires_grad on {name}: {p.requires_grad}"

    # Measure Layer-0 gate before Bank-2 training
    model.eval()
    with torch.no_grad():
        h0_d1 = model.blocks[0]["norm2"](model.emb(d1[:, :-1]) + model.blocks[0]["mixer"](model.blocks[0]["norm1"](model.emb(d1[:, :-1]))))
        h0_d2 = model.blocks[0]["norm2"](model.emb(d2[:, :-1]) + model.blocks[0]["mixer"](model.blocks[0]["norm1"](model.emb(d2[:, :-1]))))
        g1_before = model.compute_invariant_gate(h0_d1)
        g2_before = model.compute_invariant_gate(h0_d2)

    # Mutate Bank-2 weights (simulating Phase-2 continual adaptation)
    with torch.no_grad():
        for blk in model.blocks:
            blk["schemas"].U2.add_(0.5)
            blk["schemas"].V2.add_(-0.5)

    # Verify Layer-0 gate is strictly bit-identical after Bank-2 mutation
    with torch.no_grad():
        h0_d1_after = model.blocks[0]["norm2"](model.emb(d1[:, :-1]) + model.blocks[0]["mixer"](model.blocks[0]["norm1"](model.emb(d1[:, :-1]))))
        g1_after = model.compute_invariant_gate(h0_d1_after)
    assert torch.equal(g1_before, g1_after), "Layer-0 Fisher gate drifted after Bank-2 update!"

    # Verify domain separation (d1 routes to Bank 1, d2 routes to Bank 2)
    assert g1_before.mean().item() < 0.25
    assert g2_before.mean().item() > 0.75

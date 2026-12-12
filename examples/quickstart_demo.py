"""Minimal runnable demo for SNCE-ZeroAttention (runs on CPU or GPU in seconds).

Demonstrates:
  1. Bit-exact equivalence between Chunkwise WY parallel scan and O(1) zero-KV-cache step decoding.
  2. Task-ID-free, zero-replay domain routing via Frozen Layer-0 Invariant Fisher Schema Isolation.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from snce import MatrixFHRRMixer, SNCEMatrixModel, SNCESchemaIsoModel


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running SNCE-ZeroAttention quickstart demo on {device}...\n")

    # 1. Verify Parallel Chunkwise WY == O(1) Recurrent Step
    torch.manual_seed(42)
    mixer = MatrixFHRRMixer(d_model=64, num_heads=4, chunk_size=16).to(device).eval()
    x = torch.randn(1, 32, 64, device=device)
    with torch.no_grad():
        y_par = mixer(x)
        c_state = torch.zeros(1, 64, 3, device=device)
        m_state = torch.zeros(1, 4, 16, 16, device=device)
        steps = []
        for t in range(32):
            yt, c_state, m_state = mixer.step(x[:, t], c_state, m_state)
            steps.append(yt)
        y_rec = torch.stack(steps, dim=1)
    print(f"[1/3] Matrix-FHRR Parallel vs O(1) Step max abs diff: {(y_par - y_rec).abs().max().item():.2e}")

    # 2. O(1) Zero-KV-Cache Autoregressive Generation
    lm = SNCEMatrixModel(
        vocab_size=256, d_model=64, num_layers=2, num_heads=4,
        num_schemas=4, top_k=2, rank=32, shared_rank=32,
    ).to(device).eval()
    gen_ids = lm.generate_recurrent([10, 20, 30], max_new_tokens=12, temperature=0.8)
    print(f"[2/3] O(1) Zero-KV-Cache generated token IDs ({len(gen_ids)} tokens): {gen_ids}")

    # 3. Zero-Replay Layer-0 Invariant Fisher Schema Isolation
    iso = SNCESchemaIsoModel(
        vocab_size=256, d_model=64, num_layers=2, num_heads=4,
        num_schemas_per_bank=2, top_k=1, rank=32, shared_rank=32, tau=6.0,
    ).to(device)
    domain_a = torch.randint(1, 100, (32, 25), device=device)
    domain_b = torch.randint(150, 250, (32, 25), device=device)

    iso.record_layer0_stats(domain_a, slot=1, bs=16)
    iso.record_layer0_stats(domain_b, slot=2, bs=16)
    trainable = iso.freeze_and_activate_phase2()

    # Run 5 quick adaptation steps on Domain B (Bank 2 only, zero replay)
    opt = torch.optim.AdamW([p for p in iso.parameters() if p.requires_grad], lr=2e-3)
    iso.train()
    for _ in range(5):
        opt.zero_grad(set_to_none=True)
        logits, _ = iso(domain_b[:, :-1], force_bank=2)
        loss = F.cross_entropy(logits.reshape(-1, 256), domain_b[:, 1:].reshape(-1))
        loss.backward()
        opt.step()

    # Task-ID-free causal routing check on unseen samples
    iso.eval()
    with torch.no_grad():
        blk0 = iso.blocks[0]
        test_a = torch.randint(1, 100, (8, 24), device=device)
        test_b = torch.randint(150, 250, (8, 24), device=device)
        ha = blk0["norm2"](iso.emb(test_a) + blk0["mixer"](blk0["norm1"](iso.emb(test_a))))
        hb = blk0["norm2"](iso.emb(test_b) + blk0["mixer"](blk0["norm1"](iso.emb(test_b))))
        ga = iso.compute_invariant_gate(ha).mean().item()
        gb = iso.compute_invariant_gate(hb).mean().item()
    print(f"[3/3] Layer-0 Fisher Gate ({trainable:,} trainable Bank-2 params): "
          f"Domain A -> Bank1 {(1 - ga) * 100:.1f}% | Domain B -> Bank2 {gb * 100:.1f}%")


if __name__ == "__main__":
    main()

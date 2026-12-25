"""Unit tests for SNCE-ZeroAttn-1.7B-Distill (Qwen3-compatible 100% Zero-Attention engine)."""

import torch

from snce import (
    EpisodicSpanStore,
    InSessionFastWeightTTT,
    Qwen3DeltaProductMixer,
    SNCEQwen3Config,
    SNCEQwen3ZeroAttnModel,
)


def test_qwen3_zero_attn_parallel_matches_recurrent_step() -> None:
    """Verify exact numerical equivalence between Chunkwise WY parallel scan and O(1) step()."""
    torch.manual_seed(17)
    cfg = SNCEQwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=3,
        num_attention_heads=4,
        head_dim=16,
        conv_kernel_size=4,
        chunk_size=8,
        gate_rank=16,
        domain_adapter_rank=16,
        use_triton=False,
    )
    model = SNCEQwen3ZeroAttnModel(cfg).eval()
    # Non-multiple of chunk_size=8 (L=21) tests trailing padding + conv buffer handoff!
    seq = torch.randint(0, 128, (2, 21))

    with torch.no_grad():
        logits_par, _ = model(seq, force_domain=0)

        # Prefill first 13 tokens, then step token-by-token for the remaining 8 tokens!
        lg_pre, info = model(seq[:, :13], force_domain=0, return_aux_dict=True, return_states=True)
        states = info["states"]
        step_logits = [lg_pre]
        for t in range(13, 21):
            h_t = model.embed_tokens(seq[:, t])
            for li, blk in enumerate(model.layers):
                h_t, states[li] = blk.step(h_t, states[li], force_domain=0)
            step_logits.append(model.lm_head(model.norm(h_t)).unsqueeze(1))
        logits_rec = torch.cat(step_logits, dim=1)

    max_diff = (logits_par - logits_rec).abs().max().item()
    assert max_diff < 1e-4, f"Parallel vs O(1) recurrent mismatch: {max_diff}"


def test_qwen3_transplant_zero_forgetting_and_fast_memory() -> None:
    """Verify Qwen3 GQA 8->16 warm-start, AnchorBitExact=True, isolated Bank 1, TTT & SpanStore."""
    torch.manual_seed(29)
    qcfg = {
        "vocab_size": 128,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 3,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": True,
    }
    # Construct synthetic Qwen3 state dict with GQA (2 KV heads -> 4 Q heads)
    sd = {
        "model.embed_tokens.weight": torch.randn(128, 64) * 0.02,
        "model.norm.weight": torch.ones(64),
    }
    for i in range(3):
        p = f"model.layers.{i}."
        sd[f"{p}input_layernorm.weight"] = torch.ones(64)
        sd[f"{p}post_attention_layernorm.weight"] = torch.ones(64)
        sd[f"{p}mlp.gate_proj.weight"] = torch.randn(128, 64) * 0.02
        sd[f"{p}mlp.up_proj.weight"] = torch.randn(128, 64) * 0.02
        sd[f"{p}mlp.down_proj.weight"] = torch.randn(64, 128) * 0.02
        sd[f"{p}self_attn.q_proj.weight"] = torch.randn(64, 64) * 0.02
        sd[f"{p}self_attn.k_proj.weight"] = torch.randn(32, 64) * 0.02
        sd[f"{p}self_attn.v_proj.weight"] = torch.randn(32, 64) * 0.02
        sd[f"{p}self_attn.o_proj.weight"] = torch.randn(64, 64) * 0.02
        sd[f"{p}self_attn.q_norm.weight"] = torch.ones(16)
        sd[f"{p}self_attn.k_norm.weight"] = torch.ones(16)

    model = SNCEQwen3ZeroAttnModel.from_qwen3_state_dict(
        qcfg, sd, chunk_size=8, gate_rank=16, domain_adapter_rank=16, use_triton=False
    )
    assert torch.equal(model.embed_tokens.weight, sd["model.embed_tokens.weight"])
    assert torch.equal(model.layers[1].mlp.gate_proj.weight, sd["model.layers.1.mlp.gate_proj.weight"])

    # Record base anchor & logits before activating continual Domain 1
    x0 = torch.randint(5, 60, (2, 16))
    x1 = torch.randint(65, 120, (2, 16))
    model.record_anchor_stats(0, [x0], torch.device("cpu"))
    with torch.no_grad():
        h0_before = model.extract_anchor_features(x0)
        lg0_before, _ = model(x0, force_domain=0)

    # Activate isolated Domain 1 and take gradient steps ONLY on Domain 1 adapters
    d1_params = model.activate_continual_domain(1)
    assert len(d1_params) > 0
    opt = torch.optim.AdamW(d1_params, lr=1e-2)
    for _ in range(3):
        opt.zero_grad()
        lg1, _ = model(x1[:, :-1], force_domain=1)
        loss = torch.nn.functional.cross_entropy(lg1.reshape(-1, 128), x1[:, 1:].reshape(-1))
        loss.backward()
        opt.step()
    model.record_anchor_stats(1, [x1], torch.device("cpu"))

    # Verify AnchorBitExact=True & 0.00 drift on Domain 0!
    with torch.no_grad():
        h0_after = model.extract_anchor_features(x0)
        lg0_after, _ = model(x0, force_domain=0)
    assert torch.equal(h0_before, h0_after), "Frozen Layer-0 anchor drifted!"
    assert torch.allclose(lg0_before, lg0_after, atol=1e-6), "Domain 0 drifted after Domain 1 learning!"

    # Verify InSessionFastWeightTTT + EpisodicSpanStore + O(1) generate_recurrent work seamlessly!
    ttt = InSessionFastWeightTTT(d_model=64, rank=16)
    st = ttt.ingest_session_stream(model, x1, torch.device("cpu"), domain_id=0, ttt_steps=5, lr=5e-2, pad_id=None)
    assert st["post_ttt_session_nll"] < st["init_session_nll"]
    ttt.reset()

    store = EpisodicSpanStore(key_gram=3, max_entries=64)
    gen = model.generate_recurrent(
        x0[0].tolist(), max_new_tokens=6, temperature=0.0, force_domain=None, fast_ttt=ttt, span_store=store
    )
    assert len(gen) == 6

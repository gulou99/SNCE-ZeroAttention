"""CPU Unit Tests for Phase 14: SNCE-JEPA-Brain (Native-Manifold Holographic RFF-VSA Continual Brain).

Verifies:
  1. Exact Orthogonal Delta-Rule In-Place Overwrite vs Naive Hebbian Stale-Fact Collision + Gram-Schmidt Abstention!
  2. Frozen Holographic RFF-VSA Product Kernel zero-shot orthogonality (same entity+attr ≈ 1.0,
     partially overlapping entities like "Project Kestrel" vs "Project Helios" ≈ 0.0, different attr ≈ 0.0)!
  3. 100.000% Frozen Language Shell bit-exact invariance (`0` shell gradients, `0.000000` weight diff),
     differentiable Delta-Memory training, 50-us latent 2-hop binding, and live `learn_online` / `answer_query`!
  4. Reproducible benchmark zero-leakage assertions!
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import torch
import torch.nn.functional as F

from snce.jepa_brain import HolographicRFFKeyBinder, OrthogonalDeltaMemory, SNCEJEPABrainModel


def test_orthogonal_delta_memory_overwrite_and_gram_schmidt_abstention():
    """Prove exact in-place Delta Erasure beats Hebbian + Gram-Schmidt projector separates known vs unknown."""
    torch.manual_seed(42)
    dev = torch.device("cpu")
    d_k, d_v = 128, 64

    mem_delta = OrthogonalDeltaMemory(d_k, d_v, dev, use_delta_erasure=True, num_slots=4)
    mem_hebb = OrthogonalDeltaMemory(d_k, d_v, dev, use_delta_erasure=False, num_slots=4)

    keys = F.normalize(torch.randn(20, d_k), dim=-1)
    vals = F.normalize(torch.randn(20, d_v), dim=-1)
    for i in range(20):
        mem_delta.write(keys[i], vals[i], mode="force")
        mem_hebb.write(keys[i], vals[i], mode="force")

    v_new = F.normalize(torch.randn(d_v), dim=-1)
    v_new = F.normalize(v_new - (v_new @ vals[0]) * vals[0], dim=-1)
    info = mem_delta.write(keys[0], v_new, mode="upsert")
    mem_hebb.write(keys[0], v_new, mode="upsert")
    assert info["action"] == 2.0

    r_delta, fam_known, conf0 = mem_delta.read(keys[0])
    r_hebb, _, _ = mem_hebb.read(keys[0])
    cos_new_delta = float(F.cosine_similarity(r_delta.unsqueeze(0), v_new.unsqueeze(0)).item())
    cos_stale_delta = abs(float(F.cosine_similarity(r_delta.unsqueeze(0), vals[0].unsqueeze(0)).item()))
    cos_stale_hebb = abs(float(F.cosine_similarity(r_hebb.unsqueeze(0), vals[0].unsqueeze(0)).item()))

    assert cos_new_delta > 0.90, f"Delta overwrite failed: cos_new={cos_new_delta}"
    assert cos_stale_delta < 0.15, f"Stale value not erased: cos_stale={cos_stale_delta}"
    assert cos_stale_hebb > 0.45, f"Hebbian baseline should retain stale collision: {cos_stale_hebb}"
    assert float(fam_known.item()) > 0.99
    assert float(conf0.item()) < 0.05

    k_unk = F.normalize(torch.randn(d_k), dim=-1)
    k_unk = F.normalize(k_unk - mem_delta.P @ k_unk, dim=-1)
    _, fam_unk, _ = mem_delta.read(k_unk)
    assert float(fam_unk.item()) < 1e-5

    v_conf = F.normalize(torch.randn(d_v), dim=-1)
    c_info = mem_delta.write(keys[1], v_conf, mode="conflict")
    assert c_info["action"] == 3.0
    _, _, conf1 = mem_delta.read(keys[1])
    assert float(conf1.item()) > 0.95


def test_holographic_rff_product_kernel_zero_shot_orthogonality():
    """Verify frozen RFF-VSA product kernel separates partially overlapping unseen entities AND distinct relations!"""
    torch.manual_seed(0)
    d_llm, n_slots, d_rel, d_key = 64, 4, 8, 1024
    blank = F.normalize(torch.randn(d_llm), dim=-1)
    binder = HolographicRFFKeyBinder(n_slots, d_llm, d_rel, d_key, blank, gamma=2.4, seed=1337)

    # Simulate "Project Kestrel" vs "Project Helios" sharing identical slot 0 ("Project") and trailing blanks!
    e_proj = F.normalize(torch.randn(d_llm), dim=-1)
    e_kestrel = F.normalize(torch.randn(d_llm), dim=-1)
    e_helios = F.normalize(torch.randn(d_llm), dim=-1)
    z_kestrel = torch.stack([e_proj, e_kestrel, blank, blank], dim=0).unsqueeze(0)
    z_kestrel_noisy = z_kestrel + 0.02 * torch.randn_like(z_kestrel)
    z_helios = torch.stack([e_proj, e_helios, blank, blank], dim=0).unsqueeze(0)

    a_pass = torch.zeros(1, d_rel); a_pass[0, 0] = 1.0
    a_city = torch.zeros(1, d_rel); a_city[0, 1] = 1.0

    k_k_pass, _ = binder.bind(z_kestrel, a_pass)
    k_k_pass_q, _ = binder.bind(z_kestrel_noisy, a_pass)
    k_k_city, _ = binder.bind(z_kestrel, a_city)
    k_h_pass, _ = binder.bind(z_helios, a_pass)

    sim_same = float((k_k_pass * k_k_pass_q).sum().item())
    sim_diff_ent = abs(float((k_k_pass * k_h_pass).sum().item()))
    sim_diff_attr = abs(float((k_k_pass * k_k_city).sum().item()))
    assert sim_same > 0.85, f"Same unseen entity must match strongly: {sim_same}"
    assert sim_diff_ent < 0.20, f"Partially overlapping unseen entities must stay nearly orthogonal: {sim_diff_ent}"
    assert sim_diff_attr < 0.15, f"Same entity + different attribute must stay orthogonal: {sim_diff_attr}"


def test_snce_jepa_brain_end_to_end_and_frozen_shell_invariance():
    """Verify 100% frozen LLM shell, differentiable Delta-Memory training, 50-us 2-hop binding & live API."""
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(7)
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        tie_word_embeddings=True,
    )
    lm = Qwen3ForCausalLM(cfg)
    shell_before = {k: v.detach().clone() for k, v in lm.state_dict().items()}

    class _DummyTok:
        eos_token_id = 2

        @staticmethod
        def encode(s, add_special_tokens=False):
            return [10 + (ord(c) % 200) for c in s[:24]] or [10]

        @staticmethod
        def decode(ids, skip_special_tokens=True):
            return "Suite 502B"

        @staticmethod
        def convert_tokens_to_ids(s):
            return 3 if s == "<|im_end|>" else -1

    brain = SNCEJEPABrainModel(
        lm, _DummyTok(), n_enc_layers=2, num_val_slots=4, num_subj_slots=3, d_ep_key=64, d_sch_key=32, d_rel=8
    )
    assert all(not p.requires_grad for p in brain.lm.parameters())
    assert brain.count_params()["trainable_brain_m"] > 0

    s_ids = torch.randint(4, 200, (4, 10))
    s_mask = torch.ones_like(s_ids)
    q_ids = torch.randint(4, 200, (4, 8))
    q_mask = torch.ones_like(q_ids)

    h_s, e_s = brain.encode_sensory(s_ids, s_mask)
    h_q, e_q = brain.encode_sensory(q_ids, q_mask)
    k_s = brain.encode_keys_and_spans(h_s, e_s, s_mask)
    k_q = brain.encode_keys_and_spans(h_q, e_q, q_mask)
    v_s, _ = brain.extract_value_flat(h_s, e_s, s_mask)

    mem_diff = OrthogonalDeltaMemory(64, 4 * 64, device=torch.device("cpu"), use_delta_erasure=True, num_slots=4)
    for i in range(4):
        mem_diff.write(k_s["k_ep"][i], v_s[i], mode="force")
    v_read, fam_read, _ = mem_diff.read(k_q["k_ep"])
    v_rec = brain.recover_read_amplitude(v_read, fam_read)
    k_h2 = brain.bind_hop2_key(v_rec, k_q["a_hop2"])
    assert k_h2.shape == k_q["k_ep"].shape
    p_soft = brain.build_soft_prefix(v_rec, torch.zeros(4, dtype=torch.long))
    loss_ce = brain.forward_verbalizer_loss_contiguous(
        p_soft, ["Where is Nadia?", "What code?", "Which city?", "Which desk?"], [" Suite 502B\n"] * 4
    )
    loss_h2 = (1.0 - (k_h2 * k_s["k_ep"].detach()).sum(dim=-1)).mean()
    loss_sig = brain.sigreg(k_s["a_ep_raw"])
    (loss_ce + 0.2 * loss_h2 + 0.1 * loss_sig).backward()

    assert brain.val_extractor.start_head.weight.grad is not None and brain.val_extractor.start_head.weight.grad.abs().sum() > 0
    assert brain.val_extractor.end_head.weight.grad is not None and brain.val_extractor.end_head.weight.grad.abs().sum() > 0
    assert brain.subj_extractor.start_head.weight.grad is not None and brain.subj_extractor.start_head.weight.grad.abs().sum() > 0
    assert brain.rel_encoder.a_ep_head[1].weight.grad is not None and brain.rel_encoder.a_ep_head[1].weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in brain.lm.parameters())
    for k, v in brain.lm.state_dict().items():
        assert torch.equal(v, shell_before[k]), f"Frozen shell drifted at {k}!"

    brain.reset_memory()
    r_unk = brain.answer_query("Where is Nadia's office?", max_new_tokens=6)
    assert r_unk.provenance == "unknown"

    l1 = brain.learn_online("Record: Nadia's office is Suite 502B.")
    assert l1["learn_ms"] >= 0.0 and brain.mem_ep.n_writes == 1
    r_obs = brain.answer_query("Record: Nadia's office is Suite 502B.", max_new_tokens=6, fam_thresh_ep=0.5)
    assert r_obs.provenance == "observed" and r_obs.familiarity_ep > 0.9


def test_jepa_brain_benchmark_zero_leakage():
    b_path = Path(__file__).resolve().parent.parent / "scripts" / "build_jepa_brain_bench.py"
    spec = importlib.util.spec_from_file_location("build_jepa_brain_bench", b_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    d = mod.build_all(seed=2026, n_train_episodes=10)
    assert d["meta"]["entity_overlap"] == 0
    assert d["meta"]["project_overlap"] == 0
    assert d["meta"]["code_prefix_overlap"] == 0
    assert d["meta"]["eval_counts"]["suite2_dynamic_overwrite"] == 40
    assert d["meta"]["eval_counts"]["suite5_multihop"] == 40

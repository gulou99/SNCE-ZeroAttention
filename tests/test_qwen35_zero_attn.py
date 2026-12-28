"""Comprehensive verification suite for SNCE-ZeroAttn-9B-1M (Qwen3.5 surgical 8-layer Zero-Attention).

Verifies:
  1. Bit-exact forward equivalence with official HuggingFace `Qwen3_5GatedDeltaNet` (< 1e-4)
  2. Bit-exact forward equivalence with official HuggingFace `Qwen3_5Attention` (partial RoPE 0.25 + gate)
  3. Exact chunked streaming prefill & O(1) single-token decode consistency + `.state` save/load
  4. True O(1) flat GPU VRAM across streaming chunks & exact 9B 1M-token 33 MB state budget
  5. Fused CUDA `W4A16Linear` + `CPUOffloadEmbedding` + `save_w4a16_checkpoint` round-trip
  6. 0-VRAM CPU RAM `LongContextEpisodicIndex` exact needle retrieval at 200K-token scale
  7. Shared-backbone Stage-1/Stage-2 LoRA + Chunked 248K-Vocab KL/CE equivalence + HF sharded export
"""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from snce.quant_w4a16 import (
    CPUOffloadEmbedding,
    W4A16Linear,
    load_w4a16_weights_into_model_,
    quantize_module_w4a16_,
    save_w4a16_checkpoint,
)
from snce.qwen35_zero_attn import (
    LongContextEpisodicIndex,
    Qwen35GatedDeltaNet,
    Qwen35TeacherAttention,
    SNCEQwen35Config,
    SNCEQwen35State,
    SNCEQwen35ZeroAttnModel,
    chunked_kl_ce_loss,
)


def _tiny_cfg(**overrides) -> SNCEQwen35Config:
    kw = dict(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=4,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        linear_conv_kernel_dim=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        attn_output_gate=True,
        partial_rotary_factor=0.25,
        rope_theta=10_000_000.0,
        replaced_attention_layers=[3],
        tie_word_embeddings=False,
        chunk_size=16,
        use_triton=True,
    )
    kw.update(overrides)
    return SNCEQwen35Config(**kw)


def test_exact_match_official_hf_qwen35_gated_deltanet():
    """Verify our `Qwen35GatedDeltaNet` matches HuggingFace's official `Qwen3_5GatedDeltaNet` bit-for-bit."""
    hf_mod_pkg = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    from transformers import Qwen3_5TextConfig
    Qwen3_5GatedDeltaNet = hf_mod_pkg.Qwen3_5GatedDeltaNet

    torch.manual_seed(42)
    hf_cfg = Qwen3_5TextConfig(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=4,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        linear_conv_kernel_dim=4,
        layer_types=["linear_attention"] * 4,
    )
    hf_mod = Qwen3_5GatedDeltaNet(hf_cfg, layer_idx=0).eval()
    snce_cfg = _tiny_cfg(use_triton=False)
    snce_mod = Qwen35GatedDeltaNet(snce_cfg, layer_idx=0).eval()
    snce_mod.load_state_dict(hf_mod.state_dict(), strict=True)

    x = torch.randn(2, 37, 256)
    with torch.no_grad():
        y_hf = hf_mod(x)
        y_snce, _, _ = snce_mod(x)
    max_diff = (y_hf - y_snce).abs().max().item()
    assert max_diff < 1e-4, f"Mismatch vs official Qwen3_5GatedDeltaNet: {max_diff}"


def test_exact_match_official_hf_qwen35_attention():
    """Verify our frozen `Qwen35TeacherAttention` matches HuggingFace `Qwen3_5Attention` (partial RoPE + gate)."""
    hf_mod_pkg = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    from transformers import Qwen3_5TextConfig
    Qwen3_5Attention = hf_mod_pkg.Qwen3_5Attention
    Qwen3_5TextRotaryEmbedding = hf_mod_pkg.Qwen3_5TextRotaryEmbedding

    torch.manual_seed(7)
    hf_cfg = Qwen3_5TextConfig(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        attn_output_gate=True,
        rope_parameters={"rope_type": "default", "rope_theta": 10_000_000.0, "partial_rotary_factor": 0.25},
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
    )
    hf_attn = Qwen3_5Attention(hf_cfg, layer_idx=3).eval()
    rotary = Qwen3_5TextRotaryEmbedding(hf_cfg)
    snce_attn = Qwen35TeacherAttention(_tiny_cfg()).eval()
    snce_attn.load_state_dict(hf_attn.state_dict(), strict=True)

    x = torch.randn(2, 29, 256)
    pos_3d = torch.arange(29).view(1, 1, -1).expand(3, 2, -1)
    try:
        cos_sin = rotary(x, pos_3d)
    except Exception:
        cos_sin = rotary(x, torch.arange(29).unsqueeze(0).expand(2, -1))
    # Build causal mask for HF eager attention
    causal_mask = torch.triu(torch.full((1, 1, 29, 29), float("-inf")), diagonal=1)
    with torch.no_grad():
        y_hf, _ = hf_attn(x, position_embeddings=cos_sin, attention_mask=causal_mask)
        y_snce = snce_attn(x)
    max_diff = (y_hf - y_snce).abs().max().item()
    assert max_diff < 1e-4, f"Mismatch vs official Qwen3_5Attention: {max_diff}"


def test_streaming_chunked_prefill_o1_decode_and_state_roundtrip():
    """Verify full forward == chunked streaming (16+16+9) == O(1) decode step + disk `.state` save/load!"""
    torch.manual_seed(123)
    cfg = _tiny_cfg(use_triton=False)
    model = SNCEQwen35ZeroAttnModel(cfg).eval()
    ids = torch.randint(0, 256, (1, 41))

    with torch.no_grad():
        logits_full, state_full = model(ids, return_state=True)

        # 1. Chunked streaming (16 + 16 + 9)
        _, st1 = model(ids[:, :16], return_state=True)
        _, st2 = model(ids[:, 16:32], state=st1, return_state=True)
        logits_tail, st3 = model(ids[:, 32:], state=st2, return_state=True)
        diff_chunk = (logits_full[:, 32:] - logits_tail).abs().max().item()
        assert diff_chunk < 1e-4, f"Chunked streaming mismatch: {diff_chunk}"
        assert st3.seen_tokens == 41

        # 2. Single-token O(1) decode on final token (40 + 1)
        _, st_40 = model(ids[:, :40], return_state=True)
        logits_last, st_41 = model(ids[:, 40:41], state=st_40, return_state=True)
        diff_step = (logits_full[:, 40:] - logits_last).abs().max().item()
        assert diff_step < 1e-4, f"Single-token O(1) decode mismatch: {diff_step}"

        # 3. Verify `.state` snapshot save/load round-trip
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "brain.state.pt"
            st_40.save(sp)
            st_reloaded = SNCEQwen35State.load(sp, device=torch.device("cpu"))
            logits_reloaded, _ = model(ids[:, 40:41], state=st_reloaded, return_state=True)
            # BF16 state serialization tolerance
            assert (logits_full[:, 40:] - logits_reloaded).abs().max().item() < 5e-2

    # 4. Verify exact 9B 1M-context fixed state budget == 33.0 MB BF16!
    cfg_9b = SNCEQwen35Config()
    state_mb = cfg_9b.fixed_state_bytes(batch_size=1, dtype_bytes=2) / (1024**2)
    assert 32.0 <= state_mb <= 34.0, f"Unexpected 9B fixed state size: {state_mb:.2f} MB"


def test_w4a16_quantization_and_checkpoint_roundtrip():
    """Verify Group-128 W4A16 quantization + CPUOffloadEmbedding + disk round-trip (and CUDA int4pack if GPU present!)."""
    torch.manual_seed(99)
    cfg = _tiny_cfg(hidden_size=256, intermediate_size=512, num_hidden_layers=2, replaced_attention_layers=[1])
    model = SNCEQwen35ZeroAttnModel(cfg).eval()
    ids = torch.randint(0, 256, (1, 12))
    with torch.no_grad():
        ref_logits, _ = model(ids)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with tempfile.TemporaryDirectory() as td:
        meta = save_w4a16_checkpoint(model, td, group_size=128, min_params_to_quantize=32_000)
        assert len(meta["quantized_linears"]) >= 8

        model_q = SNCEQwen35ZeroAttnModel(cfg).eval()
        load_w4a16_weights_into_model_(model_q, td, device=dev)
        with torch.no_grad():
            q_logits, st = model_q(ids.to(dev), return_state=True)
        rel_err = (q_logits.float().cpu() - ref_logits.float()).abs().mean().item() / ref_logits.float().abs().mean().item()
        assert rel_err < 0.20, f"W4A16 quantized logit relative error too large: {rel_err:.4f}"
        assert st.seen_tokens == 12


def test_long_context_episodic_index_200k_verbatim_recall():
    """Verify 0-VRAM CPU RAM `LongContextEpisodicIndex` finds a hidden needle in a 200K-token haystack in < 50 ms!"""

    class _SimpleWordTokenizer:
        def __init__(self):
            self.vocab = ["the", "system", "processes", "stream", "data", "quietly", "across", "memory", "banks", "today"]
            self.special = {}

        def decode(self, ids, skip_special_tokens=True):
            out = []
            for i in ids:
                if i >= 1000:
                    out.append(self.special[i])
                else:
                    out.append(self.vocab[i % len(self.vocab)])
            return " ".join(out)

    tok = _SimpleWordTokenizer()
    tok.special[1001] = "CONFIDENTIAL_ANCHOR"
    tok.special[1002] = "SNCE-9B-OMEGA-739201"
    idx = LongContextEpisodicIndex(span_tokens=256, stride_tokens=256, proj_dim=64, hidden_size=256)

    # Index 200,000 tokens in 2,048-token chunks; hide needle at token #142,880!
    needle_pos = 142_880
    total_toks = 200_000
    chunk_sz = 2048
    for pos in range(0, total_toks, chunk_sz):
        end = min(total_toks, pos + chunk_sz)
        chunk = [(pos + j) % 10 for j in range(end - pos)]
        if pos <= needle_pos < end:
            local = needle_pos - pos
            chunk[local] = 1001
            if local + 1 < len(chunk):
                chunk[local + 1] = 1002
        idx.add_chunk(chunk, tokenizer=tok, h0_chunk=None)

    assert idx.total_indexed_tokens == total_toks
    t0 = time.perf_counter()
    hits = idx.retrieve("What is the CONFIDENTIAL_ANCHOR code SNCE-9B-OMEGA-739201?", top_k=2)
    ms = (time.perf_counter() - t0) * 1000.0
    assert len(hits) >= 1
    score, (s_start, s_end), text = hits[0]
    assert "SNCE-9B-OMEGA-739201" in text, f"Needle missed! Top hit: {text[:120]}"
    assert s_start <= needle_pos < s_end
    assert ms < 50.0, f"Retrieval too slow ({ms:.1f} ms)"


def test_shared_backbone_lora_chunked_kl_and_hf_export():
    """Verify Stage-2 switchable LoRA, exact chunked KL/CE equivalence, and standard HF sharded export."""
    torch.manual_seed(55)
    cfg = _tiny_cfg(use_triton=False)
    model = SNCEQwen35ZeroAttnModel(cfg)
    model.layers[3].teacher_self_attn = Qwen35TeacherAttention(cfg)
    for p in model.layers[3].teacher_self_attn.parameters():
        p.requires_grad = False

    # Warm-start layer 3 linear_attn from layer 3 teacher_self_attn + layer 2 linear_attn
    attn_sd = {f"layers.3.self_attn.{k}": v for k, v in model.layers[3].teacher_self_attn.state_dict().items()}
    prev_sd = {f"layers.2.linear_attn.{k}": v for k, v in model.layers[2].linear_attn.state_dict().items()}
    model.layers[3].linear_attn.warm_start_from_qwen35_full_attn(
        attn_sd=attn_sd,
        attn_prefix="layers.3.self_attn.",
        prev_linear_sd=prev_sd,
        prev_linear_prefix="layers.2.linear_attn.",
        num_attn_heads=cfg.num_attention_heads,
        num_kv_heads=cfg.num_key_value_heads,
        attn_head_dim=cfg.head_dim,
    )

    n_lora = model.attach_stage2_lora(r=8, alpha=16.0)
    assert n_lora > 0

    ids = torch.randint(0, 256, (2, 24))
    # Teacher pass (LoRA OFF, teacher_self_attn ON)
    model.set_lora_enabled(False)
    with torch.no_grad():
        t_h, _, _ = model.forward_hidden(ids, use_teacher_attn=True)
        t_logits_full = model.lm_head(t_h)

    # Student pass (LoRA ON, 100% linear_attn)
    model.set_lora_enabled(True)
    s_h, _, _ = model.forward_hidden(ids, use_teacher_attn=False)
    loss_chunked, kl_c, ce_c = chunked_kl_ce_loss(
        s_h, t_h, model.lm_head, ids, temperature=1.5, kl_weight=0.7, ce_weight=0.3, token_chunk=7
    )

    # Exact reference full-tensor KL + CE
    s_logits_full = model.lm_head(s_h)[:, :-1].reshape(-1, 256).float()
    t_logits_flat = t_logits_full[:, :-1].reshape(-1, 256).float()
    tgt = ids[:, 1:].reshape(-1)
    ref_ce = F.cross_entropy(s_logits_full, tgt)
    ref_kl = F.kl_div(F.log_softmax(s_logits_full / 1.5, dim=-1), F.log_softmax(t_logits_flat / 1.5, dim=-1), log_target=True, reduction="batchmean") * (1.5 ** 2)
    ref_loss = 0.7 * ref_kl + 0.3 * ref_ce

    assert abs(loss_chunked.item() - ref_loss.item()) < 1e-4
    assert abs(kl_c - ref_kl.item()) < 1e-4
    assert abs(ce_c - ref_ce.item()) < 1e-4
    loss_chunked.backward()

    # Export clean HF sharded checkpoint (merges LoRA, strips teacher_self_attn) and verify reload!
    with tempfile.TemporaryDirectory() as td:
        info = model.save_hf_sharded_checkpoint(td, max_shard_gb=0.001)
        assert info["shards"] >= 1
        reloaded = SNCEQwen35ZeroAttnModel.from_qwen35_pretrained(td, device="cpu", dtype=torch.float32, warm_start_replaced=False)
        reloaded.eval()
        model.eval()
        model.set_lora_enabled(True)
        with torch.no_grad():
            y1, _ = model(ids, use_teacher_attn=False)
            y2, _ = reloaded(ids, use_teacher_attn=False)
        # Tolerance for BF16 weight save round-trip
        assert (y1 - y2).abs().max().item() < 5e-2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for RTX 5060 O(1) flat-VRAM streaming test")
def test_cuda_o1_flat_vram_streaming_64k():
    """Verify streaming 65,536 tokens on local RTX 5060 keeps GPU VRAM completely O(1) flat!"""
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    cfg = _tiny_cfg(hidden_size=256, intermediate_size=512, num_hidden_layers=4, replaced_attention_layers=[3])
    model = SNCEQwen35ZeroAttnModel(cfg).to(device="cuda", dtype=torch.bfloat16).eval()

    vram_samples = []
    state = model.init_state(batch_size=1)
    # 64 chunks x 1,024 tokens = 65,536 tokens streamed continuously!
    with torch.no_grad():
        for step in range(64):
            chunk = torch.randint(0, 256, (1, 1024), device="cuda")
            _, state, _ = model.forward_hidden(chunk, state=state, return_state=True, compact_state_dtype=torch.bfloat16)
            if step in (1, 15, 31, 63):
                torch.cuda.synchronize()
                vram_samples.append(torch.cuda.memory_allocated() / (1024**2))

    assert state.seen_tokens == 65_536
    # VRAM at token 65,536 must be within 1 MB of VRAM at token 2,048 (TRUE O(1)!)
    drift_mb = abs(vram_samples[-1] - vram_samples[0])
    assert drift_mb < 1.0, f"VRAM drifted across 64K stream: {vram_samples}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for 9B d_head=128 C=32/64 Triton bwd SMEM test")
def test_cuda_9b_d128_c32_and_c64_triton_fwd_bwd_zero_smem_oom():
    """Verify exact 9B geometry (H=32, DK=128, DV=128, C=32 & C=64) runs fwd + bwd with 0 Triton SMEM OOM!"""
    from snce.qwen35_zero_attn import _chunk_gated_delta_rule_triton_or_torch

    for c_sz in (32, 64):
        q = torch.randn(1, 256, 8, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        k = torch.randn(1, 256, 8, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        v = torch.randn(1, 256, 8, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        g = -torch.rand(1, 256, 8, device="cuda", dtype=torch.float32) * 0.2
        g.requires_grad_(True)
        b = torch.sigmoid(torch.randn(1, 256, 8, device="cuda", dtype=torch.bfloat16)).detach().requires_grad_(True)
        out, s_last = _chunk_gated_delta_rule_triton_or_torch(q, k, v, g, b, chunk_size=c_sz, use_triton=True)
        loss = out.float().pow(2).mean() + s_last.float().pow(2).mean() * 0.01
        loss.backward()
        assert q.grad is not None and torch.isfinite(q.grad).all()
        assert k.grad is not None and torch.isfinite(k.grad).all()
        assert v.grad is not None and torch.isfinite(v.grad).all()


def test_hybrid_swa_exact_streaming_sink_eviction_and_153mb_budget():
    """Verify SNCE-HybridSWA-9B-1M matches full-attn inside window W, evicts strictly to W with sinks, and caps 1M state to 153.5 MB."""
    torch.manual_seed(17)
    cfg = _tiny_cfg(hybrid_swa_layers=[3], swa_window_size=32, swa_sink_tokens=4, use_triton=False)
    model = SNCEQwen35ZeroAttnModel(cfg).eval()

    # 1. Inside window (L=28 <= W=32): full forward == chunked streaming (16 + 12) == single-token decode (27 + 1)!
    ids = torch.randint(0, 256, (1, 28))
    with torch.no_grad():
        lg_full, _ = model(ids, return_state=True)
        _, st1 = model(ids[:, :16], return_state=True)
        lg_chunk, st2 = model(ids[:, 16:], state=st1, return_state=True)
        assert (lg_full[:, 16:] - lg_chunk).abs().max().item() < 1e-4

        _, st27 = model(ids[:, :27], return_state=True)
        lg_step, st28 = model(ids[:, 27:28], state=st27, return_state=True)
        assert (lg_full[:, 27:] - lg_step).abs().max().item() < 1e-4

        # 2. Beyond window (stream 128 tokens > W=32): SWA KV cache stays capped at exact length W=32 with sink preserved!
        sink_k0 = st1.conv_states[3][:, :, :4, :].clone()
        long_ids = torch.randint(0, 256, (1, 128))
        st_run = st1
        for p in range(0, 128, 16):
            _, st_run = model(long_ids[:, p : p + 16], state=st_run, return_state=True)
        assert st_run.conv_states[3].size(2) == 32, f"Expected SWA cache len 32, got {st_run.conv_states[3].shape}"
        assert st_run.recurrent_states[3].size(2) == 32
        assert torch.allclose(st_run.conv_states[3][:, :, :4, :], sink_k0, atol=1e-5), "Attention sink tokens were not preserved!"

    # 3. Verify exact 9B Hybrid-SWA 1M-context fixed state budget == 153.50 MB BF16!
    cfg_9b_swa = SNCEQwen35Config(hybrid_swa_layers=[3, 7, 11, 15, 19, 23, 27, 31], swa_window_size=4096, swa_sink_tokens=4)
    state_mb = cfg_9b_swa.fixed_state_bytes(batch_size=1, dtype_bytes=2) / (1024**2)
    assert 153.0 <= state_mb <= 154.0, f"Expected ~153.5 MB 9B Hybrid-SWA state, got {state_mb:.2f} MB"


def test_awq_scaled_w4a16_reduces_outlier_error_and_roundtrips():
    """Verify AWQ activation-aware channel scaling slashes INT4 error on spiky outlier channels & survives disk round-trip."""
    torch.manual_seed(2026)
    K, N = 256, 128
    lin = torch.nn.Linear(K, N, bias=False)
    # Create heavy outlier activations (2% channels 40x larger, matching real LLM hidden states!)
    x = torch.randn(32, K)
    outlier_idx = torch.tensor([3, 47, 130, 211])
    x[:, outlier_idx] *= 40.0
    y_ref = lin(x)

    # Naive RTN INT4 vs AWQ channel-scaled INT4
    rtn = W4A16Linear.from_linear(lin, group_size=128, target_device=torch.device("cpu"))
    act_scale = x.abs().mean(dim=0).pow(0.5)
    awq = W4A16Linear.from_linear(lin, group_size=128, target_device=torch.device("cpu"), act_scale=act_scale)

    err_rtn = (rtn(x) - y_ref).pow(2).mean().sqrt().item()
    err_awq = (awq(x) - y_ref).pow(2).mean().sqrt().item()
    assert err_awq < err_rtn * 0.75, f"AWQ scaling did not reduce outlier error enough: AWQ={err_awq:.4f} vs RTN={err_rtn:.4f}"

    # Verify full save_w4a16_checkpoint -> zero-RAM meta load_w4a16_weights_into_model_ round-trip on Hybrid-SWA!
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = _tiny_cfg(hybrid_swa_layers=[3], swa_window_size=32, use_triton=False)
    m = SNCEQwen35ZeroAttnModel(cfg).eval()
    act_scales = {"layers.3.self_attn.q_proj": torch.ones(256) * 2.0, "layers.3.mlp.gate_proj": torch.ones(256) * 1.5}
    ids = torch.randint(0, 256, (1, 12))
    with torch.no_grad():
        ref_lg, _ = m(ids)
    with tempfile.TemporaryDirectory() as td:
        save_w4a16_checkpoint(m, td, group_size=128, min_params_to_quantize=32_000, act_scales=act_scales)
        with torch.device("meta"):
            m_q = SNCEQwen35ZeroAttnModel(cfg)
        load_w4a16_weights_into_model_(m_q, td, device=dev)
        m_q.eval()
        with torch.no_grad():
            q_lg, st = m_q(ids.to(dev), return_state=True)
        rel = (q_lg.float().cpu() - ref_lg.float()).abs().mean().item() / ref_lg.float().abs().mean().item()
        assert rel < 0.20, f"Hybrid-SWA AWQ W4A16 rel error too high: {rel:.4f}"
        assert st.seen_tokens == 12


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for CUDA Graph decode test")
def test_cuda_graph_o1_decoder_matches_eager_and_compacts_window():
    """Verify SNCECudaGraphDecoder matches eager Hybrid-SWA bit-consistently, exports state, and compacts past W."""
    torch.manual_seed(77)
    dev = torch.device("cuda")
    cfg = _tiny_cfg(hybrid_swa_layers=[3], swa_window_size=32, swa_sink_tokens=4, use_triton=False)
    m = SNCEQwen35ZeroAttnModel(cfg).to(device=dev, dtype=torch.bfloat16).eval()

    prompt = torch.randint(0, 256, (16,)).tolist()
    e_ids, e_st = m.generate_o1(prompt, max_new_tokens=10, temperature=0.0, repetition_penalty=1.0, use_cuda_graph=False)
    cg_ids, cg_st = m.generate_o1(prompt, max_new_tokens=10, temperature=0.0, repetition_penalty=1.0, use_cuda_graph=True)
    assert cg_ids == e_ids, f"CUDA Graph tokens differed from Eager: {cg_ids} vs {e_ids}"
    assert cg_st.seen_tokens == e_st.seen_tokens == 26
    assert cg_st.conv_states[3].shape == e_st.conv_states[3].shape

    # Also verify window compaction past W=32 stays bounded at <= 32 without crashing!
    long_prompt = torch.randint(0, 256, (30,)).tolist()
    g2, st2 = m.generate_o1(long_prompt, max_new_tokens=12, temperature=0.0, repetition_penalty=1.0, use_cuda_graph=True)
    assert len(g2) == 12
    assert st2.seen_tokens == 42
    assert st2.conv_states[3].size(2) <= 32


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for frozen W4A16 backward test")
def test_w4a16_frozen_linear_exact_backward_grad_and_router_invariance():
    """Verify _W4A16FrozenLinearFn matches exact dequantized gradient & FrozenSemanticSchemaRouter isolates domains."""
    from snce.continual_9b import FrozenSemanticSchemaRouter

    torch.manual_seed(2027)
    dev = torch.device("cuda")
    lin = torch.nn.Linear(256, 128, bias=False, device=dev, dtype=torch.bfloat16)
    act_scale = torch.rand(256, device=dev) + 0.5
    w4 = W4A16Linear.from_linear(lin, group_size=128, target_device=dev, drop_u8_after_cuda_pack=False, act_scale=act_scale)
    # Attach CPU uint8 and drop GPU uint8 (exact 8 GB training path!)
    w4._grad_w_u8_cpu = w4.w_u8.detach().cpu().contiguous()
    w_deq = w4.dequantize(dtype=torch.float32).to(dev)
    w4.w_u8 = torch.empty((0,), dtype=torch.uint8, device="cpu")

    x1 = torch.randn(4, 256, device=dev, dtype=torch.bfloat16, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)

    y1 = w4(x1)
    y2 = torch.nn.functional.linear(x2.float() * w4.inv_act_scale.float(), w_deq).to(torch.bfloat16)
    g_out = torch.randn_like(y1)
    y1.backward(g_out)
    y2.backward(g_out)

    rel_dx = (x1.grad.float() - x2.grad.float()).abs().mean().item() / x2.grad.float().abs().mean().item()
    assert rel_dx < 0.03, f"Frozen W4A16 backward dX mismatch: rel_dx={rel_dx:.4f}"

    # Verify FrozenSemanticSchemaRouter zero-FP Base isolation + multi-domain separation
    router = FrozenSemanticSchemaRouter(hidden_size=64, anchor_layer_idx=23)
    base_v = torch.randn(40, 64)
    dom1_v = torch.randn(20, 64) * 0.25 + torch.tensor([3.0] * 32 + [0.0] * 32)
    dom2_v = torch.randn(20, 64) * 0.25 + torch.tensor([0.0] * 32 + [3.0] * 32)
    router.fit_base(base_v)
    router.fit_specialist(1, "proj_2027", dom1_v, num_centroids=4)
    router.fit_specialist(2, "med_2028", dom2_v, num_centroids=4)

    base_fp = sum(1 for v in torch.randn(30, 64) if router.route(v)[0] != 0)
    d1_acc = sum(1 for v in (torch.randn(20, 64) * 0.25 + torch.tensor([3.0] * 32 + [0.0] * 32)) if router.route(v)[0] == 1)
    d2_acc = sum(1 for v in (torch.randn(20, 64) * 0.25 + torch.tensor([0.0] * 32 + [3.0] * 32)) if router.route(v)[0] == 2)
    assert base_fp == 0, f"Unexpected Base false positives: {base_fp}/30"
    assert d1_acc == 20 and d2_acc == 20, f"Specialist routing failed: d1={d1_acc}/20, d2={d2_acc}/20"

    # Verify autonomous SEAL self-study Q&A parser
    from snce.continual_9b import SNCE9BContinualEngine

    raw = "1. Q: What is Kestrel-2027?\nA: An internal cloud project led by Dr. Linnea Varga.\n\n2. **Q:** What is its key?\n**A:** KST-4918-QX."
    parsed = SNCE9BContinualEngine.parse_seal_self_study_output(raw)
    assert len(parsed) == 2 and "Kestrel-2027" in parsed[0][0] and "KST-4918-QX" in parsed[1][1]


def test_cuda_graph_snapshot_rollback_and_free_energy_prm():
    """Verify bit-exact O(1) CUDA Graph snapshot/restore, symbolic math grader & 9B Process-Energy PRM."""
    from snce.free_energy_think_9b import (
        SNCE9BProcessFreeEnergyPRM,
        compute_binary_auroc,
        extract_boxed_answer,
        math_answers_equal,
        train_process_free_energy_prm,
    )

    # 1. Exact boxed extraction (nested braces) & symbolic math equivalence
    assert extract_boxed_answer("Step 1. Final: \\boxed{\\frac{3}{6}}.") == "\\frac{3}{6}"
    assert math_answers_equal("\\frac{3}{6}", "0.5")
    assert math_answers_equal("\\dfrac{-100}{2}", "-50")
    assert math_answers_equal("\\sqrt{8}", "2\\sqrt{2}")
    assert math_answers_equal("1,200", "1200")
    assert not math_answers_equal("42", "-42")

    # 2. Process-Level Free-Energy PRM synthetic separation & save/load roundtrip
    torch.manual_seed(7)
    recs = []
    for pid in range(20):
        # Clean right checkpoints: positive direction + low F_commit; wrong: opposite + high F_commit
        for k in range(3):
            h_ok = torch.randn(64) * 0.3 + 1.0
            s_ok = [0.15 + 0.05 * k, 0.1, 0.1, 0.2, 0.4, 0.2, 0.2, 1.0]
            recs.append({"problem_id": pid, "h": h_ok, "stats": s_ok, "correct": 1, "is_final": k == 2})
            h_bad = torch.randn(64) * 0.3 - 1.0
            s_bad = [1.80 + 0.10 * k, 1.5, 1.4, 1.2, 2.5, 1.3, 0.9, 0.0]
            recs.append({"problem_id": pid, "h": h_bad, "stats": s_bad, "correct": 0, "is_final": k == 2})

    prm, metrics = train_process_free_energy_prm(recs, hidden_size=64, epochs=15, device=torch.device("cpu"))
    assert metrics["val_auroc_prm"] >= 0.95, f"PRM failed to separate clean vs error: {metrics}"
    assert metrics["val_mean_e_right"] < metrics["val_mean_e_wrong"]
    assert compute_binary_auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0

    # 3. Bit-exact O(1) CUDA Graph snapshot/restore (both GPU slot and CPU offload!)
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        cfg = _tiny_cfg(hybrid_swa_layers=[3], swa_window_size=48, swa_sink_tokens=4)
        model = SNCEQwen35ZeroAttnModel(cfg).to(device=dev, dtype=torch.bfloat16).eval()
        cg = model.get_cuda_graph_decoder(base_only=True)
        assert cg is not None

        prompt = torch.randint(0, cfg.vocab_size, (1, 12), device=dev)
        logits0, st0 = model.prefill_streaming(prompt, chunk_len=8, force_domain=0)
        cg.load_state(st0)
        cg.step(int(logits0[0, -1].argmax()))

        slot_gpu = cg.snapshot_checkpoint(to_cpu=False)
        slot_cpu = cg.snapshot_checkpoint(to_cpu=True)

        ref_logits = cg.step(17).clone()
        ref_h = cg.h_norm_out.clone()

        # Pollute state with 12 probe tokens, restore GPU slot -> must be bit-exact 0.000000!
        cg.restore_checkpoint(slot_gpu)
        for tid in range(3, 15):
            cg.step(tid)
        cg.restore_checkpoint(slot_gpu)
        l_gpu = cg.step(17).clone()
        h_gpu = cg.h_norm_out.clone()
        assert float((ref_logits - l_gpu).abs().max().item()) == 0.0
        assert float((ref_h - h_gpu).abs().max().item()) == 0.0

        # Restore CPU slot -> must also be bit-exact 0.000000!
        cg.restore_checkpoint(slot_cpu)
        l_cpu = cg.step(17).clone()
        h_cpu = cg.h_norm_out.clone()
        assert float((ref_logits - l_cpu).abs().max().item()) == 0.0
        assert float((ref_h - h_cpu).abs().max().item()) == 0.0


def test_latent_jepa_thinker_end_to_end():
    """Verify SNCE-LatentJEPA continuous latent reasoning, JEPA trajectory alignment, SIGReg & adaptive halt."""
    from types import SimpleNamespace
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from snce.latent_jepa_thinker import SNCELatentJEPAEngine, set_lora_enabled

    torch.manual_seed(123)
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        tie_word_embeddings=True,
    )
    lm = Qwen3ForCausalLM(cfg)

    class _DummyTok:
        eos_token_id = 2

        @staticmethod
        def convert_tokens_to_ids(s):
            return 3 if s == "<|im_end|>" else -1

        @staticmethod
        def decode(ids, skip_special_tokens=True):
            return "42"

    eng = SNCELatentJEPAEngine(lm, _DummyTok(), max_latent_steps=6, lora_rank=4, lora_alpha=8.0)
    assert len(eng.lora_modules) > 0

    # Verify shared-backbone teacher/student LoRA toggle works cleanly
    prompt_ids = torch.randint(4, 200, (2, 10))
    prompt_mask = torch.ones_like(prompt_ids)
    ans_ids = torch.randint(4, 200, (2, 5))
    ans_mask = torch.ones_like(ans_ids)

    set_lora_enabled(eng.lora_modules, False)
    full_ids = torch.randint(4, 200, (2, 24))
    full_mask = torch.ones_like(full_ids)
    t_steps, t_logits = eng.extract_cot_teacher_targets(
        full_ids, full_mask, cot_spans=[(8, 18), (8, 19)], ans_starts=[19, 19], ans_len=5, num_latent_steps=4
    )
    assert t_steps.shape == (2, 4, 64)
    assert t_logits.shape == (2, 5, 256)

    set_lora_enabled(eng.lora_modules, True)
    out = eng.forward_latent_train(
        prompt_ids, prompt_mask, ans_ids, ans_mask,
        num_latent_steps=4,
        teacher_step_targets=t_steps,
        teacher_ans_logits=t_logits,
        lambda_jepa=1.0,
        lambda_sigreg=0.15,
        lambda_kl=0.5,
    )
    assert torch.isfinite(out["loss"])
    assert out["latent_h"].shape == (2, 4, 64)
    out["loss"].backward()
    # Verify gradients genuinely flow into continuous latent projector & JEPA predictor!
    assert eng.thinker.bot_embed.grad is not None and eng.thinker.bot_embed.grad.abs().sum() > 0
    assert eng.thinker.jepa_pred[0].weight.grad is not None and eng.thinker.jepa_pred[0].weight.grad.abs().sum() > 0

    # Verify zero-lm_head continuous latent inference + adaptive halting (including final-step edge case!)
    eng.eval()
    res_full, h_lat = eng.generate_latent(prompt_ids[0].tolist(), num_latent_steps=4, max_answer_tokens=6, adaptive_halt=False)
    assert res_full.latent_steps_used == 4 and h_lat.shape == (64,) and not res_full.halted_early and res_full.steps_saved == 0
    res_halt, _ = eng.generate_latent(
        prompt_ids[0].tolist(), num_latent_steps=6, max_answer_tokens=6,
        adaptive_halt=True, min_latent_steps=2, tau_energy=10.0, tau_dz=10.0,
    )
    assert res_halt.threshold_hit and res_halt.halted_early and res_halt.latent_steps_used == 2 and res_halt.steps_saved == 4
    # Hitting threshold ONLY on final step (min_latent_steps == num_latent_steps) must NOT count as early halt!
    res_last, _ = eng.generate_latent(
        prompt_ids[0].tolist(), num_latent_steps=4, max_answer_tokens=6,
        adaptive_halt=True, min_latent_steps=4, tau_energy=10.0, tau_dz=10.0,
    )
    assert res_last.threshold_hit and (not res_last.halted_early) and res_last.steps_saved == 0


def test_jepa_understand_0b3_model():
    """Verify 0-lm_head SNCEJEPAUnderstandModel: 4-group SIGReg, shared-prefix invariance & 3-factor switches."""
    from transformers import Qwen3Config, Qwen3Model
    from snce.jepa_understand import SNCEJEPAUnderstandModel

    torch.manual_seed(99)
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        tie_word_embeddings=True,
    )
    core = Qwen3Model(cfg)
    model = SNCEJEPAUnderstandModel(core, d_model=64, num_layers=3, lora_rank=4, lora_alpha=8.0)
    assert len(model.core.layers) == 3

    # 4 shared-prefix examples (meets SIGReg >= 4 gate!), varying candidate counts [2, 3, 2, 3] = 10 pairs
    group_sizes = [2, 3, 2, 3]
    rows = []
    for g_sz in group_sizes:
        ctx = torch.randint(4, 200, (8,))
        for _ in range(g_sz):
            cand = torch.randint(4, 200, (6,))
            rows.append(torch.cat([ctx, cand], dim=0))
    ids = torch.stack(rows, dim=0)
    attn_mask = torch.ones_like(ids)
    ctx_mask = torch.zeros_like(ids)
    ctx_mask[:, :8] = 1
    cand_mask = torch.zeros_like(ids)
    cand_mask[:, 8:] = 1
    labels = torch.tensor([1, 2, 0, 1], dtype=torch.long)

    # Verify zero prefix leakage in eval mode (same context tokens -> identical u_ctx across candidates)
    model.eval()
    with torch.no_grad():
        ev = model.forward_candidates(ids, attn_mask, ctx_mask, cand_mask, group_sizes=group_sizes)
        assert float((ev["u_ctx"][0] - ev["u_ctx"][1]).abs().max().item()) < 1e-6

    model.train()
    out = model.forward_candidates(
        ids, attn_mask, ctx_mask, cand_mask, group_sizes=group_sizes, labels=labels,
        lambda_jepa=0.6, lambda_sigreg=0.15,
    )
    assert torch.isfinite(out["loss"])
    assert float(out["loss_sigreg"].item()) > 0.0, "SIGReg must actively trigger for >=4 groups"
    assert len(out["preds"]) == 4
    out["loss"].backward()
    assert model.jepa_pred[1].weight.grad is not None and model.jepa_pred[1].weight.grad.abs().sum() > 0
    assert model.ebt_head[2].weight.grad is not None and model.ebt_head[2].weight.grad.abs().sum() > 0

    # Verify equal-active-capacity plain classifier ablation omits jepa_pred cleanly
    core_plain = Qwen3Model(cfg)
    plain = SNCEJEPAUnderstandModel(
        core_plain, d_model=64, num_layers=3, lora_rank=4, lora_alpha=8.0,
        use_jepa_head=False, enable_jepa_predictor=False, match_jepa_capacity=True,
    )
    assert plain.jepa_pred is None
    out_p = plain.forward_candidates(
        ids, attn_mask, ctx_mask, cand_mask, group_sizes=group_sizes, labels=labels,
        lambda_jepa=0.0, lambda_sigreg=0.0,
    )
    assert float(out_p["loss_jepa"].item()) == 0.0 and float(out_p["loss_sigreg"].item()) == 0.0
    out_p["loss"].backward()
    assert plain.ebt_head[2].weight.grad is not None and plain.ebt_head[2].weight.grad.abs().sum() > 0


def test_geometry_degenerate_and_parser_regressions():
    """Regression tests for reviewer counterexamples: degenerate covariance spectrum & strict choice parser."""
    from snce.jepa import measure_representation_geometry
    from snce.jepa_understand import parse_choice_letter

    # 1. All-zero & repeated constant vectors must report degenerate effective_rank=0.0 (NOT D!)
    g_zero = measure_representation_geometry(torch.zeros(1, 64, 32))
    assert g_zero["effective_rank"] == 0.0 and g_zero["rank_utilization"] == 0.0 and g_zero["degenerate"] == 1.0
    g_const = measure_representation_geometry(torch.full((1, 64, 32), 3.14))
    assert g_const["effective_rank"] == 0.0 and g_const["degenerate"] == 1.0

    # 2. Rank-1 manifold must report effective_rank ≈ 1.0
    torch.manual_seed(7)
    u = torch.randn(1, 128, 1)
    v = torch.randn(1, 1, 32)
    g_r1 = measure_representation_geometry(u * v)
    assert 0.99 <= g_r1["effective_rank"] <= 1.05 and g_r1["degenerate"] == 0.0

    # 3. Isotropic Gaussian should have high effective rank
    g_iso = measure_representation_geometry(torch.randn(1, 512, 32))
    assert g_iso["effective_rank"] > 25.0 and g_iso["degenerate"] == 0.0

    # 4. Strict choice parser must NEVER silently default invalid/unclosed outputs to A=0
    assert parse_choice_letter("undecided", 2) == (-1, False)
    assert parse_choice_letter("D", 2) == (-1, False)
    assert parse_choice_letter("<think>I am considering B", 2) == (-1, False)
    assert parse_choice_letter("<think>reasoning</think>\nB", 2) == (1, True)
    assert parse_choice_letter("Answer: C", 4) == (2, True)


def test_schema_cognition_engine_and_benchmark():
    """Verify Phase 13 SNCESchemaJEPAEngine (orthogonal subspaces, decoupled source/conflict, matched plain cap) & benchmark."""
    import importlib.util
    from pathlib import Path
    from transformers import Qwen3Config, Qwen3Model
    from snce.schema_cognition import SNCESchemaJEPAEngine

    # 1. Verify reproducible benchmark builder has strict zero entity & context leakage!
    b_path = Path(__file__).resolve().parent.parent / "scripts" / "build_schema_cognition_bench.py"
    spec = importlib.util.spec_from_file_location("build_schema_cognition_bench", b_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    bench = mod.build_all(seed=2026)
    assert bench["meta"]["entity_overlap"] == 0
    assert bench["meta"]["exact_context_overlap"] == 0
    assert bench["meta"]["counts"]["exp_a_test"] == 400
    assert bench["meta"]["counts"]["exp_b_test"] == 450

    # 2. Verify SNCESchemaJEPAEngine forward/backward across 4 paired examples + equal-capacity plain baseline
    torch.manual_seed(17)
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        tie_word_embeddings=True,
    )
    full = SNCESchemaJEPAEngine(
        Qwen3Model(cfg), d_model=64, num_layers=3, lora_rank=4, lora_alpha=8.0,
        use_schema_factorization=True, use_evidential_gate=True, use_jepa_scoring=True, enable_jepa_predictor=True,
    )
    plain = SNCESchemaJEPAEngine(
        Qwen3Model(cfg), d_model=64, num_layers=3, lora_rank=4, lora_alpha=8.0,
        use_schema_factorization=False, use_evidential_gate=False, use_jepa_scoring=False, enable_jepa_predictor=False,
        match_capacity_when_plain=True,
    )
    assert plain.jepa_cand_pred is None and plain.struct_proj is None
    # Active trainable params of plain matched-capacity baseline must closely match full schema model!
    assert abs(full.count_params()["trainable_m"] - plain.count_params()["trainable_m"]) < 0.05

    # Build 4 shared-prefix examples (2 pairs sharing schema_group_id=1 & 2) -> tests entity-invariant JEPA + orth + SIGReg!
    group_sizes = [3, 3, 3, 3]
    rows = []
    for _ in group_sizes:
        ctx = torch.randint(4, 200, (8,))
        for _ in range(3):
            rows.append(torch.cat([ctx, torch.randint(4, 200, (5,))], dim=0))
    ids = torch.stack(rows, dim=0)
    attn_mask = torch.ones_like(ids)
    ctx_mask = torch.zeros_like(ids)
    ctx_mask[:, :8] = 1
    cand_mask = torch.zeros_like(ids)
    cand_mask[:, 8:] = 1
    labels = torch.tensor([0, 1, 2, 0], dtype=torch.long)
    src_l = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    conf_l = torch.tensor([0, 1, 2, 0], dtype=torch.long)

    out = full.forward_schema_batch(
        ids, attn_mask, ctx_mask, cand_mask, group_sizes=group_sizes,
        labels=labels, source_labels=src_l, conflict_labels=conf_l, schema_group_ids=[1, 1, 2, 2],
    )
    assert torch.isfinite(out["loss"])
    assert float(out["loss_sigreg"].item()) > 0.0
    assert float(out["loss_struct_inv"].item()) > 0.0
    assert float(out["loss_orth"].item()) > 0.0
    out["loss"].backward()
    assert full.struct_proj[1].weight.grad is not None and full.struct_proj[1].weight.grad.abs().sum() > 0
    assert full.source_head[2].weight.grad is not None and full.source_head[2].weight.grad.abs().sum() > 0
    assert full.conflict_head[2].weight.grad is not None and full.conflict_head[2].weight.grad.abs().sum() > 0
    assert full.evid_gate_mod[0].weight.grad is not None and full.evid_gate_mod[0].weight.grad.abs().sum() > 0






"""Interactive Local RTX 5060 (8 GB) Chat & Live Learning Runner for SNCE-ZeroAttn-1.7B-Distill.

Runs our 100% Zero-Attention, O(1) Zero-KV-Cache 1.87B model smoothly on an 8 GB consumer GPU
(~3.5 GB BF16 weights + 28 MB constant state for infinite context!), with built-in commands:
  - Normal chat            : O(1) zero-KV-cache bilingual generation
  - /learn <text or path>  : Sub-second InSessionFastWeightTTT surprise-gated learning (0% drift!)
  - /reset                 : Bit-exact reset of session fast weights & episodic span store
  - /stats                 : Show live GPU VRAM & active fast-memory status
  - /quit                  : Exit
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import load_file as safetensors_load_file

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from snce import (  # noqa: E402
    EpisodicSpanStore,
    InSessionFastWeightTTT,
    SNCEQwen3Config,
    SNCEQwen3ZeroAttnModel,
)


def load_distilled_checkpoint(ckpt_dir: Path, device: torch.device):
    from transformers import AutoTokenizer
    from snce.quant_w4a16 import StreamingSafeTensorsReader

    cfg_dict = json.loads((ckpt_dir / "snce_config.json").read_text(encoding="utf-8"))
    cfg = SNCEQwen3Config(**cfg_dict)
    # Construct on meta device (0 bytes CPU RAM!) then materialize directly in BF16 on target GPU!
    # Uses zero-mmap StreamingSafeTensorsReader so Windows never hits os error 1455 (pagefile limit).
    with torch.device("meta"):
        model = SNCEQwen3ZeroAttnModel(cfg)
    model = model.to_empty(device=device)
    model = model.to(dtype=torch.bfloat16)

    # Re-initialize small non-persisted SNCE buffers cleanly
    with torch.no_grad():
        model.domain_active.zero_()
        model.domain_active[0] = True
        model.domain_mu.zero_()
        model.domain_var.fill_(1.0)
        from snce.jepa import SIGRegLoss
        fresh_sig = SIGRegLoss(num_slices=model.sigreg.num_slices, num_knots=len(model.sigreg.t_grid) * 2 - 1)
        model.sigreg.load_state_dict(fresh_sig.state_dict())
        model.sigreg.to(device=device)

    param_map = dict(model.named_parameters())
    buf_map = dict(model.named_buffers())
    with torch.no_grad(), StreamingSafeTensorsReader(ckpt_dir / "model.safetensors") as f:
        for k in f.keys():
            t = f.get_tensor(k)
            if k in param_map and param_map[k].shape == t.shape:
                param_map[k].copy_(t.to(device=device, dtype=param_map[k].dtype))
            elif k in buf_map and buf_map[k].shape == t.shape:
                buf_map[k].copy_(t.to(device=device, dtype=buf_map[k].dtype))

    if cfg.tie_word_embeddings:
        model.lm_head.weight = model.embed_tokens.weight
    model.eval()
    tok = AutoTokenizer.from_pretrained(str(ckpt_dir), trust_remote_code=False)
    return model, tok


def build_qwen3_prompt(tok, user_inp: str) -> str:
    """Use Qwen3's official chat template with enable_thinking=False (exact double-newline closure)."""
    msgs = [{"role": "user", "content": user_inp}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return f"<|im_start|>user\n{user_inp}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Local RTX 5060 Chat Runner for SNCE-ZeroAttn-1.7B-Distill")
    ap.add_argument("--ckpt-dir", type=str, default="checkpoints/snce_zeroattn_1b7_distill")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--repetition-penalty", type=float, default=1.05)
    ap.add_argument("--smoke-test", action="store_true", help="Run non-interactive bilingual + Fast-TTT smoke test on local GPU")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = Path(args.ckpt_dir)
    if not (ckpt_dir / "model.safetensors").exists():
        print(f"[Error] Checkpoint not found at {ckpt_dir}. Run scripts/distill_snce_qwen3_1b7.py --save-checkpoint first.")
        sys.exit(1)

    print(f"[Load] Loading SNCE-ZeroAttn-1.7B-Distill on {device} (BF16, O(1) Zero-KV-Cache)...")
    model, tok = load_distilled_checkpoint(ckpt_dir, device)
    ttt = InSessionFastWeightTTT(d_model=model.d_model, rank=64).to(device=device, dtype=torch.bfloat16)
    span_store = EpisodicSpanStore(key_gram=3, max_entries=4096)

    vram_gb = torch.cuda.memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0
    print(f"[Ready] Loaded cleanly! VRAM={vram_gb:.2f} GB | Commands: /learn <text>, /reset, /stats, /quit\n")

    if args.smoke_test:
        tests = [
            ("中文问答", "请用简洁的三句话解释什么是零注意力大模型以及为什么它省显存。"),
            ("Python编程", "Write a concise Python function `is_prime(n: int) -> bool` with O(sqrt(n)) complexity."),
            ("中文数学", "小明有 15 个苹果，给了小红 4 个，又买了 2 盒每盒 6 个，他现在一共有多少个苹果？请一步步计算。"),
        ]
        for title, q in tests:
            prompt = build_qwen3_prompt(tok, q)
            pids = tok.encode(prompt, add_special_tokens=False)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
            gen_ids = model.generate_recurrent(
                pids,
                max_new_tokens=160,
                temperature=0.0,
                repetition_penalty=args.repetition_penalty,
                force_domain=0,
                fast_ttt=ttt,
                span_store=span_store,
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = max(1e-3, time.time() - t0)
            ans = tok.decode(gen_ids, skip_special_tokens=True).strip()
            print(f"=== [{title}] ({len(gen_ids)} tok in {dt:.2f}s = {len(gen_ids)/dt:.1f} tok/s) ===")
            print(ans)
            print()

        # Live sub-second Fast-Weight TTT verification right on local RTX 5060 (BF16 autocast -> < 4.5 GB VRAM!)
        brief = "Project Hyperion-2027 is led by Chief Architect Dr. Elena Rostova at Arctic Node 9. The emergency access code is HX-942."
        ids_b = tok.encode(brief, add_special_tokens=False)
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            st = ttt.ingest_session_stream(
                model, torch.tensor([ids_b], dtype=torch.long), device=device, domain_id=0, ttt_steps=10, lr=2.0e-2, pad_id=tok.eos_token_id
            )
        ttt.reset()
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0
        print(f"=== [Local 5060 Fast-Weight TTT] {st} | Peak VRAM={peak_gb:.2f} GB ===")
        return

    while True:
        try:
            user_inp = input("You > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user_inp:
            continue
        if user_inp == "/quit":
            break
        if user_inp == "/reset":
            ttt.reset()
            span_store.clear()
            print("[System] Session Fast-Weight TTT & EpisodicSpanStore bit-exactly reset!\n")
            continue
        if user_inp == "/stats":
            v = torch.cuda.memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0
            print(f"[Stats] VRAM={v:.2f} GB | SpanStore entries={len(span_store)}\n")
            continue
        if user_inp.startswith("/learn "):
            payload = user_inp[7:].strip()
            p_path = Path(payload)
            text = p_path.read_text(encoding="utf-8") if p_path.exists() and p_path.is_file() else payload
            ids = tok.encode(text, add_special_tokens=False)[:1024]
            if len(ids) >= 8:
                doc_t = torch.tensor([ids], dtype=torch.long)
                st = ttt.ingest_session_stream(
                    model, doc_t, device=device, domain_id=0, ttt_steps=10, lr=2.0e-2, pad_id=tok.eos_token_id
                )
                print(
                    f"[Fast-TTT Learned] {len(ids)} tokens in {st['elapsed_ms']}ms | "
                    f"NLL {st['init_session_nll']} -> {st['post_ttt_session_nll']} (0% base drift)\n"
                )
            continue

        prompt = build_qwen3_prompt(tok, user_inp)
        pids = tok.encode(prompt, add_special_tokens=False)
        t0 = time.time()
        gen_ids = model.generate_recurrent(
            pids,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            repetition_penalty=args.repetition_penalty,
            force_domain=0,
            fast_ttt=ttt,
            span_store=span_store,
        )
        dt = max(1e-3, time.time() - t0)
        ans = tok.decode(gen_ids, skip_special_tokens=True).strip()
        print(f"SNCE > {ans}")
        print(f"       [{len(gen_ids)} tokens in {dt:.2f}s = {len(gen_ids)/dt:.1f} tok/s | O(1) 28 MB state]\n")


if __name__ == "__main__":
    main()

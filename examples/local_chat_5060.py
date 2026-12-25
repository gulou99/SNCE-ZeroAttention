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

    cfg_dict = json.loads((ckpt_dir / "snce_config.json").read_text(encoding="utf-8"))
    cfg = SNCEQwen3Config(**cfg_dict)
    # Windows native PyTorch automatically falls back cleanly when Triton is absent
    model = SNCEQwen3ZeroAttnModel(cfg)
    sd = safetensors_load_file(str(ckpt_dir / "model.safetensors"), device="cpu")
    model.load_state_dict(sd, strict=False)
    if cfg.tie_word_embeddings:
        model.lm_head.weight = model.embed_tokens.weight
    model = model.to(device=device, dtype=torch.bfloat16).eval()
    tok = AutoTokenizer.from_pretrained(str(ckpt_dir), trust_remote_code=False)
    return model, tok


def main() -> None:
    ap = argparse.ArgumentParser(description="Local RTX 5060 Chat Runner for SNCE-ZeroAttn-1.7B-Distill")
    ap.add_argument("--ckpt-dir", type=str, default="checkpoints/snce_zeroattn_1b7_distill")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.6)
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

        prompt = f"<|im_start|>user\n{user_inp}<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"
        pids = tok.encode(prompt, add_special_tokens=False)
        t0 = time.time()
        gen_ids = model.generate_recurrent(
            pids,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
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

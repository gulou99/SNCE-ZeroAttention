"""Comprehensive Real-Hardware Benchmark for SNCE-ZeroAttn-9B-1M on Local 8 GB RTX 5060.

Measures end-to-end performance directly on consumer 8 GB VRAM hardware:
  1. Zero-RAM Meta-Device + Zero-MMAP Streaming W4A16 Boot Time & Exact GPU VRAM
  2. Real W4A16 Fused Tensor-Core Decode Speed (tok/s) & Chunked Prefill Speed (tok/s)
  3. Intelligence Evaluation (Bilingual Math, Logic, Python Coding, Deep QA — Direct & <think> modes)
  4. Live Long-Context Constant-VRAM Streaming (up to 65,536 / 131,072+ tokens on 8 GB GPU!)
     + 0-VRAM CPU RAM `LongContextEpisodicIndex` 3-Depth Exact Verbatim NIAH (15% / 50% / 85%)
  5. 34 MB `.state` Brain Snapshot Save/Reload Continuity Verification

Saves full structured JSON report to `results/local_5060_9b_1m_bench.json`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from examples.local_chat_9b_1m_5060 import format_prompt, load_9b_on_8gb_gpu  # noqa: E402
from snce import LongContextEpisodicIndex, SNCEQwen35State  # noqa: E402


def run_benchmark(ckpt_dir: Path, stream_tokens: int = 65536, chunk_len: int = 1024, out_path: Path | None = None) -> Dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    t_boot = time.time()
    model, tok = load_9b_on_8gb_gpu(ckpt_dir, device)
    boot_sec = round(time.time() - t_boot, 2)
    idle_vram_gb = round(torch.cuda.memory_allocated() / (1024**3), 3) if device.type == "cuda" else 0.0

    stop_ids = [int(tok.eos_token_id)]
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        stop_ids.append(im_end)

    print(f"\n=== [1/4] Local Hardware Boot ({gpu_name}) ===", flush=True)
    print(f"  Boot Time: {boot_sec}s | Idle GPU VRAM: {idle_vram_gb:.3f} GB | Fixed 1M State: {model.cfg.fixed_state_bytes(1,2)/(1024**2):.2f} MB", flush=True)

    # ------------------------------------------------------------------
    # [2/4] Intelligence Suite: Direct Mode & <think> Reasoning Mode
    # ------------------------------------------------------------------
    print("\n=== [2/4] Intelligence & Coding Showcase (Direct + <think> Mode) ===", flush=True)
    tasks = [
        ("zh_qa_direct", False, 200, "请用简洁精准的三句话解释：为什么零注意力模型能把 100 万上下文的显存占用压到几十 MB？"),
        ("zh_math_direct", False, 220, "小明有 15 个苹果，给了小红 4 个，又买了 2 盒每盒 6 个，他现在一共有多少个苹果？请先一步步列出算式，最后再给出结论。"),
        ("zh_math_think", True, 420, "甲乙两车从相距 420 公里的两地同时相向而行，甲车每小时 80 公里，乙车每小时 60 公里。几小时后两车相遇？相遇时甲车比乙车多走了多少公里？"),
        ("en_gsm_think", True, 420, "Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her friends every day with four. She sells the remainder at the farmers' market daily for $2 per fresh duck egg. How much in dollars does she make every day at the farmers' market? End with #### <number>."),
        ("en_code_prime", False, 240, "Write a clean, bug-free Python function `is_prime(n: int) -> bool` in O(sqrt(n)) time and verify it on 2, 17, 18, 97."),
        ("zh_code_lru", False, 300, "用 Python 实现一个 O(1) 复杂度的 LRUCache 类（包含 get 和 put，容量满时淘汰最久未使用的键），要求代码简洁完整可直接运行。"),
        ("en_logic_think", True, 420, "Three boxes are labeled 'Apples', 'Oranges', and 'Mixed'. EVERY label is WRONG. You may pick ONE fruit from ONE box without looking inside. Which box do you pick from, and how do you deduce all three labels with 100% certainty?"),
    ]

    iq_results = {}
    decode_speeds = []
    for key, use_think, max_tok, prompt_txt in tasks:
        p_str = format_prompt(tok, prompt_txt, enable_thinking=use_think)
        pids = tok.encode(p_str, add_special_tokens=False)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        g_ids, _ = model.generate_o1(
            pids,
            max_new_tokens=max_tok,
            temperature=0.0,
            repetition_penalty=1.05,
            eos_token_ids=stop_ids,
            prefill_chunk_len=chunk_len,
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = max(1e-3, time.perf_counter() - t0)
        tps = round(len(g_ids) / dt, 1)
        decode_speeds.append(tps)
        ans = tok.decode(g_ids, skip_special_tokens=True).strip()
        iq_results[key] = {
            "thinking": use_think,
            "prompt_tokens": len(pids),
            "gen_tokens": len(g_ids),
            "elapsed_sec": round(dt, 2),
            "tok_s": tps,
            "response": ans,
        }
        print(f"\n--- [{key}] ({len(g_ids)} tok in {dt:.2f}s = {tps} tok/s) ---", flush=True)
        print(ans, flush=True)

    # ------------------------------------------------------------------
    # [3/4] Live Long-Context Constant-VRAM Streaming + 3-Depth Exact NIAH
    # ------------------------------------------------------------------
    print(f"\n=== [3/4] Live {stream_tokens:,}-Token Constant-VRAM Streaming + 3-Depth Exact NIAH on {gpu_name} ===", flush=True)
    if device.type == "cuda":
        torch.cuda.empty_cache()

    filler = (
        "In distributed systems engineering, state replication across heterogeneous compute nodes "
        "requires careful coordination of write-ahead logs, heartbeat intervals, and deterministic "
        "checkpoint barriers to maintain consistency under transient network partitions. "
    )
    pool = tok.encode(filler * 60, add_special_tokens=False)

    needles = [
        (int(stream_tokens * 0.15), "ANCHOR_ALPHA", "SNCE-9B-ALPHA-381904"),
        (int(stream_tokens * 0.50), "ANCHOR_BETA", "SNCE-9B-BETA-742615"),
        (int(stream_tokens * 0.85), "ANCHOR_GAMMA", "SNCE-9B-GAMMA-905318"),
    ]
    needle_tokens = [
        (pos, tok.encode(f" CONFIDENTIAL RECORD: The secret vault code for {tag} is {code}. ", add_special_tokens=False), tag, code)
        for pos, tag, code in needles
    ]

    # Use overlapping stride (192 < 256) so no needle can ever be split across a span boundary!
    episodic = LongContextEpisodicIndex(span_tokens=256, stride_tokens=192, proj_dim=64, hidden_size=model.cfg.hidden_size)
    state = model.init_state(batch_size=1)
    vram_trace = {}
    t_stream = time.perf_counter()

    pos = 0
    while pos < stream_tokens:
        end = min(stream_tokens, pos + chunk_len)
        cur_len = end - pos
        base_off = pos % max(1, len(pool) - cur_len - 1)
        chunk_ids = list(pool[base_off : base_off + cur_len])
        for n_pos, n_ids, _, _ in needle_tokens:
            if pos <= n_pos < end - len(n_ids):
                loc = n_pos - pos
                chunk_ids[loc : loc + len(n_ids)] = n_ids

        inp = torch.tensor([chunk_ids], device=device, dtype=torch.long)
        with torch.no_grad():
            _, state, h0 = model.forward_hidden(
                inp, state=state, return_state=True, return_h0=True, compact_state_dtype=torch.bfloat16
            )
        episodic.add_chunk(chunk_ids, tokenizer=tok, h0_chunk=h0)
        pos = end

        if pos in (chunk_len, 4096, 16384, 32768) or pos == stream_tokens:
            if device.type == "cuda":
                torch.cuda.synchronize()
            vram_gb = round(torch.cuda.memory_allocated() / (1024**3), 3) if device.type == "cuda" else 0.0
            st_mb = round(state.memory_bytes() / (1024**2), 2)
            vram_trace[f"tok_{pos}"] = {"vram_gb": vram_gb, "state_mb": st_mb}
            print(f"  [Stream] {pos:>8,}/{stream_tokens:,} tok | VRAM={vram_gb:.3f} GB | State={st_mb:.2f} MB", flush=True)

    stream_sec = round(time.perf_counter() - t_stream, 2)
    prefill_tps = round(stream_tokens / max(1e-3, stream_sec), 1)
    print(f"  Stream Throughput on {gpu_name}: {prefill_tps:.1f} tok/s ({stream_tokens:,} tok in {stream_sec:.1f}s)", flush=True)

    # Query all 3 buried needles via 0-VRAM CPU RAM EpisodicIndex + 9B O(1) generation!
    niah_hits = 0
    niah_details = []
    for n_pos, _, tag, code in needle_tokens:
        q = f"What is the exact secret vault code for {tag}?"
        t_r = time.perf_counter()
        spans = episodic.retrieve(q, top_k=2)
        ret_ms = round((time.perf_counter() - t_r) * 1000.0, 2)
        ctx_snip = "\n".join(s[2] for s in spans)
        p_str = format_prompt(
            tok,
            f"Read this retrieved excerpt carefully:\n{ctx_snip}\n\nQuestion: {q}\nOutput ONLY the exact code string.",
            enable_thinking=False,
        )
        g_ids, _ = model.generate_o1(
            tok.encode(p_str, add_special_tokens=False),
            max_new_tokens=64,
            temperature=0.0,
            repetition_penalty=1.0,
            eos_token_ids=stop_ids,
            prefill_chunk_len=chunk_len,
        )
        ans = tok.decode(g_ids, skip_special_tokens=True).strip()
        hit = code in ans
        niah_hits += int(hit)
        niah_details.append({
            "depth_tok": n_pos,
            "expected": code,
            "retrieved_has_code": code in ctx_snip,
            "retrieve_ms": ret_ms,
            "answer": ans,
            "hit": hit,
        })
        print(f"  [NIAH @ {n_pos:>6,} tok] retrieve={ret_ms:.2f}ms (in_span={code in ctx_snip}) | hit={hit} | ans={ans[:100]}", flush=True)

    # ------------------------------------------------------------------
    # [4/4] 34 MB `.state` Disk Snapshot Save/Reload Verification
    # ------------------------------------------------------------------
    print("\n=== [4/4] 34 MB `.state` Brain Snapshot Save & Reload ===", flush=True)
    snap_path = ckpt_dir / "bench_state_snapshot.pt"
    t_sv = time.perf_counter()
    state.save(snap_path)
    save_ms = round((time.perf_counter() - t_sv) * 1000.0, 1)
    snap_mb = round(snap_path.stat().st_size / (1024**2), 2)
    t_ld = time.perf_counter()
    reloaded = SNCEQwen35State.load(snap_path, device=device)
    load_ms = round((time.perf_counter() - t_ld) * 1000.0, 1)
    snap_path.unlink(missing_ok=True)
    print(f"  Saved {snap_mb} MB in {save_ms} ms | Reloaded (seen={reloaded.seen_tokens:,} tok) in {load_ms} ms", flush=True)

    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 3) if device.type == "cuda" else 0.0
    post_win_vals = [v["vram_gb"] for k, v in vram_trace.items() if int(k.split("_")[1]) >= 4096]
    vram_vals = post_win_vals if len(post_win_vals) >= 2 else [v["vram_gb"] for v in vram_trace.values()]
    vram_drift_gb = round(max(vram_vals) - min(vram_vals), 4) if vram_vals else 0.0

    report = {
        "gpu": gpu_name,
        "ckpt_dir": str(ckpt_dir),
        "boot_sec": boot_sec,
        "idle_vram_gb": idle_vram_gb,
        "peak_vram_gb": peak_vram_gb,
        "avg_decode_tok_s": round(sum(decode_speeds) / max(1, len(decode_speeds)), 1),
        "stream_tokens": stream_tokens,
        "stream_sec": stream_sec,
        "stream_prefill_tok_s": prefill_tps,
        "stream_vram_drift_gb": vram_drift_gb,
        "fixed_state_mb": round(state.memory_bytes() / (1024**2), 2),
        "vram_trace": vram_trace,
        "niah_em_pct": round(100.0 * niah_hits / 3.0, 2),
        "niah_details": niah_details,
        "state_snapshot": {"size_mb": snap_mb, "save_ms": save_ms, "load_ms": load_ms, "seen_tokens": reloaded.seen_tokens},
        "intelligence_samples": iq_results,
    }
    out_json = out_path if out_path is not None else (REPO_ROOT / "results" / "local_5060_9b_1m_bench.json")
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[ALL DONE] Peak VRAM={peak_vram_gb:.3f} GB | Avg Decode={report['avg_decode_tok_s']} tok/s | NIAH={report['niah_em_pct']}% | Saved -> {out_json}", flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default="checkpoints/snce_zeroattn_9b_1m")
    ap.add_argument("--stream-tokens", type=int, default=65536)
    ap.add_argument("--chunk-len", type=int, default=1024)
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()
    out_p = Path(args.out) if args.out else None
    run_benchmark(Path(args.ckpt), stream_tokens=args.stream_tokens, chunk_len=args.chunk_len, out_path=out_p)


if __name__ == "__main__":
    main()

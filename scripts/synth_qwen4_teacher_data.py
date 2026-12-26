"""Synthesize High-IQ & Long-Context SeqKD Distillation Data from Frontier `qwen4-35b-a3b-abliterated`.

Uses the OpenAI-compatible `/chat/completions` endpoint (configured via `EXTERNAL_API_BASE`
and `EXTERNAL_API_KEY` environment variables — zero credentials hardcoded!) to generate rich,
bilingual (EN + ZH) reasoning, coding, long-context multi-hop retrieval, and science trajectories
carrying both `reasoning_content` (thinking trace) and `content` (final answer) in exact
Qwen3.5/Qwen4 248K-vocab lineage format.

Usage:
    $env:EXTERNAL_API_BASE = "http://.../api/external/v1"
    $env:EXTERNAL_API_KEY  = "sk-..."
    python scripts/synth_qwen4_teacher_data.py --num-samples 240 --workers 6 --out data/qwen4_35b_teacher_distill.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple


def build_prompt_bank(num_samples: int, seed: int = 42) -> List[Tuple[str, str, int]]:
    """Build diverse high-IQ prompt bank: (category, prompt_text, max_tokens)."""
    rng = random.Random(seed)
    prompts: List[Tuple[str, str, int]] = []

    # 1. Hard Math & Logic (EN + ZH)
    math_templates = [
        lambda r: (
            "math_en",
            f"A factory produces {r.randint(120, 480)} widgets on Monday. Each subsequent day through Friday, "
            f"production increases by {r.randint(15, 45)} widgets over the previous day, except Thursday when a "
            f"{r.randint(10, 25)}% power cut reduces that day's output (rounded to the nearest integer). "
            f"Each widget costs ${r.randint(3, 9)} to make and sells for ${r.randint(12, 24)}. "
            f"Calculate total 5-day profit step by step and end with `#### <number>`.",
            900,
        ),
        lambda r: (
            "math_zh",
            f"甲乙两车同时从相距 {r.randint(360, 960)} 公里的 A、B 两城相向而行。甲车时速 {r.randint(65, 110)} 公里，"
            f"乙车时速 {r.randint(55, 95)} 公里。出发 {r.randint(1, 3)} 小时后甲车因故停车检修 {r.randint(20, 45)} 分钟，"
            f"随后以原速的 1.2 倍继续行驶。请问两车从出发到相遇一共用了多少小时（保留两位小数）？请给出清晰步骤。",
            900,
        ),
        lambda r: (
            "math_prob",
            f"An urn contains {r.randint(4, 9)} red balls, {r.randint(3, 8)} blue balls, and {r.randint(2, 6)} green balls. "
            f"Three balls are drawn sequentially WITHOUT replacement. Compute the exact probability (as a simplified fraction) "
            f"that at least two balls share the same color, and verify using complementary counting.",
            900,
        ),
        lambda r: (
            "math_nt",
            f"Find all positive integers n <= {r.randint(150, 400)} such that n ≡ {r.randint(1, 5)} (mod {r.randint(6, 9)}) "
            f"and n ≡ {r.randint(1, 6)} (mod {r.randint(7, 11)}). Explain using the Chinese Remainder Theorem and count how many solutions exist.",
            900,
        ),
    ]

    # 2. Algorithms, Systems & Python/CUDA Coding (EN + ZH)
    code_topics = [
        ("code_py", "Implement a thread-safe LRU cache with TTL expiration in Python without external libraries, include O(1) get/put analysis and unit tests."),
        ("code_py", "用 Python 实现一个支持通配符 `*` 和 `?` 的动态规划正则匹配器，并给出滚动数组优化至 O(N) 空间的版本与边界用例。"),
        ("code_sys", "Write a PyTorch custom `autograd.Function` implementing chunked causal linear recurrence with state checkpointing, explaining forward and reverse-mode gradient flow."),
        ("code_algo", "Implement Dijkstra's shortest path and A* search on a weighted 2D grid with diagonal obstacles in Python, comparing expanded node counts."),
        ("code_zh", "用 Python 实现一个轻量级 B+ 树（支持插入、范围查询、分裂），并用中文解释为什么数据库索引选择 B+ 树而非红黑树。"),
        ("code_py", "Write an async Python rate-limited HTTP fetcher using `asyncio.Semaphore` and exponential backoff with jitter, handling timeouts and retries cleanly."),
        ("code_sql", "设计一个高并发秒杀系统的 PostgreSQL 表结构与防超卖事务 SQL，分析悲观锁、乐观锁与 Redis+Lua 预扣库存的优劣。"),
        ("code_ml", "Implement Group-128 asymmetric INT4 quantization and dequantization in pure PyTorch, compute quantization SNR on a random linear layer, and explain outlier channels."),
        ("code_py", "Write a deterministic topological sort (Kahn's algorithm) that detects cycles and returns the exact cycle path if one exists."),
        ("code_zh", "用 Python 写一个流式分块 BM25 + 向量混合检索引擎，支持百万级 Token 文档零显存检索，解释 IDF 权重设计。"),
        ("code_algo", "Implement a lock-free ring buffer design in C++20 using `std::atomic` acquire/release memory ordering and explain why `memory_order_relaxed` fails on the consumer index."),
        ("code_py", "Write a concise Python parser and evaluator for arithmetic expressions with parentheses, unary minus, exponentiation (right-associative), and variable bindings using recursive descent."),
    ]

    # 3. Long-Context Multi-Needle & Cross-Section Reasoning (trains the 8 newly linearized global routing layers!)
    cities = ["Zurich", "Kyoto", "Reykjavik", "Shenzhen", "Montreal", "Oslo", "Tallinn", "Fukuoka", "Munich", "Austin"]
    codenames = ["AETHER", "HELIOS", "KRONOS", "VORTEX", "SOLARIS", "NEXUS", "POLARIS", "ZENITH", "ORION", "QUASAR"]
    domains = ["Cryogenic Photonics", "Linear State-Space Compilers", "Solid-State Batteries", "Autonomous Subsea Robotics", "Zero-Knowledge Proofs", "Biodegradable Aerogels"]

    def make_long_context_prompt(r: random.Random) -> Tuple[str, str, int]:
        n_sections = r.randint(10, 16)
        target_a = r.randint(1, n_sections // 2)
        target_b = r.randint(n_sections // 2 + 1, n_sections)
        city_a, city_b = r.sample(cities, 2)
        code_a, code_b = r.sample(codenames, 2)
        budget_a = r.randint(12, 85)
        budget_b = r.randint(14, 92)
        key_a = f"{code_a}-{r.randint(1000, 9999)}"
        key_b = f"{code_b}-{r.randint(1000, 9999)}"

        sections = []
        for s_idx in range(1, n_sections + 1):
            dom = r.choice(domains)
            if s_idx == target_a:
                sec = (
                    f"[Section {s_idx:02d} — Regional Audit {city_a}]\n"
                    f"Division {dom} operates facility {key_a} in {city_a}. "
                    f"Approved Q4 capital allocation is ${budget_a}M with a hard thermal envelope of {r.randint(180, 320)}W. "
                    f"Backup relay synchronization runs every {r.randint(4, 16)} hours across redundant optical rings."
                )
            elif s_idx == target_b:
                sec = (
                    f"[Section {s_idx:02d} — Regional Audit {city_b}]\n"
                    f"Division {dom} oversees sister site {key_b} in {city_b}, which receives ${budget_b}M in Q4 funding "
                    f"and is explicitly paired with {key_a} for cross-continent failover testing. "
                    f"Peak telemetry latency recorded during stress rehearsal was {r.randint(11, 48)}ms."
                )
            else:
                noise_code = f"{r.choice(codenames)}-{r.randint(1000, 9999)}"
                sec = (
                    f"[Section {s_idx:02d} — Routine Telemetry Log]\n"
                    f"Unit {noise_code} under {dom} completed nominal calibration cycles in sector {r.randint(1, 99)}. "
                    f"Ambient pressure held at {r.uniform(99.1, 102.4):.1f} kPa, coolant flow rate remained steady at "
                    f"{r.uniform(12.0, 28.5):.1f} L/min, and quarterly depreciation reserve stayed at ${r.randint(5, 40)}M "
                    f"without triggering anomaly escalations or cross-site failover alerts."
                )
            sections.append(sec)

        doc = "\n\n".join(sections)
        if r.random() < 0.5:
            q = (
                f"Read the full multi-section audit report below carefully:\n\n{doc}\n\n"
                f"Question: Identify the two facilities paired for cross-continent failover testing, state each facility's "
                f"exact ID code, city, individual Q4 budget, and compute their combined Q4 budget in millions."
            )
            return ("long_ctx_en", q, 700)
        else:
            q = (
                f"请仔细阅读下方多章节审计报告：\n\n{doc}\n\n"
                f"问题：找出负责跨洲容灾切换测试（cross-continent failover testing）的两个站点，准确列出它们各自的编号、所在城市、"
                f"各自 Q4 预算，并计算两个站点的 Q4 联合总预算。"
            )
            return ("long_ctx_zh", q, 700)

    # 4. Deep Science, Architecture & Bilingual Reasoning
    deep_qa_topics = [
        ("science_zh", "从信息论与统计物理角度深度对比 Softmax Attention、Gated DeltaNet（线性递归）与外部情节记忆检索在 100 万 Token 长上下文中的容量边界与互补机制。"),
        ("science_en", "Explain mathematically why orthogonal Householder reflections (beta in (0, 2]) in DeltaProduct enable modeling non-Abelian state-tracking groups like S_5, whereas pure positive-decay SSMs (Mamba/GLA) cannot."),
        ("science_zh", "详细解释大模型量化中的 AWQ、GPTQ 与 Group-128 非对称 W4A16 各自如何处理激活离群值（outlier channels），以及在 8GB 消费级显卡部署 9B 模型时的工程取舍。"),
        ("science_en", "Compare RoPE (Rotary Position Embeddings), partial RoPE (factor 0.25), and NoPE / causal depthwise convolution in hybrid linear-attention models for length generalization from 4K to 1M tokens."),
        ("reason_zh", "如果一个人在完全封闭的电梯里看到体重秤示数突然变小了 15%，请列出所有可能的运动学状态（加速度方向、速度方向组合），并用牛顿第二定律严密推导。"),
        ("reason_en", "A distributed key-value store uses Raft consensus across 5 nodes. Walk through step-by-step what happens during a 3-vs-2 network partition when a client writes to the minority leader and another writes to the majority leader, then the partition heals."),
        ("science_zh", "请从认知心理学图式理论（Bartlett Schema Theory）与神经科学互补学习系统（CLS：海马体快速编码 + 新皮层慢速巩固）的角度，解释为什么大模型持续学习容易灾难性遗忘以及该如何设计零遗忘架构。"),
        ("science_en", "Explain why standard KL divergence distillation on a 248,320-token vocabulary creates massive HBM memory spikes and derive the exact algebra for chunked-token KL loss with identical gradients."),
    ]

    # Assemble balanced mix summing to `num_samples`
    # Target mix: 35% long-context cross-section reasoning, 25% hard math, 25% coding/systems, 15% deep science/QA
    n_long = int(num_samples * 0.35)
    n_math = int(num_samples * 0.25)
    n_code = int(num_samples * 0.25)
    n_deep = max(1, num_samples - n_long - n_math - n_code)

    for _ in range(n_long):
        prompts.append(make_long_context_prompt(rng))
    for i in range(n_math):
        prompts.append(math_templates[i % len(math_templates)](rng))
    for i in range(n_code):
        cat, base_q = code_topics[i % len(code_topics)]
        variant = "" if i < len(code_topics) else f" (Provide an alternative clean implementation variant #{i // len(code_topics) + 1} focusing on edge-case robustness.)"
        prompts.append((cat, base_q + variant, 1024))
    for i in range(n_deep):
        cat, base_q = deep_qa_topics[i % len(deep_qa_topics)]
        variant = "" if i < len(deep_qa_topics) else f" (Include a concrete numerical walkthrough #{i // len(deep_qa_topics) + 1}.)"
        prompts.append((cat, base_q + variant, 950))

    rng.shuffle(prompts)
    return prompts[:num_samples]


def call_qwen4(
    api_base: str,
    api_key: str,
    model: str,
    prompt: str,
    max_tokens: int,
    temperature: float = 0.6,
    timeout: int = 180,
) -> Dict:
    url = api_base.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": "Think briefly and concisely (under 250 words in reasoning), then provide a complete, rigorous, well-structured final answer.",
            },
            {"role": "user", "content": prompt},
        ],
        "max_tokens": max(max_tokens, 2048),
        "temperature": temperature,
        "top_p": 0.9,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "SNCE-TeacherSynth/1.0",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser(description="Synthesize Qwen4-35B-A3B SeqKD dataset for SNCE-ZeroAttn-9B-1M")
    ap.add_argument("--api-base", type=str, default=os.environ.get("EXTERNAL_API_BASE", "http://localhost:7005/api/external/v1"))
    ap.add_argument("--api-key", type=str, default=os.environ.get("EXTERNAL_API_KEY", ""))
    ap.add_argument("--model", type=str, default="qwen4-35b-a3b-abliterated")
    ap.add_argument("--num-samples", type=int, default=200)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", type=str, default="data/qwen4_35b_teacher_distill.jsonl")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if not args.api_key:
        raise RuntimeError("Missing API key: set EXTERNAL_API_KEY or pass --api-key.")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Support resumable generation
    existing_prompts = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    existing_prompts.add(json.loads(line)["prompt"])
                except Exception:
                    pass
    print(f"[Synth] Target={args.num_samples} samples | Already cached={len(existing_prompts)} | Model={args.model}", flush=True)

    bank = build_prompt_bank(args.num_samples, seed=args.seed)
    todo = [(i, cat, p, mt) for i, (cat, p, mt) in enumerate(bank) if p not in existing_prompts]
    if not todo:
        print(f"[Synth] All {len(existing_prompts)} samples already present in {out_path}.", flush=True)
        return

    t0 = time.time()
    ok_cnt = len(existing_prompts)
    fail_cnt = 0
    total_chars = 0

    def _worker(item: Tuple[int, str, str, int]) -> Dict:
        idx, cat, prompt, max_tok = item
        for attempt in range(3):
            try:
                resp = call_qwen4(args.api_base, args.api_key, args.model, prompt, max_tokens=max_tok)
                msg = resp["choices"][0]["message"]
                content = (msg.get("content") or "").strip()
                reasoning = (msg.get("reasoning_content") or "").strip()
                if not content:
                    raise ValueError("Empty content")
                return {
                    "ok": True,
                    "idx": idx,
                    "category": cat,
                    "prompt": prompt,
                    "reasoning": reasoning,
                    "response": content,
                    "model": args.model,
                }
            except Exception as e:
                if attempt == 2:
                    return {"ok": False, "idx": idx, "category": cat, "error": str(e)}
                time.sleep(2.0 * (attempt + 1))
        return {"ok": False, "idx": idx, "category": cat, "error": "exhausted"}

    with out_path.open("a", encoding="utf-8") as fout, ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_worker, item) for item in todo]
        for fut in as_completed(futs):
            res = fut.result()
            if res.get("ok"):
                rec = {k: res[k] for k in ("category", "prompt", "reasoning", "response", "model")}
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                ok_cnt += 1
                total_chars += len(rec["prompt"]) + len(rec["reasoning"]) + len(rec["response"])
                if ok_cnt % 20 == 0 or ok_cnt == args.num_samples:
                    dt = time.time() - t0
                    print(
                        f"  [Synth] {ok_cnt}/{args.num_samples} OK (fail={fail_cnt}) | "
                        f"new_chars={total_chars/1e3:.1f}K | elapsed={dt:.1f}s",
                        flush=True,
                    )
            else:
                fail_cnt += 1
                print(f"  [Synth WARN] idx={res['idx']} ({res['category']}): {res['error']}", flush=True)

    print(f"[Synth DONE] Saved {ok_cnt} samples to {out_path} in {time.time() - t0:.1f}s (fails={fail_cnt})", flush=True)


if __name__ == "__main__":
    main()

"""Official Zero-Shot Benchmarks for SNCE-Matrix-Chat (5B) + Controlled 3-Way Ablation.

Part 1: Full official zero-shot evaluation (lm-eval standard log-likelihood scoring)
  on pretrained_base.pt (5B FineWeb-Edu) and final_chat_model.pt (5B + UltraChat SFT):
  - HellaSwag (val, 10,042)
  - PIQA (val, 1,838)
  - ARC-Easy (test, 2,376)
  - ARC-Challenge (test, 1,172)
  - WinoGrande XL (val, 1,267)
  - LAMBADA OpenAI (test, 5,153)
  - WikiText-2 (test PPL)

Part 2: Controlled 3-Way Architecture Ablation (Iso-Active-Param, Same Seed, Same Data):
  1. Modern Causal Transformer (RoPE + SwiGLU + Flash SDPA)
  2. Pure Matrix-FHRR / Gated DeltaNet Equivalent (MatrixFHRRMixer + Dense SwiGLU, NO Schema Bank)
  3. Full SNCE (MatrixFHRRMixer + Top-2 Sparse Schema Bank)
  Evaluated on Zero-Replay Continual Domain Shift: WikiText-2 -> TinyStories.
"""

from __future__ import annotations
import os as _os
_SNCE_ROOT = _os.environ.get("SNCE_WORK_DIR", ".")

import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

sys.path.insert(0, _SNCE_ROOT)
sys.path.insert(0, f"{_SNCE_ROOT}/snce_1b_chat")

# Import exact model definition from train_snce_matrix_chat
from train_snce_matrix_chat import (
    MatrixFHRRMixer,
    RMSNorm,
    SNCEMatrixChatModel,
    SparseSchemaChannelBank,
    count_params,
)


def clean_state_dict(sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    out = {}
    for k, v in sd.items():
        nk = k.replace("_orig_mod.", "")
        out[nk] = v
    return out


def load_snce_checkpoint(ckpt_path: Path, device: torch.device) -> SNCEMatrixChatModel:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model = SNCEMatrixChatModel(**cfg).to(device=device, dtype=torch.bfloat16)
    sd = clean_state_dict(ckpt["model"])
    missing, unexpected = model.load_state_dict(sd, strict=True)
    if missing or unexpected:
        print(f"[WARN] missing={len(missing)} unexpected={len(unexpected)}", flush=True)
    model.eval()
    return model


@torch.no_grad()
def score_continuations_batched(
    model: SNCEMatrixChatModel,
    pairs: List[Tuple[List[int], List[int]]],
    eos_id: int,
    device: torch.device,
    batch_size: int = 64,
    max_len: int = 512,
) -> Tuple[List[float], List[float]]:
    """Compute sum log-prob and length-normalized (byte/token) log-prob for each (ctx_ids, cont_ids)."""
    n = len(pairs)
    sum_lps = [0.0] * n
    norm_lps = [0.0] * n

    # Sort by total length for minimal padding waste
    order = sorted(range(n), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
    for start in range(0, n, batch_size):
        idxs = order[start : start + batch_size]
        seqs = []
        cont_spans = []
        for i in idxs:
            ctx, cont = pairs[i]
            if not cont:
                cont = [eos_id]
            full = ctx + cont
            if len(full) > max_len:
                full = full[-max_len:]
                c_len = min(len(cont), len(full) - 1)
            else:
                c_len = len(cont)
            seqs.append(full)
            cont_spans.append((len(full) - c_len, len(full)))

        max_l = max(len(s) for s in seqs)
        # Align input len to 32 for fast chunked WY
        inp_l = max(32, ((max_l - 1 + 31) // 32) * 32)
        inp = torch.full((len(seqs), inp_l), eos_id, dtype=torch.long)
        for bi, s in enumerate(seqs):
            inp[bi, : len(s) - 1] = torch.tensor(s[:-1], dtype=torch.long)
        inp = inp.to(device, non_blocking=True)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = model(inp, use_ckpt=False)
        log_probs = F.log_softmax(logits.float(), dim=-1)

        for bi, orig_i in enumerate(idxs):
            c_start, c_end = cont_spans[bi]
            # token at position t is predicted by logits at position t-1
            tgt = torch.tensor(seqs[bi][c_start:c_end], device=device, dtype=torch.long)
            pos = torch.arange(c_start - 1, c_end - 1, device=device, dtype=torch.long)
            tok_lps = log_probs[bi, pos, tgt]
            s_lp = float(tok_lps.sum().item())
            sum_lps[orig_i] = s_lp
            norm_lps[orig_i] = s_lp / max(1, len(tgt))

    return sum_lps, norm_lps


def preprocess_hellaswag(text: str) -> str:
    text = text.strip()
    text = text.replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    text = text.replace("  ", " ")
    return text


def eval_mc_task(
    name: str,
    model: SNCEMatrixChatModel,
    tok,
    items: List[Tuple[str, List[str], int]],
    device: torch.device,
    batch_size: int = 96,
) -> Dict[str, float]:
    t0 = time.time()
    pairs = []
    char_lens = []
    item_offsets = []
    for ctx_str, choices, _ in items:
        ctx_ids = tok.encode(ctx_str, add_special_tokens=False)
        if not ctx_ids:
            ctx_ids = [tok.eos_token_id]
        start_idx = len(pairs)
        for ch in choices:
            ch_str = (" " + ch.strip()) if not ch.startswith(" ") else ch
            cont_ids = tok.encode(ch_str, add_special_tokens=False)
            pairs.append((ctx_ids, cont_ids))
            char_lens.append(max(1, len(ch.strip())))
        item_offsets.append((start_idx, len(pairs)))

    sum_lps, _ = score_continuations_batched(model, pairs, tok.eos_token_id, device, batch_size=batch_size)

    correct_acc = 0
    correct_norm = 0
    for idx, (_, _, label) in enumerate(items):
        s, e = item_offsets[idx]
        scores_raw = sum_lps[s:e]
        scores_char = [sum_lps[j] / char_lens[j] for j in range(s, e)]
        if int(max(range(len(scores_raw)), key=lambda k: scores_raw[k])) == label:
            correct_acc += 1
        if int(max(range(len(scores_char)), key=lambda k: scores_char[k])) == label:
            correct_norm += 1

    n = len(items)
    res = {
        "n": n,
        "acc": round(100.0 * correct_acc / n, 2),
        "acc_norm": round(100.0 * correct_norm / n, 2),
        "seconds": round(time.time() - t0, 1),
    }
    print(f"  [{name}] n={n} | acc={res['acc']:.2f}% | acc_norm={res['acc_norm']:.2f}% ({res['seconds']}s)", flush=True)
    return res


@torch.no_grad()
def eval_lambada(model: SNCEMatrixChatModel, tok, texts: List[str], device: torch.device, batch_size: int = 64) -> Dict[str, float]:
    t0 = time.time()
    pairs = []
    for txt in texts:
        txt = txt.strip()
        parts = txt.rsplit(" ", 1)
        if len(parts) != 2:
            continue
        ctx_ids = tok.encode(parts[0], add_special_tokens=False)
        cont_ids = tok.encode(" " + parts[1], add_special_tokens=False)
        if ctx_ids and cont_ids:
            pairs.append((ctx_ids, cont_ids))

    n = len(pairs)
    exact_correct = 0
    total_nll = 0.0
    order = sorted(range(n), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
    for start in range(0, n, batch_size):
        idxs = order[start : start + batch_size]
        seqs = []
        spans = []
        for i in idxs:
            ctx, cont = pairs[i]
            full = (ctx + cont)[-512:]
            c_len = min(len(cont), len(full) - 1)
            seqs.append(full)
            spans.append((len(full) - c_len, len(full)))
        max_l = max(len(s) for s in seqs)
        inp_l = max(32, ((max_l - 1 + 31) // 32) * 32)
        inp = torch.full((len(seqs), inp_l), tok.eos_token_id, dtype=torch.long)
        for bi, s in enumerate(seqs):
            inp[bi, : len(s) - 1] = torch.tensor(s[:-1], dtype=torch.long)
        inp = inp.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = model(inp, use_ckpt=False)
        log_probs = F.log_softmax(logits.float(), dim=-1)
        preds = logits.argmax(dim=-1)
        for bi in range(len(seqs)):
            c_start, c_end = spans[bi]
            tgt = torch.tensor(seqs[bi][c_start:c_end], device=device, dtype=torch.long)
            pos = torch.arange(c_start - 1, c_end - 1, device=device, dtype=torch.long)
            if torch.equal(preds[bi, pos], tgt):
                exact_correct += 1
            total_nll += float((-log_probs[bi, pos, tgt].sum()).item())

    res = {
        "n": n,
        "acc": round(100.0 * exact_correct / n, 2),
        "ppl": round(math.exp(min(total_nll / n, 20.0)), 2),
        "seconds": round(time.time() - t0, 1),
    }
    print(f"  [LAMBADA] n={n} | acc={res['acc']:.2f}% | ppl={res['ppl']:.2f} ({res['seconds']}s)", flush=True)
    return res


@torch.no_grad()
def eval_wikitext2_ppl(model: SNCEMatrixChatModel, tok, parquet_path: Path, device: torch.device, seq_len: int = 512) -> float:
    t = pq.read_table(parquet_path)
    text = "\n\n".join([x for x in t["text"].to_pylist() if x and x.strip()])
    ids = tok.encode(text, add_special_tokens=False)
    total_loss = 0.0
    total_toks = 0
    for i in range(0, len(ids) - seq_len - 1, seq_len):
        chunk = torch.tensor(ids[i : i + seq_len + 1], device=device, dtype=torch.long).unsqueeze(0)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = model(chunk[:, :-1], use_ckpt=False)
        loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), chunk[:, 1:].reshape(-1), reduction="sum")
        total_loss += float(loss.item())
        total_toks += seq_len
    ppl = math.exp(min(total_loss / max(1, total_toks), 20.0))
    print(f"  [WikiText-2 Test] tokens={total_toks:,} | PPL={ppl:.2f}", flush=True)
    return round(ppl, 2)


def run_part1_zeroshot(pack_dir: Path, device: torch.device) -> Dict:
    print("\n" + "=" * 72, flush=True)
    print("PART 1: FULL OFFICIAL ZERO-SHOT BENCHMARKS (SNCE-Matrix-Chat 5B)", flush=True)
    print("=" * 72, flush=True)

    tok = AutoTokenizer.from_pretrained(f"{_SNCE_ROOT}/snce_1b_chat/tokenizer")
    if tok.eos_token_id is None:
        tok.eos_token_id = 50256

    # Load all 6 official splits
    hs_t = pq.read_table(pack_dir / "hellaswag.parquet")
    hs_items = []
    for i in range(hs_t.num_rows):
        ctx = preprocess_hellaswag(hs_t["activity_label"][i].as_py() + ": " + hs_t["ctx_a"][i].as_py() + " " + hs_t["ctx_b"][i].as_py().capitalize())
        endings = [preprocess_hellaswag(e) for e in hs_t["endings"][i].as_py()]
        lbl = int(hs_t["label"][i].as_py())
        hs_items.append((ctx, endings, lbl))

    piqa_t = pq.read_table(pack_dir / "piqa.parquet")
    piqa_items = [
        (f"Question: {piqa_t['goal'][i].as_py()}\nAnswer:", [piqa_t["sol1"][i].as_py(), piqa_t["sol2"][i].as_py()], int(piqa_t["label"][i].as_py()))
        for i in range(piqa_t.num_rows)
    ]

    def load_arc(p: Path):
        t = pq.read_table(p)
        items = []
        for i in range(t.num_rows):
            ch = t["choices"][i].as_py()
            labels = ch["label"]
            texts = ch["text"]
            ak = t["answerKey"][i].as_py()
            if ak in labels:
                lbl = labels.index(ak)
            else:
                continue
            items.append((f"Question: {t['question'][i].as_py()}\nAnswer:", texts, lbl))
        return items

    arc_e_items = load_arc(pack_dir / "arc_easy.parquet")
    arc_c_items = load_arc(pack_dir / "arc_challenge.parquet")

    wg_t = pq.read_table(pack_dir / "winogrande.parquet")
    wg_items = []
    for i in range(wg_t.num_rows):
        sent = wg_t["sentence"][i].as_py()
        o1, o2 = wg_t["option1"][i].as_py(), wg_t["option2"][i].as_py()
        ans = int(wg_t["answer"][i].as_py()) - 1
        prefix, suffix = sent.split("_", 1)
        # Standard WinoGrande scoring: condition on prefix + option, score suffix
        wg_items.append((prefix, suffix, [o1, o2], ans))

    lam_t = pq.read_table(pack_dir / "lambada.parquet")
    lam_texts = lam_t["text"].to_pylist()

    results = {}
    for tag, ckpt_name in [("pretrained_5B_base", "pretrained_base.pt"), ("chat_5B_sft", "final_chat_model.pt")]:
        ckpt_path = Path(f"{_SNCE_ROOT}/snce_1b_chat") / ckpt_name
        print(f"\n>>> Evaluating {tag} ({ckpt_path}) ...", flush=True)
        model = load_snce_checkpoint(ckpt_path, device)
        r = {}
        r["wikitext2_ppl"] = eval_wikitext2_ppl(model, tok, pack_dir / "wikitext2_test.parquet", device)
        r["lambada"] = eval_lambada(model, tok, lam_texts, device)
        r["piqa"] = eval_mc_task("PIQA", model, tok, piqa_items, device)
        r["arc_easy"] = eval_mc_task("ARC-Easy", model, tok, arc_e_items, device)
        r["arc_challenge"] = eval_mc_task("ARC-Challenge", model, tok, arc_c_items, device)
        r["hellaswag"] = eval_mc_task("HellaSwag", model, tok, hs_items, device, batch_size=128)

        # WinoGrande special suffix scoring
        t0 = time.time()
        wg_pairs = []
        for prefix, suffix, opts, _ in wg_items:
            suf_ids = tok.encode(suffix, add_special_tokens=False)
            for opt in opts:
                ctx_ids = tok.encode(prefix + opt, add_special_tokens=False)
                wg_pairs.append((ctx_ids, suf_ids))
        wg_lps, _ = score_continuations_batched(model, wg_pairs, tok.eos_token_id, device, batch_size=96)
        wg_corr = sum(1 for i, (_, _, _, ans) in enumerate(wg_items) if (0 if wg_lps[2 * i] >= wg_lps[2 * i + 1] else 1) == ans)
        r["winogrande"] = {"n": len(wg_items), "acc": round(100.0 * wg_corr / len(wg_items), 2), "seconds": round(time.time() - t0, 1)}
        print(f"  [WinoGrande] n={len(wg_items)} | acc={r['winogrande']['acc']:.2f}% ({r['winogrande']['seconds']}s)", flush=True)

        results[tag] = r
        del model
        torch.cuda.empty_cache()

    return results


# ============================================================================
# PART 2: CONTROLLED 3-WAY ABLATION (Transformer vs Pure Matrix-FHRR vs Full SNCE)
# ============================================================================

class SwiGLUFFN(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int):
        super().__init__()
        self.w12 = nn.Linear(d_model, hidden_dim * 2, bias=False)
        self.w3 = nn.Linear(hidden_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(a) * b)


class RotaryCausalAttn(nn.Module):
    def __init__(self, d_model: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _apply_rope(self, x: torch.Tensor) -> torch.Tensor:
        L = x.size(2)
        t = torch.arange(L, device=x.device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)
        cos, sin = freqs.cos()[None, None, :, :], freqs.sin()[None, None, :, :]
        x1, x2 = x[..., ::2], x[..., 1::2]
        return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = self._apply_rope(q.view(B, L, self.num_heads, self.head_dim).transpose(1, 2))
        k = self._apply_rope(k.view(B, L, self.num_heads, self.head_dim).transpose(1, 2))
        v = v.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out(y.transpose(1, 2).contiguous().view(B, L, D))


class AblationLM(nn.Module):
    """Unified wrapper for fair 3-way ablation:
    variant in {'transformer', 'pure_matrix_fhrr', 'full_snce'}
    """
    def __init__(self, variant: str, vocab_size: int = 50304, d_model: int = 512, num_layers: int = 8, num_heads: int = 8):
        super().__init__()
        self.variant = variant
        self.emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList()
        for _ in range(num_layers):
            if variant == "transformer":
                # Dense SwiGLU hidden=1344 -> ~2.06M FFN params/layer (matches active params)
                blk = nn.ModuleDict({
                    "norm1": RMSNorm(d_model),
                    "mixer": RotaryCausalAttn(d_model, num_heads),
                    "norm2": RMSNorm(d_model),
                    "ffn": SwiGLUFFN(d_model, 1344),
                })
            elif variant == "pure_matrix_fhrr":
                # Pure Matrix-FHRR (Gated DeltaNet equiv.) + Dense SwiGLU (NO Schema Bank)
                blk = nn.ModuleDict({
                    "norm1": RMSNorm(d_model),
                    "mixer": MatrixFHRRMixer(d_model, num_heads=num_heads),
                    "norm2": RMSNorm(d_model),
                    "ffn": SwiGLUFFN(d_model, 1024),
                })
            elif variant == "full_snce":
                # Full SNCE: Matrix-FHRR + Top-2 Sparse Schema Bank (active rank = 256 + 2*256 = 768)
                blk = nn.ModuleDict({
                    "norm1": RMSNorm(d_model),
                    "mixer": MatrixFHRRMixer(d_model, num_heads=num_heads),
                    "norm2": RMSNorm(d_model),
                    "schemas": SparseSchemaChannelBank(d_model, num_schemas=8, top_k=2, rank=256, shared_rank=256),
                })
            else:
                raise ValueError(variant)
            self.blocks.append(blk)
        self.norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.emb.weight
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.emb(x)
        tot_aux = torch.zeros((), device=x.device, dtype=torch.float32)
        for blk in self.blocks:
            h = h + blk["mixer"](blk["norm1"](h))
            if self.variant == "full_snce":
                s_out, aux = blk["schemas"](blk["norm2"](h))
                h = h + s_out
                tot_aux = tot_aux + aux
            else:
                h = h + blk["ffn"](blk["norm2"](h))
        return self.lm_head(self.norm(h)), tot_aux / len(self.blocks)


def make_chunks(ids: List[int], seq_len: int) -> torch.Tensor:
    n = (len(ids) - 1) // seq_len
    arr = torch.tensor(ids[: n * seq_len + 1], dtype=torch.long)
    return arr.unfold(0, seq_len + 1, seq_len).contiguous()


@torch.no_grad()
def eval_chunks_ppl(model: nn.Module, chunks: torch.Tensor, device: torch.device, bs: int = 32) -> float:
    model.eval()
    tot_loss, tot_toks = 0.0, 0
    for i in range(0, len(chunks), bs):
        b = chunks[i : i + bs].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = model(b[:, :-1])
        loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), b[:, 1:].reshape(-1), reduction="sum")
        tot_loss += float(loss.item())
        tot_toks += b[:, 1:].numel()
    return round(math.exp(min(tot_loss / max(1, tot_toks), 20.0)), 2)


def train_epochs(
    model: nn.Module,
    chunks: torch.Tensor,
    device: torch.device,
    epochs: int = 3,
    bs: int = 32,
    lr: float = 6e-4,
    aux_coef: float = 0.01,
) -> float:
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1, fused=True)
    total_steps = max(1, epochs * (len(chunks) // bs))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.1)
    t0 = time.time()
    toks = 0
    for ep in range(epochs):
        perm = torch.randperm(len(chunks))
        model.train()
        for i in range(0, len(chunks) - bs + 1, bs):
            b = chunks[perm[i : i + bs]].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, aux = model(b[:, :-1])
                ce = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), b[:, 1:].reshape(-1))
                loss = ce + aux_coef * aux
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            toks += b[:, 1:].numel()
    return round(toks / max(1e-3, time.time() - t0), 1)


def run_part2_ablation(pack_dir: Path, device: torch.device) -> Dict:
    print("\n" + "=" * 72, flush=True)
    print("PART 2: CONTROLLED 3-WAY ABLATION (WikiText-2 -> TinyStories Zero-Replay)", flush=True)
    print("=" * 72, flush=True)

    tok = AutoTokenizer.from_pretrained(f"{_SNCE_ROOT}/snce_1b_chat/tokenizer")
    seq_len = 256

    def load_wt_ids(p: Path) -> List[int]:
        t = pq.read_table(p)
        txt = "\n\n".join([x for x in t["text"].to_pylist() if x and x.strip()])
        return tok.encode(txt, add_special_tokens=False)

    wt_train = make_chunks(load_wt_ids(pack_dir / "wikitext2_train.parquet"), seq_len)
    wt_test = make_chunks(load_wt_ids(pack_dir / "wikitext2_test.parquet"), seq_len)

    ts_txt = (pack_dir / "tinystories_slice.txt").read_text(encoding="utf-8", errors="ignore")
    ts_ids = tok.encode(ts_txt, add_special_tokens=False)
    split_idx = int(len(ts_ids) * 0.9)
    ts_train = make_chunks(ts_ids[:split_idx], seq_len)
    ts_val = make_chunks(ts_ids[split_idx:], seq_len)

    print(f"  WT2 train chunks={len(wt_train)} ({len(wt_train)*seq_len:,} tok), test chunks={len(wt_test)}", flush=True)
    print(f"  TinyStories train chunks={len(ts_train)} ({len(ts_train)*seq_len:,} tok), val chunks={len(ts_val)}", flush=True)

    ablation_results = {}
    for variant in ["transformer", "pure_matrix_fhrr", "full_snce"]:
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        model = AblationLM(variant, vocab_size=50304, d_model=512, num_layers=8, num_heads=8).to(device)
        tot_p = count_params(model)
        # Active params: for full_snce subtract 6 inactive schemas (6 * 2 * 512 * 256 * 8 layers)
        inactive_p = (6 * 2 * 512 * 256 * 8) if variant == "full_snce" else 0
        act_p = tot_p - inactive_p

        print(f"\n>>> [{variant}] total={tot_p/1e6:.2f}M, active={act_p/1e6:.2f}M", flush=True)
        tps_p1 = train_epochs(model, wt_train, device, epochs=3, bs=32, lr=6e-4)
        wt_ppl_before = eval_chunks_ppl(model, wt_test, device)
        ts_ppl_before = eval_chunks_ppl(model, ts_val, device)
        print(f"  After Phase 1 (WT2): WT2 Test PPL={wt_ppl_before:.2f} | TS Zero-Shot PPL={ts_ppl_before:.2f} | {tps_p1:,.0f} tok/s", flush=True)

        # Phase 2: Zero-Replay Continual Adaptation to TinyStories
        tps_p2 = train_epochs(model, ts_train, device, epochs=3, bs=32, lr=3e-4)
        wt_ppl_after = eval_chunks_ppl(model, wt_test, device)
        ts_ppl_after = eval_chunks_ppl(model, ts_val, device)
        drift = round(wt_ppl_after - wt_ppl_before, 2)
        ratio = round(wt_ppl_after / max(1e-6, wt_ppl_before), 2)
        print(f"  After Phase 2 (TinyStories, 0-Replay): TS Val PPL={ts_ppl_after:.2f} | WT2 Post-Shift PPL={wt_ppl_after:.2f} (drift=+{drift:.2f}, {ratio}x)", flush=True)

        ablation_results[variant] = {
            "total_params_m": round(tot_p / 1e6, 2),
            "active_params_m": round(act_p / 1e6, 2),
            "phase1_tok_per_sec": tps_p1,
            "wt2_ppl_before_shift": wt_ppl_before,
            "ts_ppl_before_shift": ts_ppl_before,
            "ts_ppl_after_shift": ts_ppl_after,
            "wt2_ppl_after_shift": wt_ppl_after,
            "wt2_forgetting_drift": drift,
            "wt2_forgetting_ratio": ratio,
        }
        del model
        torch.cuda.empty_cache()

    return ablation_results


def main() -> None:
    device = torch.device("cuda")
    pack_dir = Path(f"{_SNCE_ROOT}/eval_ablation_pack")
    t_all = time.time()

    part1 = run_part1_zeroshot(pack_dir, device)
    part2 = run_part2_ablation(pack_dir, device)

    out = {
        "total_runtime_seconds": round(time.time() - t_all, 1),
        "part1_zeroshot_5b": part1,
        "part2_three_way_ablation": part2,
    }
    out_path = Path(f"{_SNCE_ROOT}/snce_1b_chat/snce_zeroshot_and_ablation_results.json")
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved full results to {out_path} in {out['total_runtime_seconds']}s", flush=True)


if __name__ == "__main__":
    main()

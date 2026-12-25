"""Full Official Zero-Shot Benchmarks for SNCE-ZeroAttention-10B-Chat (Layer-0 Fisher Schema-Isolated).

Evaluates 3 conditions on the exact same 21,848 official test items + WikiText-2 test split:
  1. pretrained_10B_base        (pretrained_10b_base.pt, force_bank=1)
  2. chat_10B_schema_iso_auto   (final_schema_iso_chat.pt, force_bank=None, STRICTLY task-ID-free Fisher gate)
  3. chat_10B_schema_iso_bank1  (final_schema_iso_chat.pt, force_bank=1, verifies frozen backbone+Bank-1 invariance)
"""

from __future__ import annotations

import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

sys.path.insert(0, "/workspace")
sys.path.insert(0, "/workspace/snce_10b_chat")

from train_snce_10b_schema_iso import SNCESchemaIsoChatModel


def clean_state_dict(sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {k.replace("_orig_mod.", ""): v for k, v in sd.items()}


def load_model(ckpt_path: Path, device: torch.device) -> SNCESchemaIsoChatModel:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model = SNCESchemaIsoChatModel(**cfg).to(device=device, dtype=torch.bfloat16)
    sd = clean_state_dict(ckpt["model"])
    missing, unexpected = model.load_state_dict(sd, strict=True)
    if missing or unexpected:
        print(f"[WARN] missing={len(missing)} unexpected={len(unexpected)}", flush=True)
    model.eval()
    return model


@torch.no_grad()
def score_continuations_batched(
    model: SNCESchemaIsoChatModel,
    pairs: List[Tuple[List[int], List[int]]],
    eos_id: int,
    device: torch.device,
    force_bank: Optional[int],
    batch_size: int = 64,
    max_len: int = 512,
) -> Tuple[List[float], List[float]]:
    n = len(pairs)
    sum_lps = [0.0] * n
    norm_lps = [0.0] * n
    order = sorted(range(n), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
    for start in range(0, n, batch_size):
        idxs = order[start : start + batch_size]
        seqs, cont_spans = [], []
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
        inp_l = max(32, ((max_l - 1 + 31) // 32) * 32)
        inp = torch.full((len(seqs), inp_l), eos_id, dtype=torch.long)
        for bi, s in enumerate(seqs):
            inp[bi, : len(s) - 1] = torch.tensor(s[:-1], dtype=torch.long)
        inp = inp.to(device, non_blocking=True)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = model(inp, force_bank=force_bank)
        log_probs = F.log_softmax(logits.float(), dim=-1)

        for bi, orig_i in enumerate(idxs):
            c_start, c_end = cont_spans[bi]
            tgt = torch.tensor(seqs[bi][c_start:c_end], device=device, dtype=torch.long)
            pos = torch.arange(c_start - 1, c_end - 1, device=device, dtype=torch.long)
            tok_lps = log_probs[bi, pos, tgt]
            s_lp = float(tok_lps.sum().item())
            sum_lps[orig_i] = s_lp
            norm_lps[orig_i] = s_lp / max(1, len(tgt))
    return sum_lps, norm_lps


def preprocess_hellaswag(text: str) -> str:
    text = text.strip().replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text).replace("  ", " ")
    return text


def eval_mc_task(
    name: str,
    model: SNCESchemaIsoChatModel,
    tok,
    items: List[Tuple[str, List[str], int]],
    device: torch.device,
    force_bank: Optional[int],
    batch_size: int = 64,
) -> Dict[str, float]:
    t0 = time.time()
    pairs, char_lens, item_offsets = [], [], []
    for ctx_str, choices, _ in items:
        ctx_ids = tok.encode(ctx_str, add_special_tokens=False) or [tok.eos_token_id]
        start_idx = len(pairs)
        for ch in choices:
            ch_str = (" " + ch.strip()) if not ch.startswith(" ") else ch
            cont_ids = tok.encode(ch_str, add_special_tokens=False)
            pairs.append((ctx_ids, cont_ids))
            char_lens.append(max(1, len(ch.strip())))
        item_offsets.append((start_idx, len(pairs)))

    sum_lps, _ = score_continuations_batched(model, pairs, tok.eos_token_id, device, force_bank=force_bank, batch_size=batch_size)
    correct_acc, correct_norm = 0, 0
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
def eval_lambada(
    model: SNCESchemaIsoChatModel,
    tok,
    texts: List[str],
    device: torch.device,
    force_bank: Optional[int],
    batch_size: int = 64,
) -> Dict[str, float]:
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
    exact_correct, total_nll = 0, 0.0
    order = sorted(range(n), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
    for start in range(0, n, batch_size):
        idxs = order[start : start + batch_size]
        seqs, spans = [], []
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
            logits, _ = model(inp, force_bank=force_bank)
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
def eval_wikitext2_ppl(
    model: SNCESchemaIsoChatModel,
    tok,
    parquet_path: Path,
    device: torch.device,
    force_bank: Optional[int],
    seq_len: int = 512,
) -> float:
    t = pq.read_table(parquet_path)
    text = "\n\n".join([x for x in t["text"].to_pylist() if x and x.strip()])
    ids = tok.encode(text, add_special_tokens=False)
    total_loss, total_toks = 0.0, 0
    for i in range(0, len(ids) - seq_len - 1, seq_len):
        chunk = torch.tensor(ids[i : i + seq_len + 1], device=device, dtype=torch.long).unsqueeze(0)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = model(chunk[:, :-1], force_bank=force_bank)
        loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), chunk[:, 1:].reshape(-1), reduction="sum")
        total_loss += float(loss.item())
        total_toks += seq_len
    ppl = math.exp(min(total_loss / max(1, total_toks), 20.0))
    print(f"  [WikiText-2 Test] tokens={total_toks:,} | PPL={ppl:.2f}", flush=True)
    return round(ppl, 2)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pack_dir = Path("/workspace/eval_ablation_pack")
    work_dir = Path("/workspace/snce_10b_chat")

    tok = AutoTokenizer.from_pretrained(str(work_dir / "tokenizer"))
    if tok.eos_token_id is None:
        tok.eos_token_id = 50256

    hs_t = pq.read_table(pack_dir / "hellaswag.parquet")
    hs_items = [
        (
            preprocess_hellaswag(hs_t["activity_label"][i].as_py() + ": " + hs_t["ctx_a"][i].as_py() + " " + hs_t["ctx_b"][i].as_py().capitalize()),
            [preprocess_hellaswag(e) for e in hs_t["endings"][i].as_py()],
            int(hs_t["label"][i].as_py()),
        )
        for i in range(hs_t.num_rows)
    ]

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
            labels, texts = ch["label"], ch["text"]
            ak = t["answerKey"][i].as_py()
            if ak in labels:
                items.append((f"Question: {t['question'][i].as_py()}\nAnswer:", texts, labels.index(ak)))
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
        wg_items.append((prefix, suffix, [o1, o2], ans))

    lam_t = pq.read_table(pack_dir / "lambada.parquet")
    lam_texts = lam_t["text"].to_pylist()

    def run_suite(tag: str, model: SNCESchemaIsoChatModel, force_bank: Optional[int]) -> Dict:
        print(f"\n>>> Evaluating {tag} (force_bank={force_bank}) ...", flush=True)
        r = {}
        r["wikitext2_ppl"] = eval_wikitext2_ppl(model, tok, pack_dir / "wikitext2_test.parquet", device, force_bank=force_bank)
        r["lambada"] = eval_lambada(model, tok, lam_texts, device, force_bank=force_bank, batch_size=64)
        r["piqa"] = eval_mc_task("PIQA", model, tok, piqa_items, device, force_bank=force_bank, batch_size=64)
        r["arc_easy"] = eval_mc_task("ARC-Easy", model, tok, arc_e_items, device, force_bank=force_bank, batch_size=64)
        r["arc_challenge"] = eval_mc_task("ARC-Challenge", model, tok, arc_c_items, device, force_bank=force_bank, batch_size=64)
        r["hellaswag"] = eval_mc_task("HellaSwag", model, tok, hs_items, device, force_bank=force_bank, batch_size=96)

        t0 = time.time()
        wg_pairs = []
        for prefix, suffix, opts, _ in wg_items:
            suf_ids = tok.encode(suffix, add_special_tokens=False)
            for opt in opts:
                wg_pairs.append((tok.encode(prefix + opt, add_special_tokens=False), suf_ids))
        wg_lps, _ = score_continuations_batched(model, wg_pairs, tok.eos_token_id, device, force_bank=force_bank, batch_size=64)
        wg_corr = sum(1 for i, (_, _, _, ans) in enumerate(wg_items) if (0 if wg_lps[2 * i] >= wg_lps[2 * i + 1] else 1) == ans)
        r["winogrande"] = {"n": len(wg_items), "acc": round(100.0 * wg_corr / len(wg_items), 2), "seconds": round(time.time() - t0, 1)}
        print(f"  [WinoGrande] n={len(wg_items)} | acc={r['winogrande']['acc']:.2f}% ({r['winogrande']['seconds']}s)", flush=True)
        return r

    results = {}

    m_base = load_model(work_dir / "pretrained_10b_base.pt", device)
    results["pretrained_10B_base"] = run_suite("pretrained_10B_base", m_base, force_bank=1)
    del m_base
    torch.cuda.empty_cache()

    m_chat = load_model(work_dir / "final_schema_iso_chat.pt", device)
    results["chat_10B_schema_iso_auto"] = run_suite("chat_10B_schema_iso_auto (Fisher Gate)", m_chat, force_bank=0)
    results["chat_10B_schema_iso_bank1"] = run_suite("chat_10B_schema_iso_bank1 (Frozen Invariance)", m_chat, force_bank=1)
    del m_chat
    torch.cuda.empty_cache()

    out_path = work_dir / "snce_10b_zeroshot_results.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[SAVED] {out_path}", flush=True)


if __name__ == "__main__":
    main()

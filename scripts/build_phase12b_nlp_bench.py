"""Reproducible Phase 12b / Phase 13 Part-II Multi-Task NLP Dataset Builder.

Builds the deterministic 5-split official evaluation suite (`MNLI Matched`, `MNLI Mismatched`,
`BoolQ`, `SciQ`, and zero-shot `ARC-Challenge`) plus the training mix (`MNLI + BoolQ + SciQ`,
strictly excluding `ARC-Challenge`), logging exact split indices, overlap audit, and SHA-256.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from pathlib import Path
from typing import Any, Dict, List


def build_nlp_dataset(seed: int = 2026, offline: bool = True) -> Dict[str, Any]:
    if offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"
    from datasets import load_dataset

    rng = random.Random(seed)
    mnli_cands = [
        "Yes, it logically follows.",
        "Maybe, it is neutral.",
        "No, it contradicts the premise.",
    ]

    def fmt_mnli(r: dict, idx: int) -> dict:
        return {
            "id": f"mnli_{idx}",
            "task": "mnli",
            "context": f"Premise: {r['premise'].strip()}\nHypothesis: {r['hypothesis'].strip()}\nRelationship:",
            "candidates": mnli_cands,
            "label": int(r["label"]),
        }

    def fmt_boolq(r: dict, idx: int) -> dict:
        passage = r["passage"].strip()[:650]
        q = r["question"].strip()
        if not q.endswith("?"):
            q += "?"
        return {
            "id": f"boolq_{idx}",
            "task": "boolq",
            "context": f"Passage: {passage}\nQuestion: {q}\nAnswer:",
            "candidates": ["No", "Yes"],
            "label": 1 if bool(r["answer"]) else 0,
        }

    def fmt_sciq(r: dict, idx: int, drop_support: bool = False) -> dict:
        cands = [
            str(r["correct_answer"]).strip(),
            str(r["distractor1"]).strip(),
            str(r["distractor2"]).strip(),
            str(r["distractor3"]).strip(),
        ]
        order = [0, 1, 2, 3]
        rng.shuffle(order)
        shuffled = [cands[i] for i in order]
        label = order.index(0)
        sup = str(r.get("support", "") or "").strip()[:550]
        q = str(r["question"]).strip()
        if sup and not drop_support:
            ctx = f"Support: {sup}\nScience Question: {q}\nBest Answer:"
        else:
            ctx = f"Science Question: {q}\nBest Answer:"
        return {
            "id": f"sciq_{idx}",
            "task": "sciq",
            "context": ctx,
            "candidates": shuffled,
            "label": label,
        }

    def fmt_arc(r: dict, idx: int) -> dict | None:
        labels = list(r["choices"]["label"])
        texts = [str(t).strip() for t in r["choices"]["text"]]
        ans = str(r["answerKey"]).strip()
        if len(texts) < 2 or ans not in labels:
            return None
        return {
            "id": f"arc_c_{r.get('id', idx)}",
            "task": "arc_challenge_ood",
            "context": f"Science Question: {str(r['question']).strip()}\nBest Answer:",
            "candidates": texts,
            "label": labels.index(ans),
        }

    ds_mnli = load_dataset("nyu-mll/glue", "mnli")
    ds_boolq = load_dataset("google/boolq")
    ds_sciq = load_dataset("allenai/sciq")
    ds_arc = load_dataset("allenai/ai2_arc", "ARC-Challenge")

    mnli_idx = list(range(len(ds_mnli["train"])))
    rng.shuffle(mnli_idx)
    train_mnli = [fmt_mnli(ds_mnli["train"][i], i) for i in mnli_idx[:10000]]

    boolq_idx = list(range(len(ds_boolq["train"])))
    rng.shuffle(boolq_idx)
    train_boolq = [fmt_boolq(ds_boolq["train"][i], i) for i in boolq_idx[:7500]]

    sciq_idx = list(range(len(ds_sciq["train"])))
    rng.shuffle(sciq_idx)
    train_sciq = [fmt_sciq(ds_sciq["train"][i], i, drop_support=(k % 5 < 2)) for k, i in enumerate(sciq_idx[:9500])]

    train_mix = train_mnli + train_boolq + train_sciq
    rng.shuffle(train_mix)

    eval_mnli_m = [fmt_mnli(ds_mnli["validation_matched"][i], i) for i in range(500)]
    eval_mnli_mm = [fmt_mnli(ds_mnli["validation_mismatched"][i], i) for i in range(500)]
    eval_boolq = [fmt_boolq(ds_boolq["validation"][i], i) for i in range(500)]
    eval_sciq = [fmt_sciq(ds_sciq["test"][i], i, drop_support=False) for i in range(500)]

    eval_arc: List[Dict[str, Any]] = []
    for i, r in enumerate(ds_arc["test"]):
        item = fmt_arc(r, i)
        if item is not None:
            eval_arc.append(item)
        if len(eval_arc) >= 500:
            break

    # Cross-dataset question-level exact & normalized overlap audit
    def _norm(s: str) -> str:
        return " ".join(s.lower().split())

    tr_norm = {_norm(x["context"]) for x in train_mix}
    arc_exact_overlap = sum(1 for x in eval_arc if _norm(x["context"]) in tr_norm)
    assert arc_exact_overlap == 0, f"ARC overlap detected: {arc_exact_overlap}"

    payload = {
        "meta": {
            "seed": seed,
            "train_counts": {"mnli": len(train_mnli), "boolq": len(train_boolq), "sciq": len(train_sciq), "arc_challenge": 0},
            "eval_counts": {
                "mnli_matched": len(eval_mnli_m),
                "mnli_mismatched": len(eval_mnli_mm),
                "boolq": len(eval_boolq),
                "sciq": len(eval_sciq),
                "arc_challenge_ood": len(eval_arc),
            },
            "arc_exact_context_overlap": arc_exact_overlap,
        },
        "train_mix": train_mix,
        "eval_splits": {
            "mnli_matched": eval_mnli_m,
            "mnli_mismatched": eval_mnli_mm,
            "boolq": eval_boolq,
            "sciq": eval_sciq,
            "arc_challenge_ood": eval_arc,
        },
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    payload["meta"]["sha256"] = hashlib.sha256(raw).hexdigest()[:16]
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description="Build reproducible Phase 12b / Phase 13 multi-task NLP suite")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--online", action="store_true")
    ap.add_argument("--out", type=str, default="data/phase12b_nlp_bench.json")
    args = ap.parse_args()

    data = build_nlp_dataset(seed=args.seed, offline=not args.online)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Saved] {out} | meta={json.dumps(data['meta'], ensure_ascii=False)}")


if __name__ == "__main__":
    main()

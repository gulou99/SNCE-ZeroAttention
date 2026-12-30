"""Interactive Live Continual Learning CLI for `SNCE-JEPA-Brain-0.6B`.

Experience sub-millisecond/millisecond live continual learning with ZERO SGD, ZERO raw text
stored in memory, in-place Delta-Rule overwrites, Piagetian schema consolidation, latent
2-hop reasoning, and honest JEPA-energy abstention!

Usage:
  python examples/live_jepa_brain_chat.py --model-id Qwen/Qwen3-0.6B --brain-ckpt checkpoints/snce_jepa_brain/snce_jepa_brain_0b6.pt

Commands inside interactive loop:
  /teach <statement>      Write or in-place overwrite a fact in < 2 ms (ZERO SGD!)
  /exception <statement>  Assimilate a 1-time conditional exception without overwriting general rules
  /conflict <statement>   Record an unreconciled conflicting claim
  /status                 Inspect live O(1) memory writes, overwrites, conflicts & fixed MB footprint
  /reset                  Wipe live episodic & schema memory matrices cleanly
  /quit                   Exit
  <any question>          Ask directly in natural language (0 <think> tokens, honest abstention!)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from snce.jepa_brain import SNCEJEPABrainModel  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Interactive SNCE-JEPA-Brain Live Continual Learning CLI")
    default_model = "checkpoints/Qwen3-0.6B" if Path("checkpoints/Qwen3-0.6B/config.json").exists() else "Qwen/Qwen3-0.6B"
    ap.add_argument("--model-id", type=str, default=default_model)
    ap.add_argument("--brain-ckpt", type=str, default="checkpoints/snce_jepa_brain/snce_jepa_brain_0b6.pt")
    ap.add_argument("--mem-file", type=str, default="checkpoints/snce_jepa_brain/live_memory_state.pt")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    dev = torch.device(args.device)
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    print(f"Loading frozen shell '{args.model_id}' on {dev}...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    lm = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=dtype, trust_remote_code=True).to(dev)
    brain = SNCEJEPABrainModel(lm, tok)

    cal = {"fam_thresh_ep": 0.45, "fam_thresh_sch": 0.45}
    if Path(args.brain_ckpt).exists():
        meta = brain.load_brain_(args.brain_ckpt)
        cal.update(meta.get("cal", {}))
        print(f"Loaded SNCE-JEPA-Brain weights from {args.brain_ckpt} | params={brain.count_params()}", flush=True)
    else:
        print(f"[Warn] Brain checkpoint '{args.brain_ckpt}' not found; running with freshly initialized Brain weights.", flush=True)

    print("\nReady! Type '/teach <fact>', '/exception <fact>', '/conflict <fact>', '/status', '/reset', or ask any question:\n")
    while True:
        try:
            line = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            continue
        if line in ("/quit", "/exit"):
            break
        if line == "/reset":
            brain.reset_memory()
            print("Brain> [Memory wiped cleanly: 0 writes, frozen shell untouched.]\n")
            continue
        if line == "/save":
            mb = brain.save_memory(args.mem_file)
            print(f"Brain> [Saved fast-weight memory ({mb} MB BF16, ZERO raw text) -> {args.mem_file}]\n")
            continue
        if line == "/load":
            if Path(args.mem_file).exists():
                cnt = brain.load_memory_(args.mem_file)
                print(f"Brain> [Restored fast-weight memory <- {args.mem_file} | {cnt}]\n")
            else:
                print(f"Brain> [No saved memory file found at {args.mem_file}]\n")
            continue
        if line == "/status":
            print(
                f"Brain> Fixed O(1) Memory={brain.count_params()['fixed_memory_mb_bf16']} MB (BF16) | "
                f"M_ep writes={brain.mem_ep.n_writes} overwrites={brain.mem_ep.n_overwrites} conflicts={brain.mem_ep.n_conflicts} | "
                f"M_sch writes={brain.mem_sch.n_writes}\n"
            )
            continue
        if line.startswith("/teach "):
            info = brain.learn_online(line[7:].strip(), mode="upsert", fam_thresh=cal["fam_thresh_ep"])
            print(f"Brain> [Learned live in {info['learn_ms']} ms | action={info['ep_action']} fam={info['familiarity']} surprise={info['surprise']} schema_accommodated={info['schema_accommodated']}]\n")
            continue
        if line.startswith("/exception "):
            info = brain.learn_online(line[11:].strip(), mode="upsert", is_conditional_exception=True, fam_thresh=cal["fam_thresh_ep"])
            print(f"Brain> [Assimilated exception in {info['learn_ms']} ms | general schema untouched]\n")
            continue
        if line.startswith("/conflict "):
            info = brain.learn_online(line[10:].strip(), mode="conflict", fam_thresh=cal["fam_thresh_ep"])
            print(f"Brain> [Conflict checked in {info['learn_ms']} ms | action={info['ep_action']} surprise={info['surprise']}]\n")
            continue

        resp = brain.answer_query(line, max_hops=2, fam_thresh_ep=cal["fam_thresh_ep"], fam_thresh_sch=cal["fam_thresh_sch"])
        print(
            f"Brain> {resp.answer}\n"
            f"       [prov={resp.provenance} | hops={resp.hops_used} | fam_ep={resp.familiarity_ep} fam_sch={resp.familiarity_sch} | "
            f"brain={resp.brain_ms} ms, total={resp.total_ms} ms]\n"
        )


if __name__ == "__main__":
    main()

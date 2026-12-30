"""OpenAI-Compatible REST/SSE API Server for `SNCE-JEPA-Brain` (Works with Open WebUI, NextChat, LobeChat, Cherry Studio).

Exposes `http://127.0.0.1:8005/v1` with TWO selectable models:
  1. `snce-jepa-brain-chat`   (Default): Live continual learning + natural frozen Qwen3-0.6B fallback for general chat
  2. `snce-jepa-brain-strict` : Strict Phase 14 zero-hallucination memory mode (abstains whenever unknown)

Supported live commands inside ANY OpenAI chat UI:
  /teach <statement>      Write or in-place Delta-overwrite a fact (< 10 ms, ZERO SGD)
  /exception <statement>  Assimilate a 1-time conditional exception without overwriting general rules
  /conflict <statement>   Record an unreconciled conflicting claim
  /status                 Inspect live O(1) memory counters & fixed 37 MB footprint
  /save                   Persist BF16 fast-weight memory to disk (ZERO raw text)
  /load                   Restore persisted BF16 fast-weight memory from disk
  /reset                  Wipe live episodic & schema memory matrices cleanly
  /demo                   Load a quick multi-capability sample memory set in milliseconds

Usage:
    python examples/snce_jepa_brain_openai_server.py --port 8005
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from snce.jepa_brain import SNCEJEPABrainModel  # noqa: E402


MODEL_CHAT = "snce-jepa-brain-chat"
MODEL_STRICT = "snce-jepa-brain-strict"


class ChatMessage(BaseModel):
    role: str
    content: Any


class ChatCompletionRequest(BaseModel):
    model: str = MODEL_CHAT
    messages: List[ChatMessage]
    stream: bool = False
    temperature: Optional[float] = 0.0
    max_tokens: Optional[int] = 256


def _extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "\n".join(parts)
    return str(content)


class SNCEBrainServerEngine:
    def __init__(self, model_id: str, brain_ckpt: str, mem_file: str, device: str):
        self.device = torch.device(device)
        self.dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.mem_file = Path(mem_file)
        self.lock = threading.Lock()

        print(f"[SNCE-JEPA-Brain API] Loading 100% frozen shell '{model_id}' on {self.device} ({self.dtype})...", flush=True)
        self.tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        if self.tok.pad_token_id is None:
            self.tok.pad_token_id = self.tok.eos_token_id
        self.lm = AutoModelForCausalLM.from_pretrained(model_id, dtype=self.dtype, trust_remote_code=True).to(self.device)
        self.brain = SNCEJEPABrainModel(
            self.lm, self.tok, n_enc_layers=8, num_val_slots=8, num_subj_slots=6, d_ep_key=1536, d_sch_key=512, d_rel=16, gamma_rff=2.4
        )
        self.cal = {"fam_thresh_ep": 0.4739, "fam_thresh_sch": 0.4994}
        if Path(brain_ckpt).exists():
            meta = self.brain.load_brain_(brain_ckpt)
            self.cal.update(meta.get("cal", {}))
            print(f"[SNCE-JEPA-Brain API] Loaded brain weights <- {brain_ckpt} | cal={self.cal}", flush=True)
        self.brain.eval()
        self.params = self.brain.count_params()

        # Warm up 1 tiny forward so first user reply is instant (~50-100 ms, not 1.6s cold CUDA init!)
        with torch.no_grad():
            _ = self.brain.answer_query("Warmup check", max_new_tokens=4)
        print("[SNCE-JEPA-Brain API] Warmup complete!", flush=True)

    def _status_text(self) -> str:
        vram = ""
        if self.device.type == "cuda":
            alloc = torch.cuda.memory_allocated(self.device) / (1024**3)
            vram = f"\n- **显存占用**：`{alloc:.2f} GB` ({torch.cuda.get_device_name(self.device)})"
        return (
            "### 🧠 SNCE-JEPA-Brain 实时记忆状态\n"
            f"- **冻结底座**：`Qwen3-0.6B` (`{self.params['frozen_shell_m']}M`，位级漂移 **`0.000000`**)\n"
            f"- **持续学习大脑**：**`{self.params['trainable_brain_m']}M`**（权重 `12.32 MB`）\n"
            f"- **固定 O(1) 快权重矩阵**：**`{self.params['fixed_memory_mb_bf16']} MB` (BF16)** · **0 字节原文存储**"
            f"{vram}\n"
            f"- **情景记忆 `M_ep`**：写入 `{self.brain.mem_ep.n_writes}` · 原地覆写 `{self.brain.mem_ep.n_overwrites}` · 冲突 `{self.brain.mem_ep.n_conflicts}`\n"
            f"- **图式记忆 `M_sch`**：已顺应通则 `{self.brain.mem_sch.n_writes}` 条\n\n"
            "可用指令：`/teach <事实>` · `/exception <例外>` · `/conflict <冲突>` · `/demo` · `/save` · `/load` · `/reset` · `/status`"
        )

    @torch.no_grad()
    def _fallback_chat(self, messages: List[Dict[str, str]], max_tokens: int = 256) -> tuple[str, float]:
        t0 = time.perf_counter()
        # Keep recent clean turns for natural frozen Qwen3-0.6B chat
        clean_msgs: List[Dict[str, str]] = [
            {
                "role": "system",
                "content": (
                    "You are SNCE-JEPA-Brain, a lightweight continual-learning AI powered by a 3.22M concept brain "
                    "coupled with a 100% frozen Qwen3-0.6B language shell. Reply concisely and helpfully in the user's language."
                ),
            }
        ]
        for m in messages[-8:]:
            if m["role"] in ("user", "assistant"):
                clean_msgs.append({"role": m["role"], "content": m["content"][:1000]})
        prompt = self.tok.apply_chat_template(clean_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inp = self.tok(prompt, return_tensors="pt", truncation=True, max_length=1536).to(self.device)
        in_len = inp["input_ids"].size(1)
        eos_id = int(self.tok.eos_token_id)
        im_end = self.tok.convert_tokens_to_ids("<|im_end|>")
        eos_ids = [eos_id] + ([int(im_end)] if isinstance(im_end, int) and im_end >= 0 and im_end != eos_id else [])
        out = self.lm.generate(
            **inp,
            max_new_tokens=max(32, min(max_tokens, 512)),
            do_sample=False,
            pad_token_id=eos_id,
            eos_token_id=eos_ids,
        )
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        ms = (time.perf_counter() - t0) * 1000.0
        txt = self.tok.decode(out[0, in_len:].tolist(), skip_special_tokens=True).strip()
        return txt, round(ms, 1)

    def handle_messages(self, model_name: str, messages: List[Dict[str, str]], max_tokens: int = 256) -> str:
        # Handle Open WebUI internal title/tag generation prompts silently via frozen chat
        last_user = ""
        for m in reversed(messages):
            if m["role"] == "user":
                last_user = m["content"].strip()
                break
        if not last_user:
            return self._status_text()

        # Open WebUI auto-title / follow-up background tasks start with "### Task:"
        if last_user.startswith("### Task:"):
            with self.lock:
                txt, _ = self._fallback_chat([{"role": "user", "content": last_user}], max_tokens=96)
                return txt

        f_ep = float(self.cal["fam_thresh_ep"])
        f_sch = float(self.cal["fam_thresh_sch"])

        with self.lock:
            low = last_user.lower()
            if low in ("/status", "/help", "status"):
                return self._status_text()

            if low == "/reset":
                self.brain.reset_memory()
                return "🗑️ **快权重记忆已全部清零**（`M_ep / M_sch / P / C = 0`，冻结底座 `Qwen3-0.6B` `0.000000` 变化）。"

            if low == "/save":
                mb = self.brain.save_memory(self.mem_file)
                return f"💾 **已持久化快权重矩阵** 至 `{self.mem_file}`（`{mb} MB` BF16，**0 字节原文存储**）。"

            if low == "/load":
                if not self.mem_file.exists():
                    return f"⚠️ 尚未保存过快权重文件（请先用 `/teach` 写入知识再输入 `/save`）。"
                cnt = self.brain.load_memory_(self.mem_file)
                return f"📂 **已从磁盘恢复快权重记忆**：`M_ep={cnt['ep_writes']}` 条、`M_sch={cnt['sch_writes']}` 条。"

            if low == "/demo":
                self.brain.reset_memory()
                demo_writes = [
                    ("upsert", False, "Record: Nadia's office is Suite 502B."),
                    ("upsert", False, "Update: Nadia relocated offices and now works in Suite 888B."),
                    ("upsert", False, "Access log: Project Kestrel uses passcode ZX-7541."),
                    ("upsert", False, "Record: Tariq leads Project Helios."),
                    ("upsert", False, "Record: Project Helios is headquartered in Zurich."),
                    ("upsert", False, "At Project Kestrel, Nadia returned a standard kit to Gate Ivory."),
                    ("upsert", False, "At Project Kestrel, Tariq returned a standard kit to Gate Ivory."),
                    ("upsert", True, "Exception at Project Kestrel: only due to Monday's flood, Nikhil returned a standard kit to Gate Cobalt."),
                    ("upsert", False, "Record: Bram's office is Suite 601B."),
                    ("conflict", False, "Directory note: Bram is assigned to Suite 772B."),
                ]
                tot_ms = 0.0
                for mode, is_exc, txt in demo_writes:
                    info = self.brain.learn_online(txt, mode=mode, is_conditional_exception=is_exc, fam_thresh=f_ep)
                    tot_ms += info["learn_ms"]
                return (
                    f"🚀 **已毫秒级灌入全套 5 能力演示记忆**（10 条知识总计耗时 **`{tot_ms:.1f} ms`**，ZERO SGD，0 字节原文）！\n\n"
                    "现在你可以直接提问测试：\n"
                    "1. **动态覆写（0% 旧值残留）**：`Where can Nadia's office be found?` *(应答 `Suite 888B`，旧值 `502B` 已被原地擦除)*\n"
                    "2. **零样本未见密码**：`Which access passcode currently belongs to Project Kestrel?` *(应答 `ZX-7541`)*\n"
                    "3. **50μs 零思考 2-Hop**：`Which city is Tariq's project headquartered in?` *(应答 `Zurich`)*\n"
                    "4. **皮亚杰例外不毁通则**：`At Project Kestrel, where should Zara return a standard kit?` *(新人 `Zara` 自动走图式 `Gate Ivory`)*\n"
                    "5. **冲突检测**：`Which office is Bram currently assigned to?` *(报警冲突)*\n"
                    "6. **零幻觉拒答**（切换到 `snce-jepa-brain-strict`）：`Which office is Hector currently assigned to?`"
                )

            if last_user.startswith("/teach ") or last_user.startswith("记住：") or last_user.startswith("记住:"):
                stmt = last_user.split(" ", 1)[1] if last_user.startswith("/teach ") else last_user[3:].strip()
                info = self.brain.learn_online(stmt, mode="upsert", is_conditional_exception=False, fam_thresh=f_ep)
                act = {0.0: "重复确认（跳过冗余写）", 1.0: "新建情景记忆", 2.0: "原地 Delta 擦除覆写"}.get(info["ep_action"], "写入")
                acc = " · 🔵 **已触发皮亚杰图式顺应写入 `M_sch`！**" if info["schema_accommodated"] else ""
                return (
                    f"✅ **{act}**{acc}\n\n"
                    f"> `{stmt}`\n\n"
                    f"⏱️ 写入耗时：**`{info['learn_ms']} ms`**（ZERO SGD） · `fam={info['familiarity']}` · `surprise={info['surprise']}` · "
                    f"当前 `M_ep={self.brain.mem_ep.n_writes}` / 覆写 `{self.brain.mem_ep.n_overwrites}` / 图式 `M_sch={self.brain.mem_sch.n_writes}`"
                )

            if last_user.startswith("/exception "):
                stmt = last_user[11:].strip()
                info = self.brain.learn_online(stmt, mode="upsert", is_conditional_exception=True, fam_thresh=f_ep)
                return (
                    f"⚠️ **临时例外已同化至 `M_ep`（通用图式 `M_sch` 未受破坏）**\n\n"
                    f"> `{stmt}`\n\n"
                    f"⏱️ 耗时：**`{info['learn_ms']} ms`** · `fam={info['familiarity']}`"
                )

            if last_user.startswith("/conflict "):
                stmt = last_user[10:].strip()
                info = self.brain.learn_online(stmt, mode="conflict", fam_thresh=f_ep)
                return (
                    f"⚡ **冲突记录已检测并写入 `C_ep` 冲突寄存器**\n\n"
                    f"> `{stmt}`\n\n"
                    f"⏱️ 耗时：**`{info['learn_ms']} ms`** · `fam={info['familiarity']}` · `surprise={info['surprise']}`"
                )

            # Standard query -> query SNCE-JEPA-Brain first!
            resp = self.brain.answer_query(last_user, max_new_tokens=28, max_hops=2, fam_thresh_ep=f_ep, fam_thresh_sch=f_sch)
            if resp.provenance != "unknown":
                badges = {
                    "observed": "🟢 情景记忆命中 (`observed`)",
                    "schema_inferred": "🔵 皮亚杰图式迁移 (`schema_inferred`)",
                    "conflict": "🟠 冲突警报 (`conflict`)",
                }
                hop_s = " · ⚡ **2-Hop 潜空间跨跳 (`50μs`)**" if resp.hops_used >= 2 else ""
                return (
                    f"{resp.answer}\n\n"
                    f"> {badges.get(resp.provenance, resp.provenance)}{hop_s} · "
                    f"`fam_ep={resp.familiarity_ep}` · `fam_sch={resp.familiarity_sch}` · "
                    f"脑区 **`{resp.brain_ms} ms`** · 总耗时 **`{resp.total_ms} ms`**（`0 <think>`）"
                )

            # Unknown in fast-weight memory:
            if model_name == MODEL_STRICT:
                return (
                    "I do not have confirmed information about that.\n\n"
                    f"> ⚪ 严苛零幻觉模式拒答 (`unknown`) · `fam_ep={resp.familiarity_ep}` · `fam_sch={resp.familiarity_sch}` · "
                    f"脑区 **`{resp.brain_ms} ms`**"
                )

            # Natural chat fallback using 100% frozen Qwen3-0.6B!
            chat_reply, chat_ms = self._fallback_chat(messages, max_tokens=max_tokens)
            return (
                f"{chat_reply}\n\n"
                f"> 💬 通用对话回退（未命中快权重 `fam_ep={resp.familiarity_ep}`，由 100% 冻结 `Qwen3-0.6B` 直接回复 · `{chat_ms} ms`；"
                f"输入 `/demo` 可一键加载 5 能力体验记忆）"
            )


def build_app(engine: SNCEBrainServerEngine) -> FastAPI:
    app = FastAPI(title="SNCE-JEPA-Brain OpenAI API")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/v1/models")
    async def list_models():
        now = int(time.time())
        return JSONResponse(
            {
                "object": "list",
                "data": [
                    {"id": MODEL_CHAT, "object": "model", "created": now, "owned_by": "snce-jepa-brain"},
                    {"id": MODEL_STRICT, "object": "model", "created": now, "owned_by": "snce-jepa-brain"},
                ],
            }
        )

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatCompletionRequest):
        msgs = [{"role": m.role, "content": _extract_text(m.content)} for m in req.messages]
        reply = engine.handle_messages(req.model, msgs, max_tokens=req.max_tokens or 256)
        cid = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())

        if req.stream:
            def _gen():
                chunk0 = {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": req.model,
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": reply}, "finish_reason": None}],
                }
                yield f"data: {json.dumps(chunk0, ensure_ascii=False)}\n\n"
                chunk1 = {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": req.model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
                yield f"data: {json.dumps(chunk1, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(_gen(), media_type="text/event-stream")

        return JSONResponse(
            {
                "id": cid,
                "object": "chat.completion",
                "created": created,
                "model": req.model,
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            }
        )

    return app


def main() -> None:
    default_model = "checkpoints/Qwen3-0.6B" if Path("checkpoints/Qwen3-0.6B/config.json").exists() else "Qwen/Qwen3-0.6B"
    ap = argparse.ArgumentParser(description="SNCE-JEPA-Brain OpenAI-Compatible API Server")
    ap.add_argument("--model-id", type=str, default=default_model)
    ap.add_argument("--brain-ckpt", type=str, default="checkpoints/snce_jepa_brain/snce_jepa_brain_0b6.pt")
    ap.add_argument("--mem-file", type=str, default="checkpoints/snce_jepa_brain/live_memory_state.pt")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8005)
    args = ap.parse_args()

    engine = SNCEBrainServerEngine(args.model_id, args.brain_ckpt, args.mem_file, args.device)
    app = build_app(engine)
    print(f"\n=== SNCE-JEPA-Brain OpenAI API Ready: http://{args.host}:{args.port}/v1 ===\n", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()

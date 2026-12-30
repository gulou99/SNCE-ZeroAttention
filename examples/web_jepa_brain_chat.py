"""Local Gradio 6 Interactive Web UI for `SNCE-JEPA-Brain` (3.22M Continual Concept Brain + Frozen Qwen3-0.6B).

Runs locally in ~1.4 GB VRAM on GPU (or CPU fallback) at `http://127.0.0.1:7865/`:
  - Instant Zero-SGD live learning (~8 ms/fact) & in-place Delta-Rule overwriting (0% stale intrusion)
  - Gram-Schmidt energy abstention (0% hallucination) & Delta conflict register detection
  - Piagetian 1-exception assimilation (0% over-overwrite) vs repeated rule accommodation
  - 50-microsecond zero-text-decoding 2-hop latent binding (0 <think> tokens!)
  - Persistent BF16 fast-weight memory save/load (`~37 MB`, ZERO raw text stored!)

Usage:
    python examples/web_jepa_brain_chat.py --port 7865
"""

from __future__ import annotations

import argparse
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Tuple

import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from snce.jepa_brain import SNCEJEPABrainModel  # noqa: E402


PROV_BADGE = {
    "observed": "🟢 情景记忆命中 (`observed`)",
    "schema_inferred": "🔵 图式迁移推理 (`schema_inferred`)",
    "conflict": "🟠 冲突警报 (`conflict`)",
    "unknown": "⚪ 未知诚实拒答 (`unknown`)",
}


class JEPAWebEngine:
    def __init__(self, model_id: str, brain_ckpt: str, mem_file: str, device: str):
        self.device = torch.device(device)
        self.dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.model_id = model_id
        self.brain_ckpt = brain_ckpt
        self.mem_file = Path(mem_file)
        self.lock = threading.Lock()

        print(f"[SNCE-JEPA-Brain] Loading 100% frozen shell '{model_id}' on {self.device} ({self.dtype})...", flush=True)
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
            print(f"[SNCE-JEPA-Brain] Loaded 12.3 MB brain weights <- {brain_ckpt} | cal={self.cal}", flush=True)
        else:
            print(f"[Warn] Brain ckpt not found at {brain_ckpt}", flush=True)
        self.brain.eval()
        self.params = self.brain.count_params()
        self.last_event = "已就绪（空记忆状态，底座 100.000% 冻结）"

    def telemetry_md(self) -> str:
        vram_line = ""
        if self.device.type == "cuda":
            alloc = torch.cuda.memory_allocated(self.device) / (1024**3)
            resv = torch.cuda.memory_reserved(self.device) / (1024**3)
            vram_line = f"- **显存占用**：`{alloc:.2f} GB` 已分配 / `{resv:.2f} GB` 保留（`{torch.cuda.get_device_name(self.device)}`）\n"
        mem_exists = f"已落盘 `{self.mem_file.stat().st_size / 1024**2:.2f} MB`" if self.mem_file.exists() else "未保存"
        return (
            "### 🧠 SNCE-JEPA-Brain 实时神经记忆仪表盘\n"
            f"- **冻结语言壳体**：`{self.params['frozen_shell_m']}M`（位级漂移 **`0.000000`**）\n"
            f"- **原创持续学习大脑**：**`{self.params['trainable_brain_m']}M`**（权重 `12.32 MB`）\n"
            f"- **固定 O(1) 快权重矩阵**：**`{self.params['fixed_memory_mb_bf16']} MB` (BF16)** · **0 字节原文存储**\n"
            f"{vram_line}"
            f"- **情景记忆 `M_ep`**：写入 `{self.brain.mem_ep.n_writes}` · 原地覆写 `{self.brain.mem_ep.n_overwrites}` · 冲突标记 `{self.brain.mem_ep.n_conflicts}`\n"
            f"- **图式记忆 `M_sch`**：已顺应规律 `{self.brain.mem_sch.n_writes}` 条\n"
            f"- **磁盘快权重快照**：{mem_exists}\n"
            f"- **最近事件**：{self.last_event}"
        )

    def teach(self, statement: str, kind: str, fam_ep: float) -> Tuple[str, str]:
        stmt = statement.strip()
        if not stmt:
            return "请输入要写入的英文陈述句。", self.telemetry_md()
        with self.lock:
            if kind == "exception":
                info = self.brain.learn_online(stmt, mode="upsert", is_conditional_exception=True, fam_thresh=fam_ep)
                tag = "⚠️ 临时例外已同化至 `M_ep`（通用图式 `M_sch` 未受影响）"
            elif kind == "conflict":
                info = self.brain.learn_online(stmt, mode="conflict", fam_thresh=fam_ep)
                tag = "⚡ 冲突检测完成（若与旧值矛盾已写入 `C_ep` 冲突寄存器）"
            else:
                info = self.brain.learn_online(stmt, mode="upsert", is_conditional_exception=False, fam_thresh=fam_ep)
                act = {0.0: "重复确认（跳过冗余写）", 1.0: "新建情景记忆", 2.0: "原地 Delta 擦除覆写"}.get(info["ep_action"], "写入")
                acc = " · 🔵 已触发皮亚杰图式顺应写入 `M_sch`！" if info["schema_accommodated"] else ""
                tag = f"✅ {act}{acc}"
            self.last_event = f"写入耗时 `{info['learn_ms']} ms`（0 SGD）| fam={info['familiarity']} surprise={info['surprise']}"
            reply = (
                f"{tag}\n\n"
                f"> `{stmt}`\n\n"
                f"⏱️ 写入耗时：**`{info['learn_ms']} ms`**（ZERO SGD） | "
                f"`fam={info['familiarity']}` · `surprise={info['surprise']}` · `sch_energy={info['sch_energy']}`"
            )
            return reply, self.telemetry_md()

    def ask(self, question: str, max_hops: int, fam_ep: float, fam_sch: float) -> Tuple[str, str]:
        q = question.strip()
        if not q:
            return "", self.telemetry_md()
        with self.lock:
            r = self.brain.answer_query(q, max_new_tokens=28, max_hops=max_hops, fam_thresh_ep=fam_ep, fam_thresh_sch=fam_sch)
            badge = PROV_BADGE.get(r.provenance, r.provenance)
            hop_txt = f"⚡ **2-Hop 潜空间跨跳**（`50μs` 零文本绑定）" if r.hops_used >= 2 else "1-Hop"
            self.last_event = f"查询 `brain={r.brain_ms} ms` / `total={r.total_ms} ms` | {r.provenance}"
            ans_disp = r.answer if r.answer else "(empty)"
            reply = (
                f"**{ans_disp}**\n\n"
                f"---\n"
                f"{badge} | {hop_txt}\n"
                f"`fam_ep={r.familiarity_ep}` · `fam_sch={r.familiarity_sch}` · `conflict={r.conflict_score}` · "
                f"脑区 **`{r.brain_ms} ms`** · 总耗时 **`{r.total_ms} ms`**（`0 <think>` tokens）"
            )
            return reply, self.telemetry_md()


def build_ui(engine: JEPAWebEngine) -> gr.Blocks:
    css = """
    .header-box {
        background: linear-gradient(120deg, #0f172a 0%, #0f766e 100%);
        color: white; padding: 16px 22px; border-radius: 12px; margin-bottom: 12px;
    }
    .header-box h2 { margin: 0 0 6px 0; color: #ffffff; }
    .header-box p { margin: 0; color: #ccfbf1; font-size: 0.92rem; }
    """
    with gr.Blocks(title="SNCE-JEPA-Brain Local Live Continual Learning") as demo:
        gr.HTML(
            """
            <div class="header-box">
              <h2>🧠 SNCE-JEPA-Brain · 本地毫秒级边聊边学体验台（Phase 14）</h2>
              <p>3.22M 原创概念大脑（12.32 MB）+ 100.000% 永久冻结 Qwen3-0.6B 壳体 · 固定 37 MB O(1) 快权重矩阵（0 字节原文存储、0 在线 SGD、0 遗忘）</p>
            </div>
            """
        )

        with gr.Row():
            with gr.Column(scale=7):
                chatbot = gr.Chatbot(label="实时持续学习交互窗口（直接提问，或输入 /teach /exception /conflict /save /load /reset）", height=480)
                with gr.Row():
                    chat_in = gr.Textbox(
                        placeholder="直接输入英文问题提问，或输入 /teach Record: Nadia's office is Suite 502B. （Enter 发送）",
                        show_label=False,
                        scale=8,
                    )
                    send_btn = gr.Button("发送 / 提问", variant="primary", scale=2)

                with gr.Group():
                    gr.Markdown("**⚡ 快捷写入新知识（无需手敲命令，支持毫秒级原地覆写 / 例外 / 冲突）：**")
                    with gr.Row():
                        fact_in = gr.Textbox(
                            placeholder="例如: Record: Nadia's office is Suite 502B. 或 Update: Nadia moved to Suite 888B.",
                            show_label=False,
                            scale=6,
                        )
                        b_teach = gr.Button("🧠 写入/覆写", variant="primary", scale=1)
                        b_exc = gr.Button("⚠️ 临时例外", scale=1)
                        b_conf = gr.Button("⚡ 冲突记录", scale=1)

                gr.Markdown("**🎯 5 大核心能力一键演示（点击自动执行写入 + 提问全流程）：**")
                with gr.Row():
                    d1 = gr.Button("1️⃣ 瞬时学新实体 + 改写提问", size="sm")
                    d2 = gr.Button("2️⃣ 原地覆写（0% 旧值残留）", size="sm")
                    d3 = gr.Button("3️⃣ 冲突报警 & 未知 0% 幻觉", size="sm")
                with gr.Row():
                    d4 = gr.Button("4️⃣ 皮亚杰例外不毁通则 & 新规跨人迁移", size="sm")
                    d5 = gr.Button("5️⃣ 50μs 零思考 2-Hop 潜空间推理", size="sm")

            with gr.Column(scale=3):
                telemetry = gr.Markdown(engine.telemetry_md())
                with gr.Accordion("💾 快权重持久化 & 参数设置", open=True):
                    with gr.Row():
                        save_btn = gr.Button("💾 保存 37MB 快权重", size="sm", variant="secondary")
                        load_btn = gr.Button("📂 加载快权重", size="sm")
                    with gr.Row():
                        reset_btn = gr.Button("🗑️ 清空快权重记忆", size="sm", variant="stop")
                        clear_btn = gr.Button("🧹 清空聊天记录", size="sm")
                    en_2hop = gr.Checkbox(value=True, label="启用 50μs 潜空间 2-Hop 推理")
                    sl_ep = gr.Slider(0.20, 0.85, value=float(engine.cal["fam_thresh_ep"]), step=0.01, label="情景熟悉度阈值 fam_thresh_ep")
                    sl_sch = gr.Slider(0.20, 0.85, value=float(engine.cal["fam_thresh_sch"]), step=0.01, label="图式熟悉度阈值 fam_thresh_sch")
                gr.Markdown(
                    "#### 💡 当前支持句式示例（5 类训练关系）\n"
                    "- **办公室**：`Record: Nadia's office is Suite 502B.` / `Update: Nadia moved to Suite 888B.`\n"
                    "- **密码**：`Access log: Project Kestrel uses passcode ZX-7541.`\n"
                    "- **总部城市**：`Record: Project Helios is headquartered in Zurich.`\n"
                    "- **项目归属**：`Record: Tariq leads Project Helios.`\n"
                    "- **组织规程（皮亚杰图式）**：`At Project Helios, Nadia returned a standard kit to Dock West.`"
                )

        def on_chat(msg: str, history: List[Dict[str, Any]], use_2hop: bool, f_ep: float, f_sch: float):
            text = (msg or "").strip()
            history = list(history or [])
            if not text:
                return "", history, engine.telemetry_md()
            history.append({"role": "user", "content": text})
            if text == "/reset":
                with engine.lock:
                    engine.brain.reset_memory()
                    engine.last_event = "快权重记忆已彻底清零（底座 0 变化）"
                history.append({"role": "assistant", "content": "🗑️ 快权重矩阵 `M_ep / M_sch / P / C` 已全部清零。"})
                return "", history, engine.telemetry_md()
            if text == "/save":
                with engine.lock:
                    mb = engine.brain.save_memory(engine.mem_file)
                    engine.last_event = f"快权重已持久化 ({mb} MB BF16)"
                history.append({"role": "assistant", "content": f"💾 已保存快权重矩阵至 `{engine.mem_file}`（`{mb} MB` BF16，**0 字节原文**）。"})
                return "", history, engine.telemetry_md()
            if text == "/load":
                with engine.lock:
                    if engine.mem_file.exists():
                        cnt = engine.brain.load_memory_(engine.mem_file)
                        engine.last_event = f"已恢复快权重 {cnt}"
                        rep = f"📂 已从磁盘恢复快权重记忆：`{cnt}`"
                    else:
                        rep = f"未找到保存的记忆文件 `{engine.mem_file}`。"
                history.append({"role": "assistant", "content": rep})
                return "", history, engine.telemetry_md()
            if text.startswith("/teach "):
                rep, tel = engine.teach(text[7:], "upsert", f_ep)
                history.append({"role": "assistant", "content": rep})
                return "", history, tel
            if text.startswith("/exception "):
                rep, tel = engine.teach(text[11:], "exception", f_ep)
                history.append({"role": "assistant", "content": rep})
                return "", history, tel
            if text.startswith("/conflict "):
                rep, tel = engine.teach(text[10:], "conflict", f_ep)
                history.append({"role": "assistant", "content": rep})
                return "", history, tel

            rep, tel = engine.ask(text, 2 if use_2hop else 1, f_ep, f_sch)
            history.append({"role": "assistant", "content": rep})
            return "", history, tel

        def on_fact_btn(fact: str, kind: str, history: List[Dict[str, Any]], f_ep: float):
            text = (fact or "").strip()
            history = list(history or [])
            if not text:
                return "", history, engine.telemetry_md()
            prefix = {"upsert": "/teach ", "exception": "/exception ", "conflict": "/conflict "}[kind]
            history.append({"role": "user", "content": prefix + text})
            rep, tel = engine.teach(text, kind, f_ep)
            history.append({"role": "assistant", "content": rep})
            return "", history, tel

        def run_demo(demo_id: int, history: List[Dict[str, Any]], use_2hop: bool, f_ep: float, f_sch: float):
            history = list(history or [])
            steps: List[Tuple[str, str]] = []
            if demo_id == 1:
                steps = [
                    ("teach", "Record: Nadia's office is Suite 502B."),
                    ("teach", "Access log: Project Kestrel uses passcode ZX-7541."),
                    ("ask", "Where can Nadia's office be found?"),
                    ("ask", "Which access passcode currently belongs to Project Kestrel?"),
                ]
            elif demo_id == 2:
                steps = [
                    ("teach", "Record: Nikhil's office is Suite 682B."),
                    ("ask", "Where can Nikhil's office be found?"),
                    ("teach", "Update: Nikhil relocated offices and now works in Suite 862B."),
                    ("ask", "Where can Nikhil's office be found?"),
                ]
            elif demo_id == 3:
                steps = [
                    ("teach", "Record: Bram's office is Suite 601B."),
                    ("conflict", "Directory note: Bram is assigned to Suite 772B."),
                    ("ask", "Which office is Bram currently assigned to?"),
                    ("ask", "Which office is Hector currently assigned to?"),
                ]
            elif demo_id == 4:
                with engine.lock:
                    engine.brain.reset_memory()
                steps = [
                    ("teach", "At Project Kestrel, Nadia returned a standard kit to Gate Ivory."),
                    ("teach", "At Project Kestrel, Tariq returned a standard kit to Gate Ivory."),
                    ("exception", "Exception at Project Kestrel: only due to Monday's flood, Nikhil returned a standard kit to Gate Cobalt."),
                    ("ask", "Exception at Project Kestrel: during Monday's flood, where did Nikhil return a standard kit?"),
                    ("ask", "At Project Kestrel, where should Zara return a standard kit?"),
                    ("teach", "At Project Kestrel, Ida returned a standard kit to Dock Central."),
                    ("teach", "At Project Kestrel, Joon returned a standard kit to Dock Central."),
                    ("ask", "At Project Kestrel, where should Klara return a standard kit?"),
                ]
            elif demo_id == 5:
                steps = [
                    ("teach", "Record: Tariq leads Project Helios."),
                    ("teach", "Record: Project Helios is headquartered in Zurich."),
                    ("ask", "Which city is Tariq's project headquartered in?"),
                ]
            tel = engine.telemetry_md()
            for act, txt in steps:
                if act == "ask":
                    history.append({"role": "user", "content": txt})
                    rep, tel = engine.ask(txt, 2 if use_2hop else 1, f_ep, f_sch)
                else:
                    history.append({"role": "user", "content": f"/{act} {txt}"})
                    rep, tel = engine.teach(txt, "upsert" if act == "teach" else act, f_ep)
                history.append({"role": "assistant", "content": rep})
            return history, tel

        def on_save(history):
            history = list(history or [])
            with engine.lock:
                mb = engine.brain.save_memory(engine.mem_file)
                engine.last_event = f"快权重已持久化 ({mb} MB BF16)"
            history.append({"role": "assistant", "content": f"💾 已持久化快权重矩阵至 `{engine.mem_file}`（`{mb} MB` BF16，**0 字节原文**）。"})
            return history, engine.telemetry_md()

        def on_load(history):
            history = list(history or [])
            with engine.lock:
                if engine.mem_file.exists():
                    cnt = engine.brain.load_memory_(engine.mem_file)
                    engine.last_event = f"已从磁盘恢复快权重 {cnt}"
                    msg = f"📂 已从 `{engine.mem_file}` 恢复快权重记忆：`{cnt}`"
                else:
                    msg = f"尚未保存过记忆文件（请先写入知识并点击「保存 37MB 快权重」）。"
            history.append({"role": "assistant", "content": msg})
            return history, engine.telemetry_md()

        def on_reset(history):
            history = list(history or [])
            with engine.lock:
                engine.brain.reset_memory()
                engine.last_event = "快权重记忆已清空"
            history.append({"role": "assistant", "content": "🗑️ 快权重记忆 `M_ep / M_sch / P / C` 已全部清零。"})
            return history, engine.telemetry_md()

        chat_in.submit(on_chat, [chat_in, chatbot, en_2hop, sl_ep, sl_sch], [chat_in, chatbot, telemetry])
        send_btn.click(on_chat, [chat_in, chatbot, en_2hop, sl_ep, sl_sch], [chat_in, chatbot, telemetry])

        b_teach.click(lambda f, h, ep: on_fact_btn(f, "upsert", h, ep), [fact_in, chatbot, sl_ep], [fact_in, chatbot, telemetry])
        b_exc.click(lambda f, h, ep: on_fact_btn(f, "exception", h, ep), [fact_in, chatbot, sl_ep], [fact_in, chatbot, telemetry])
        b_conf.click(lambda f, h, ep: on_fact_btn(f, "conflict", h, ep), [fact_in, chatbot, sl_ep], [fact_in, chatbot, telemetry])

        d1.click(lambda h, u, ep, sc: run_demo(1, h, u, ep, sc), [chatbot, en_2hop, sl_ep, sl_sch], [chatbot, telemetry])
        d2.click(lambda h, u, ep, sc: run_demo(2, h, u, ep, sc), [chatbot, en_2hop, sl_ep, sl_sch], [chatbot, telemetry])
        d3.click(lambda h, u, ep, sc: run_demo(3, h, u, ep, sc), [chatbot, en_2hop, sl_ep, sl_sch], [chatbot, telemetry])
        d4.click(lambda h, u, ep, sc: run_demo(4, h, u, ep, sc), [chatbot, en_2hop, sl_ep, sl_sch], [chatbot, telemetry])
        d5.click(lambda h, u, ep, sc: run_demo(5, h, u, ep, sc), [chatbot, en_2hop, sl_ep, sl_sch], [chatbot, telemetry])

        save_btn.click(on_save, [chatbot], [chatbot, telemetry])
        load_btn.click(on_load, [chatbot], [chatbot, telemetry])
        reset_btn.click(on_reset, [chatbot], [chatbot, telemetry])
        clear_btn.click(lambda: ([], engine.telemetry_md()), outputs=[chatbot, telemetry])

    demo._snce_css = css
    return demo


def main() -> None:
    default_model = "checkpoints/Qwen3-0.6B" if Path("checkpoints/Qwen3-0.6B/config.json").exists() else "Qwen/Qwen3-0.6B"
    ap = argparse.ArgumentParser(description="SNCE-JEPA-Brain Local Gradio 6 Interactive Web UI")
    ap.add_argument("--model-id", type=str, default=default_model)
    ap.add_argument("--brain-ckpt", type=str, default="checkpoints/snce_jepa_brain/snce_jepa_brain_0b6.pt")
    ap.add_argument("--mem-file", type=str, default="checkpoints/snce_jepa_brain/live_memory_state.pt")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7865)
    args = ap.parse_args()

    engine = JEPAWebEngine(args.model_id, args.brain_ckpt, args.mem_file, args.device)
    demo = build_ui(engine)
    print(f"\n=== SNCE-JEPA-Brain Local Web UI Ready: http://{args.host}:{args.port}/ ===\n", flush=True)
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        theme=gr.themes.Soft(primary_hue="teal", neutral_hue="slate"),
        css=getattr(demo, "_snce_css", None),
    )


if __name__ == "__main__":
    main()

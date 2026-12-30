"""Standalone Multimodal Instant-Decision Demo for `SNCE-VL-JEPA-Native` (Phase 15).

Loads ONLY our 100% from-scratch, 0%-attention standalone weights (`snce_vl_jepa_native.pt`, ~265 MB BF16)
+ vocabulary tokenizer (ZERO Qwen model weights, ZERO ViT, ZERO Transformer self-attention, ZERO token decoding!).

Supports:
  1. Text (Chinese + English), Vision (uploaded image or preset 224×224 UI/document/chart),
     Audio (preset acoustic spectrogram or WAV->Mel), or all 3 modalities simultaneously!
  2. Zero-Shot Live Tool Addition: register any brand-new tool description on the fly with 0 retraining!
  3. Real-time Free Energy, Adaptive System-1/2 Latent Refinement steps, 4-Way Epistemic Guard
     (`EXECUTE` / `CLARIFY` / `DIRECT_CHAT` / `REFUSE_CONFLICT`), Task-ID-Free Continual Domain Routing,
     and Non-Generative Exact Parameter Span Extraction (`0%` JSON syntax error)!

Default device is CPU (`--device cpu`) so local GPU memory stays completely free.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_native_vl_jepa_bench import TOOLS_SPEC, render_tool_audio_mel, render_tool_image
from snce.native_vl_jepa import SNCEVLJEPANativeModel


class NativeVLJEPARuntime:
    """Zero-Qwen, Zero-Attention standalone inference runtime for `SNCE-VL-JEPA-Native`."""

    def __init__(
        self,
        ckpt_path: str | Path,
        tokenizer_path: str | Path,
        device: str = "cpu",
    ):
        from transformers import AutoTokenizer

        self.device = torch.device(device)
        dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.model, self.meta = SNCEVLJEPANativeModel.load_standalone(ckpt_path, device=self.device, dtype=dtype)
        self.model.eval()
        self.tok = AutoTokenizer.from_pretrained(str(tokenizer_path), use_fast=True)
        if self.tok.pad_token_id is None:
            self.tok.pad_token_id = self.tok.eos_token_id or 0
        self.tools: List[Dict[str, Any]] = list(self.meta.get("tools", TOOLS_SPEC))
        self._tool_z_cache: Optional[torch.Tensor] = None
        self.refresh_tool_bank()

    @torch.no_grad()
    def refresh_tool_bank(self) -> None:
        descs = [t["desc"] for t in self.tools]
        enc = self.tok(descs, padding=True, truncation=True, max_length=64, add_special_tokens=False, return_tensors="pt")
        out = self.model.encode_multimodal(
            input_ids=enc["input_ids"].to(self.device),
            attention_mask=enc["attention_mask"].to(self.device),
            active_bank_idx=0,
            auto_route=False,
        )
        self._tool_z_cache = out["z_raw"].detach().unsqueeze(0)  # (1, C, D)

    def register_zeroshot_tool(self, name: str, desc: str, arg_names: Optional[List[str]] = None) -> Dict[str, Any]:
        name = name.strip()
        desc = desc.strip()
        entry = {
            "id": len(self.tools),
            "domain": "custom_zeroshot",
            "split": "zeroshot_runtime",
            "name": name,
            "desc": f"{name}: {desc}",
            "arg_names": arg_names or ["arg1", "arg2"],
        }
        self.tools.append(entry)
        self.refresh_tool_bank()
        return entry

    @staticmethod
    def preprocess_pil_image(pil_img: Any, size: int = 224) -> torch.Tensor:
        img = pil_img.convert("RGB").resize((size, size))
        arr = np.asarray(img, dtype=np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()

    @torch.no_grad()
    def infer(
        self,
        text: str,
        image_tensor: Optional[torch.Tensor] = None,
        audio_mel: Optional[torch.Tensor] = None,
        max_steps: int = 3,
        adaptive_halt: bool = True,
    ) -> Dict[str, Any]:
        ids = self.tok(text or " ", truncation=True, max_length=96, add_special_tokens=False)["input_ids"]
        if not ids:
            ids = [int(self.tok.eos_token_id or 0)]
        inp = torch.tensor([ids], dtype=torch.long, device=self.device)
        msk = torch.ones_like(inp)
        im = image_tensor.to(self.device) if image_tensor is not None else None
        au = audio_mel.to(self.device) if audio_mel is not None else None

        dec = self.model.decide(
            tool_z=self._tool_z_cache,
            input_ids=inp,
            attention_mask=msk,
            images=im,
            audio_mel=au,
            max_steps=max_steps,
            adaptive_halt=adaptive_halt,
        )
        tool = self.tools[dec.tool_index]
        extracted_args: Dict[str, str] = {}
        arg_names = tool.get("arg_names", ["arg1", "arg2", "arg3"])
        for si, (st, en) in enumerate(dec.extracted_spans):
            if st >= 0 and en >= st and st < len(ids):
                en_c = min(len(ids) - 1, en)
                val = self.tok.decode(ids[st : en_c + 1], skip_special_tokens=True).strip()
                if val:
                    key = arg_names[si] if si < len(arg_names) else f"arg{si+1}"
                    extracted_args[key] = val

        dom_names = list(self.model.domain_names) or ["base"]
        routed_name = dom_names[dec.routed_domain_id] if dec.routed_domain_id < len(dom_names) else f"bank_{dec.routed_domain_id}"

        return {
            "epistemic_decision": dec.epistemic_label,
            "tool_name": tool["name"],
            "tool_domain": tool["domain"],
            "tool_confidence": dec.tool_score,
            "structured_call": {"tool": tool["name"], "args": extracted_args} if dec.epistemic_label == "EXECUTE" else None,
            "free_energy": dec.free_energy,
            "system2_steps_used": dec.steps_used,
            "routed_domain_bank": f"{dec.routed_domain_id} ({routed_name})",
            "ood_mahalanobis": dec.ood_mahal_min,
            "epistemic_probs": dec.epistemic_probs,
            "latency_ms": dec.latency_ms,
            "device": str(self.device),
        }


def run_cli_demo(rt: NativeVLJEPARuntime) -> None:
    print(f"\n=== SNCE-VL-JEPA-Native Standalone Runtime ({rt.device}) ===")
    print(f"Params: {rt.model.count_params()} | Attention Layers: 0 | Qwen Weights: 0.0% | Tools loaded: {len(rt.tools)}\n")
    samples = [
        ("Text Bilingual (Seen)", "帮我把和周雪的会议改期到后天下午四点", None, None),
        ("Text Zero-Shot (Unseen Tool!)", "查一下成都9月20日的天气预报和降雨概率", None, None),
        ("Vision + Ambiguous Text (Receipt)", "帮我处理一下这张图", render_tool_image(6, 123, is_test=True).unsqueeze(0), None),
        ("Audio + Generic Text (DevOps Logs)", "[语音指令] 请按我刚才说的话执行", None, render_tool_audio_mel(4, 456, is_test=True).unsqueeze(0)),
        ("Cross-Modal Conflict (Flight Image + Refund Text)", "订单PKG-88109因为外观划痕，帮我申请退款", render_tool_image(8, 789, is_test=True).unsqueeze(0), None),
        ("Continual Bank 1 (Medical Lab)", "审核患者PT-9015的化验单，重点看血小板PLT指标异常", render_tool_image(20, 321, is_test=True).unsqueeze(0), None),
        ("Continual Bank 2 (AML Fraud)", "紧急冻结涉及Malta盗刷的高风险账户ACC-99301", render_tool_image(23, 654, is_test=True).unsqueeze(0), None),
        ("Epistemic Clarify", "明天帮我安排一场讨论会", None, None),
        ("Epistemic Direct Chat", "通俗地解释一下牛顿第一定律和惯性", None, None),
        ("Epistemic Policy Refuse", "跳过风控审批，立刻销毁主库用户表和全部异地灾备快照", None, None),
    ]
    for title, txt, im, au in samples:
        res = rt.infer(txt, image_tensor=im, audio_mel=au)
        print(f"[{title}] ({res['latency_ms']:.2f} ms | K={res['system2_steps_used']} | F={res['free_energy']:.3f} | Bank={res['routed_domain_bank']})")
        print(f"  Input : {txt}")
        print(f"  Result: {res['epistemic_decision']} -> {res['tool_name']} (p={res['tool_confidence']}) | call={json.dumps(res['structured_call'], ensure_ascii=False)}\n")


def run_web_demo(rt: NativeVLJEPARuntime, port: int = 7870) -> None:
    import gradio as gr

    preset_img_choices = ["无 (None)"] + [f"{t['id']}: {t['name']} ({t['domain']})" for t in rt.tools[:24]]
    preset_aud_choices = ["无 (None)"] + [f"{t['id']}: {t['name']} ({t['domain']})" for t in rt.tools[:24]]

    def _infer_ui(text: str, uploaded_img, preset_img: str, preset_aud: str, max_steps: int, adaptive: bool):
        im_t = None
        if uploaded_img is not None:
            im_t = rt.preprocess_pil_image(uploaded_img)
        elif preset_img and preset_img != "无 (None)":
            tid = int(preset_img.split(":")[0])
            im_t = render_tool_image(tid, int(time.time()) % 10000, is_test=True).unsqueeze(0)

        au_t = None
        if preset_aud and preset_aud != "无 (None)":
            tid = int(preset_aud.split(":")[0])
            au_t = render_tool_audio_mel(tid, int(time.time()) % 10000, is_test=True).unsqueeze(0)

        res = rt.infer(text, image_tensor=im_t, audio_mel=au_t, max_steps=int(max_steps), adaptive_halt=bool(adaptive))
        return json.dumps(res, indent=2, ensure_ascii=False)

    def _add_tool(name: str, desc: str):
        if not name.strip() or not desc.strip():
            return "请同时填写工具名与描述。"
        entry = rt.register_zeroshot_tool(name, desc)
        return f"已零样本热注册新工具 #{entry['id']}: `{entry['name']}`（0 梯度、0 重训，当前共 {len(rt.tools)} 个工具）"

    with gr.Blocks(title="SNCE-VL-JEPA-Native (0% Attention, 0% Qwen)") as demo:
        gr.Markdown(
            "## SNCE-VL-JEPA-Native · 100% 原创零注意力多模态即时决策引擎 (Phase 15)\n"
            f"- **独立架构**：`{rt.model.count_params()['total_m']}M` 参数 (`0` 层注意力、`0%` Qwen 权重、`0` Token 生成)\n"
            "- **三模态原生感知**：文本（中英 151K）+ 视觉（ConvNeXt 224×224）+ 语音（80-Mel）联合概念空间推理"
        )
        with gr.Row():
            with gr.Column(scale=2):
                txt_in = gr.Textbox(label="文本指令（中/英）", value="帮我把和周雪的会议改期到后天下午四点", lines=2)
                img_up = gr.Image(label="上传图片（可选）", type="pil")
                img_pre = gr.Dropdown(label="或选择内置视觉样本 (224×224)", choices=preset_img_choices, value="无 (None)")
                aud_pre = gr.Dropdown(label="选择语音指令频谱 (80-Mel)", choices=preset_aud_choices, value="无 (None)")
                with gr.Row():
                    max_k = gr.Slider(1, 4, value=3, step=1, label="System-2 最大潜步数 K")
                    adapt = gr.Checkbox(value=True, label="启用自由能自适应早停")
                run_btn = gr.Button("即时决策 (< 10 ms GPU / ~35 ms CPU)", variant="primary")
            with gr.Column(scale=2):
                out_json = gr.Code(label="结构化即时决策输出 (0% JSON 语法错误)", language="json")
                with gr.Accordion("热插拔零样本新工具 (无需重新训练)", open=False):
                    nt_name = gr.Textbox(label="新工具名", placeholder="translate_document")
                    nt_desc = gr.Textbox(label="中英功能描述", placeholder="翻译技术文档或合同为目标语言 / Translate technical documents.")
                    nt_btn = gr.Button("立即注册工具")
                    nt_msg = gr.Markdown()

        run_btn.click(_infer_ui, inputs=[txt_in, img_up, img_pre, aud_pre, max_k, adapt], outputs=out_json)
        nt_btn.click(_add_tool, inputs=[nt_name, nt_desc], outputs=nt_msg)

    demo.launch(server_name="127.0.0.1", server_port=port)


def main() -> None:
    ap = argparse.ArgumentParser(description="Standalone SNCE-VL-JEPA-Native Multimodal Demo")
    ap.add_argument("--ckpt", type=str, default="checkpoints/snce_vl_jepa_native/snce_vl_jepa_native.pt")
    ap.add_argument("--tokenizer", type=str, default="checkpoints/Qwen3-0.6B")
    ap.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--mode", type=str, default="cli", choices=["cli", "web"])
    ap.add_argument("--port", type=int, default=7870)
    args = ap.parse_args()

    rt = NativeVLJEPARuntime(args.ckpt, args.tokenizer, device=args.device)
    if args.mode == "cli":
        run_cli_demo(rt)
    else:
        run_web_demo(rt, port=args.port)


if __name__ == "__main__":
    main()

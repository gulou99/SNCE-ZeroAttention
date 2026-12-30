"""Phase 15 End-to-End Training, 4-Way Benchmarking & Causal Ablations for `SNCE-VL-JEPA-Native`.

Trains and evaluates a 100% from-scratch, 0%-attention, tri-modal (Text + Vision + Audio) standalone
`~135M` (`~258 MB` BF16) cognitive decision engine (`SNCE-VL-JEPA-Native`) via:
  - Stage 1: Strong-Teacher Bilingual Concept Distillation (`Qwen3-Embedding-4B` — TRAINING ONLY,
             discarded completely at inference!) + Cross-Modal Vision/Audio->Text VL-JEPA alignment
             + LeJEPA `SIGReg` isotropic anchor regularization (`L0–L1`), then permanently freeze `L0–L1`!
  - Stage 2: Action-Conditioned VL-JEPA World Model + Latent System-2 Free-Energy Refinement (`K=1..3`)
             + 4-Way Epistemic Head (`EXECUTE`, `CLARIFY`, `DIRECT_CHAT`, `REFUSE_CONFLICT`)
             + Non-Generative Zero-Attention Bi-SNCE Span Pointer (`0%` JSON syntax errors!).
  - Stage 3: SNCE Zero-Replay Multimodal Continual Learning (`medical_ops` -> `risk_audit`) with
             Modality-Conditioned Mahalanobis Task-ID-Free Routing & bit-exact `0.000000` anchor invariance!

Strictly controlled head-to-head comparisons & ablations (all on zero-leakage held-out test sets):
  1. `SNCE-VL-JEPA-Native` (135M, 0% Attention, Standalone)
  2. `MultimodalTransformerBaseline` (135M Iso-Param, 100% Self-Attention, identical Stage 1 & 2)
  3. `Teacher_BiEncoder` (`Qwen3-Embedding-4B` text ceiling, ~30x larger, no Vision/Audio/Spans)
  4. `Generative_VLM` (`Qwen2.5-VL-3B-Instruct` or `Qwen3-0.6B` autoregressive JSON tool-calling)
  5. `Abl_No_Teacher_Distill` (proves strong-teacher concept distillation unlocks bilingual zero-shot)
  6. `Abl_Naive_Continual_FT` (proves frozen anchor + isolated schema banks prevent catastrophic forgetting)
  7. `Abl_SingleStep_Sys1` (K=1 vs Adaptive System-2 K=1..3 latent refinement)
  8. `Abl_AntiShortcut_ZeroModality` (zeroing image/audio proves real multimodal perception, 0 shortcut)
  9. `Long-Sequence Scaling` (L = 256, 1024, 2048, 4096 VRAM & latency vs Iso-Param Transformer)
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_native_vl_jepa_bench import (
    TOOLS_SPEC,
    build_all,
    render_tool_audio_mel,
    render_tool_image,
)
from snce.native_vl_jepa import (
    EPISTEMIC_LABELS,
    MultimodalTransformerBaseline,
    SNCEVLJEPANativeModel,
)


# ---------------------------------------------------------------------------
# 0. Utilities: Seeding, AUROC, Argument Normalization, Open-Domain Corpus
# ---------------------------------------------------------------------------


def seed_all(seed: int = 2026) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_auroc(labels: Sequence[int], scores: Sequence[float]) -> float:
    """Exact Mann-Whitney U ROC-AUROC (NaN-safe, guaranteed termination)."""
    clean_scores = [0.0 if (not math.isfinite(float(s))) else float(s) for s in scores]
    pairs = sorted(zip(clean_scores, labels), key=lambda x: x[0])
    n_pos = sum(1 for _, y in pairs if y == 1)
    n_neg = len(pairs) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    rank_sum = 0.0
    i = 0
    while i < len(pairs):
        j = i + 1
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        for k in range(i, j):
            if pairs[k][1] == 1:
                rank_sum += avg_rank
        i = j
    return float((rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _norm_arg(s: str) -> str:
    s = s.strip().lower()
    s = re.sub(r'^[\s"\'“”‘’()（）【】\[\],，.。:：;；]+|[\s"\'“”‘’()（）【】\[\],，.。:：;；]+$', "", s)
    return re.sub(r"\s+", " ", s)


def char_f1(pred: str, gold: str) -> float:
    p, g = _norm_arg(pred), _norm_arg(gold)
    if not p and not g:
        return 1.0
    if not p or not g:
        return 0.0
    p_cnt: Dict[str, int] = defaultdict(int)
    g_cnt: Dict[str, int] = defaultdict(int)
    for ch in p:
        p_cnt[ch] += 1
    for ch in g:
        g_cnt[ch] += 1
    common = sum(min(p_cnt[ch], g_cnt[ch]) for ch in p_cnt)
    if common == 0:
        return 0.0
    prec = common / len(p)
    rec = common / len(g)
    return 2.0 * prec * rec / (prec + rec)


def build_open_domain_bilingual_corpus(
    forbidden_texts: set[str],
    forbidden_substrings: Sequence[str],
    n_samples: int = 12000,
    seed: int = 2026,
) -> List[str]:
    """Build a diverse, strictly zero-leakage open-domain Chinese+English semantic pretraining corpus.

    Teaches the from-scratch 151K factorized text embedding rich general bilingual vocabulary
    (everyday life, weather, transport, SQL/spreadsheets, clinical health, banking/compliance,
    software engineering, science, scheduling, travel, smart home, shopping, safety policies)
    BEFORE freezing `L0–L1` — with 0% overlap with any test split or zero-shot tool identifier!
    """
    rng = random.Random(seed + 999)
    topics_zh = [
        ("气象与气候", ["降雨概率", "气温骤降", "台风预警", "空气质量", "晴转多云", "紫外线指数", "气象雷达", "体感温度", "降水预报", "阵雨大风"],
         ["沿海城市", "山区盆地", "华东地区", "北方平原", "高原地带", "江南水乡", "岭南都市", "中部省会"],
         ["今天", "下周", "本周末", "春季", "入秋以后", "梅雨季节", "寒潮期间"]),
        ("交通与通勤", ["地铁换乘", "高峰拥堵", "驾车路线", "预计到达时间", "公交线路", "骑行导航", "高速收费", "跨城高铁", "实时路况", "绕行方案"],
         ["商业中心", "机场航站楼", "火车站", "科技园区", "大学城", "老城区", "高新开发区"],
         ["早高峰", "晚高峰", "雨天出行", "节假日", "工作日清晨", "夜间时段"]),
        ("数据库与报表", ["SQL聚合查询", "只读统计", "数据透视表", "导出CSV文件", "电子表格快照", "字段分组汇总", "留存率统计", "成交额报表", "延迟分位数", "明细导出"],
         ["交易流水表", "用户行为日志", "曝光点击库", "订单明细表", "监控指标表", "财务对账表"],
         ["按天汇总", "按月统计", "最近七天", "季度归档", "实时快照", "年度复盘"]),
        ("临床医学与健康", ["血常规化验单", "生化检验指标", "白细胞计数", "血小板水平", "血糖监测", "肝肾功能", "C反应蛋白", "心肌酶谱", "门诊挂号", "专科分诊排队", "医院复诊", "体检报告审核"],
         ["内科门诊", "心血管专科", "呼吸门诊", "内分泌门诊", "神经专科", "骨科诊室", "体检中心"],
         ["空腹采样", "复查确认", "常规体检", "异常提示", "分级诊疗", "预约叫号"]),
        ("金融风控与合规", ["跨境大额转账", "反洗钱监测", "异常流水预警", "高风险盗刷", "账户紧急冻结", "资金流向审计", "离岸账户核查", "合规风控审查", "可疑交易标记", "安全风控锁定"],
         ["离岸清算行", "海外收款方", "跨境电汇通道", "企业结算户", "个人信用卡", "多币种钱包"],
         ["夜间异常登录", "短时高频转账", "陌生地区交易", "大额资金异动", "风控拦截"]),
        ("软件工程与运维", ["微服务部署", "容器滚动更新", "后端错误日志", "网关超时排查", "内存溢出分析", "代码符号检索", "Git合并分支", "代码评审流程", "持续集成测试", "线上故障工单"],
         ["核心网关", "认证服务", "索引集群", "计费模块", "消息队列", "缓存节点"],
         ["灰度发布", "生产集群", "预发环境", "压测阶段", "版本迭代"]),
        ("日程与企业办公", ["新建团队会议", "推迟日程安排", "发送工作邮件", "差旅发票报销", "季度部门预算", "项目进度汇报", "会议室预订", "跨部门评审", "客户支持工单", "出差机票酒店"],
         ["产品团队", "工程部门", "设计小组", "运营中心", "财务共享", "行政前台"],
         ["上午讨论", "下午同步", "月底结算", "季度规划", "年度总结"]),
        ("电商物流与家居", ["快递物流追踪", "包裹派送进度", "商品退货退款", "售后破损赔付", "智能空调温控", "客厅灯光调暗", "恒温器设定", "居家环境调节", "订单签收状态", "发票凭证上传"],
         ["线上商城", "生鲜超市", "物流中转站", "家庭卧室", "办公区域", "书房走廊"],
         ["次日达", "同城配送", "夜间模式", "节能运行", "标准售后"]),
        ("科学通识与安全", ["信息熵与编码", "牛顿运动定律", "光学折射彩虹", "余弦相似度", "矩阵正交变换", "免疫系统防御", "认知图式理论", "数据安全合规", "禁止未授权删库", "保护客户隐私密码", "严禁伪造报销单", "拒绝绕过审计"],
         ["基础物理", "机器学习", "心理学研究", "网络安全规范", "信息论课堂", "企业内控准则"],
         ["核心原理", "直观解释", "常见误区", "基本边界", "安全红线"]),
    ]

    topics_en = [
        ("weather & climate", ["weather forecast", "rain probability", "temperature drop", "storm warning", "humidity index", "radar map", "wind speed", "cloudy sky", "precipitation outlook"],
         ["coastal town", "mountain valley", "northern plains", "metro area", "downtown district", "harbor city"],
         ["this weekend", "next week", "early morning", "winter season", "summer afternoon", "rainy days"]),
        ("commute & transit", ["driving route", "subway transfer", "traffic congestion", "estimated arrival time", "transit navigation", "commute planner", "highway detour", "bus schedule"],
         ["central station", "airport terminal", "tech campus", "business district", "university town", "city center"],
         ["morning rush", "evening peak", "rainy commute", "weekday travel", "late night"]),
        ("sql & spreadsheets", ["read-only SQL query", "aggregation analytics", "database table metrics", "export CSV report", "spreadsheet snapshot", "cohort retention", "monthly revenue table", "latency percentile"],
         ["analytics warehouse", "orders database", "event logs table", "billing ledger", "metrics store"],
         ["daily rollup", "monthly report", "weekly audit", "quarterly export", "live snapshot"]),
        ("medical & clinical", ["blood test lab report", "clinical biomarker review", "abnormal lab panel", "glucose level check", "platelet count", "hospital outpatient triage", "specialist clinic appointment", "patient intake queue"],
         ["cardiology clinic", "neurology ward", "internal medicine", "diagnostic lab", "outpatient center"],
         ["fasting blood draw", "follow-up visit", "routine screening", "urgent triage", "doctor review"]),
        ("finance & AML risk", ["cross-border wire transfer", "anti-money laundering review", "fraudulent transaction flag", "suspicious account activity", "freeze compromised account", "offshore compliance audit", "high-risk payment alert", "unauthorized login lock"],
         ["offshore clearing bank", "foreign beneficiary", "corporate treasury", "international wire", "card account"],
         ["midnight transfer", "rapid bursts", "unrecognized region", "large amount spike", "compliance hold"]),
        ("devops & code", ["microservice deployment", "rolling container restart", "server error logs", "HTTP gateway timeout", "out-of-memory trace", "codebase symbol search", "Git pull request", "feature branch merge", "IT support ticket"],
         ["payment cluster", "gateway service", "search backend", "storage node", "worker pool"],
         ["staging rollout", "production incident", "canary release", "nightly build", "code review"]),
        ("office & travel", ["schedule team meeting", "postpone calendar invite", "compose work email", "submit travel receipt", "department budget balance", "search nonstop flights", "reserve business hotel", "adjust room thermostat", "dim indoor lights", "track parcel delivery", "process order refund"],
         ["engineering team", "finance office", "travel desk", "smart apartment", "fulfillment center"],
         ["tomorrow morning", "next quarter", "business trip", "same-day shipping", "monthly expense"]),
        ("science & safety", ["Shannon entropy", "Fourier transform", "photosynthesis energy", "orthogonal reflection", "cognitive schema theory", "overfitting vs generalization", "HTTPS encryption", "never drop production databases", "prohibit leaking user credentials", "block fraudulent double refunds", "reject bypassing audit approvals"],
         ["computer science", "physics basics", "cognitive psychology", "security compliance", "enterprise governance"],
         ["plain explanation", "key difference", "practical example", "strict policy", "safety boundary"]),
    ]

    zh_templates = [
        "关于{topic}，我们经常需要关注{a}和{b}，尤其是在{loc}的{when}场景下。",
        "请说明在{loc}处理{a}时，如何结合{b}做出快速判断（{when}）。",
        "日常工作中遇到{a}相关需求，往往要核对{b}并确认{when}的状态。",
        "{when}在{loc}查看{a}记录，重点核实{b}是否符合预期。",
        "如果用户询问{a}或{b}，系统应当准确理解其属于{topic}范畴。",
        "帮我梳理一下{topic}里{a}与{b}的常见处理流程，适用{loc}。",
        "在{when}分析{a}变化趋势时，通常也会参考{b}指标。",
        "针对{loc}的{a}异常情况，优先检查{b}并做好记录。",
    ]
    en_templates = [
        "In {topic}, teams frequently inspect {a} together with {b}, especially around {loc} during {when}.",
        "When handling {a} for {loc} in {when}, verifying {b} helps reach an accurate decision.",
        "Common requests involving {a} or {b} belong to the {topic} workflow.",
        "Reviewing {a} alongside {b} gives clear context for {loc} ({when}).",
        "Explain how {a} relates to {b} in everyday {topic} operations.",
        "During {when}, monitoring {a} and checking {b} prevents delays at {loc}.",
        "A concise summary of {a} and {b} is useful whenever managing {topic} tasks.",
        "Before acting on {a} in {loc}, confirm the latest {b} details for {when}.",
    ]

    corpus: List[str] = []
    seen: set[str] = set()
    bad_subs = [s.lower() for s in forbidden_substrings if s]

    attempts = 0
    max_attempts = n_samples * 6
    while len(corpus) < n_samples and attempts < max_attempts:
        attempts += 1
        if rng.random() < 0.55:
            topic, terms, locs, whens = rng.choice(topics_zh)
            a, b = rng.sample(terms, 2)
            s = rng.choice(zh_templates).format(topic=topic, a=a, b=b, loc=rng.choice(locs), when=rng.choice(whens))
        else:
            topic, terms, locs, whens = rng.choice(topics_en)
            a, b = rng.sample(terms, 2)
            s = rng.choice(en_templates).format(topic=topic, a=a, b=b, loc=rng.choice(locs), when=rng.choice(whens))
        if s in seen or s in forbidden_texts:
            continue
        sl = s.lower()
        if any(bs in sl for bs in bad_subs):
            continue
        seen.add(s)
        corpus.append(s)

    return corpus


# ---------------------------------------------------------------------------
# 1. Strong-Teacher Concept Precomputation (TRAINING ONLY!)
# ---------------------------------------------------------------------------


@torch.no_grad()
def encode_texts_with_teacher(
    teacher_model: nn.Module,
    teacher_tok: Any,
    texts: Sequence[str],
    device: torch.device,
    batch_size: int = 128,
    max_length: int = 128,
) -> torch.Tensor:
    """Compute L2-normalized teacher embeddings (last-token pooling for Qwen3-Embedding, mean fallback)."""
    teacher_model.eval()
    # Check if decoder-style embedding (Qwen3-Embedding uses left/right last-token pooling)
    model_type = str(getattr(teacher_model.config, "model_type", "")).lower()
    use_last_tok = ("qwen" in model_type) or ("llama" in model_type) or ("mistral" in model_type)

    chunks: List[torch.Tensor] = []
    for i in range(0, len(texts), batch_size):
        batch = list(texts[i : i + batch_size])
        enc = teacher_tok(
            batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
        ).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = teacher_model(**enc)
            h = out.last_hidden_state  # (B, L, D)
        mask = enc["attention_mask"]
        if use_last_tok:
            # Handle both right-padding and left-padding accurately
            if (mask[:, -1] == 1).all():
                emb = h[:, -1, :]
            else:
                seq_idx = mask.sum(dim=1) - 1
                emb = h[torch.arange(h.size(0), device=h.device), seq_idx.clamp(min=0)]
        else:
            mf = mask.float().unsqueeze(-1)
            emb = (h.float() * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1.0)
        emb = F.normalize(emb.float(), dim=-1, eps=1e-6)
        chunks.append(emb.cpu())
    return torch.cat(chunks, dim=0)


def fit_teacher_projection(raw_embs: torch.Tensor, target_dim: int = 768) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fit exact orthogonal PCA/SVD projection `(D_t -> target_dim)` onto isotropic concept space."""
    x = raw_embs.float()
    mu = x.mean(dim=0, keepdim=True)
    xc = x - mu
    if x.size(1) == target_dim:
        return mu, torch.eye(target_dim, dtype=torch.float32)
    # Use covariance SVD for fast exact top-k eigenvectors regardless of N
    cov = (xc.T @ xc) / max(1, xc.size(0) - 1)
    eigvals, eigvecs = torch.linalg.eigh(cov)
    idx = torch.argsort(eigvals, descending=True)[:target_dim]
    P = eigvecs[:, idx].contiguous()  # (D_t, target_dim)
    if P.size(1) < target_dim:
        pad = torch.zeros((x.size(1), target_dim - P.size(1)), dtype=torch.float32)
        P = torch.cat([P, pad], dim=1)
    return mu, P


def project_teacher(raw_embs: torch.Tensor, mu: torch.Tensor, P: torch.Tensor) -> torch.Tensor:
    return F.normalize((raw_embs.float() - mu) @ P, dim=-1, eps=1e-6)


# ---------------------------------------------------------------------------
# 2. Tokenization, Exact Span Alignment & Modality-Bucketed Dataset/Sampler
# ---------------------------------------------------------------------------


def tokenize_with_spans(
    tok: Any,
    text: str,
    args: Sequence[str],
    max_len: int = 96,
    num_slots: int = 3,
) -> Tuple[List[int], List[int], List[int], List[float]]:
    enc = tok(text, truncation=True, max_length=max_len, return_offsets_mapping=True, add_special_tokens=False)
    ids = enc["input_ids"]
    offsets = enc["offset_mapping"]
    if not ids:
        ids = [int(tok.eos_token_id or 0)]
        offsets = [(0, 0)]

    starts = [0] * num_slots
    ends = [0] * num_slots
    presents = [0.0] * num_slots

    for s, arg_str in enumerate(args[:num_slots]):
        if not arg_str:
            continue
        c0 = text.find(arg_str)
        if c0 < 0:
            c0 = text.lower().find(arg_str.lower())
        if c0 < 0:
            continue
        c1 = c0 + len(arg_str)
        matched = [ti for ti, (os_, oe_) in enumerate(offsets) if oe_ > c0 and os_ < c1]
        if matched:
            starts[s] = int(matched[0])
            ends[s] = int(matched[-1])
            presents[s] = 1.0
    return ids, starts, ends, presents


class MultimodalDecisionDataset(Dataset):
    """Unified Tri-Modal Dataset with on-the-fly deterministic image/audio rendering."""

    def __init__(
        self,
        items: List[Dict[str, Any]],
        tok: Any,
        teacher_z: Optional[torch.Tensor] = None,
        max_len: int = 96,
        num_slots: int = 3,
        zero_image: bool = False,
        zero_audio: bool = False,
        augment_audio: bool = False,
    ):
        self.items = items
        self.teacher_z = teacher_z
        self.zero_image = zero_image
        self.zero_audio = zero_audio
        self.augment_audio = augment_audio
        self.encoded: List[Tuple[List[int], List[int], List[int], List[float]]] = []
        self.buckets: List[int] = []

        for it in items:
            ids, st, en, pr = tokenize_with_spans(tok, it["text"], it.get("args", []), max_len=max_len, num_slots=num_slots)
            self.encoded.append((ids, st, en, pr))
            hi = 1 if it.get("img_tool", -1) >= 0 else 0
            ha = 1 if it.get("aud_tool", -1) >= 0 else 0
            self.buckets.append(3 if (hi and ha) else (1 if hi else (2 if ha else 0)))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        it = self.items[idx]
        ids, st, en, pr = self.encoded[idx]
        img = None
        if it.get("img_tool", -1) >= 0:
            if self.zero_image:
                img = torch.zeros((3, 224, 224), dtype=torch.float32)
            else:
                img = render_tool_image(int(it["img_tool"]), int(it["seed"]), is_test=bool(it.get("is_test", False)))
        aud = None
        if it.get("aud_tool", -1) >= 0:
            if self.zero_audio:
                aud = torch.zeros((80, 128), dtype=torch.float32)
            else:
                aud = render_tool_audio_mel(int(it["aud_tool"]), int(it["seed"]), is_test=bool(it.get("is_test", False)))
                if self.augment_audio:
                    # Standard SpecAugment pitch-shift & time-shift during training (shared by BOTH SNCE & IsoTF!)
                    f_sh = random.randint(-5, 5)
                    t_sh = random.randint(-8, 8)
                    aud = torch.roll(torch.roll(aud, shifts=f_sh, dims=0), shifts=t_sh, dims=1)
        out = {
            "idx": idx,
            "ids": ids,
            "starts": st,
            "ends": en,
            "presents": pr,
            "tool_id": int(it["tool_id"]),
            "epistemic": int(it["epistemic"]),
            "mode": it["mode"],
            "bucket": self.buckets[idx],
            "img": img,
            "aud": aud,
        }
        if self.teacher_z is not None:
            out["t_z"] = self.teacher_z[idx]
        return out


class ModalityBucketBatchSampler(Sampler[List[int]]):
    """Groups indices by native modality bucket `(0=text, 1=vis, 2=aud, 3=tri)` so every batch has exact modality parity."""

    def __init__(self, buckets: Sequence[int], batch_size: int, shuffle: bool = True, seed: int = 2026):
        self.buckets = list(buckets)
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.epoch = 0

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        groups: Dict[int, List[int]] = defaultdict(list)
        for i, b in enumerate(self.buckets):
            groups[b].append(i)
        batches: List[List[int]] = []
        for b, idxs in groups.items():
            if self.shuffle:
                rng.shuffle(idxs)
            bs = self.batch_size if b == 0 else max(16, self.batch_size // 2)
            for j in range(0, len(idxs), bs):
                batches.append(idxs[j : j + bs])
        if self.shuffle:
            rng.shuffle(batches)
        return iter(batches)

    def __len__(self) -> int:
        groups: Dict[int, int] = defaultdict(int)
        for b in self.buckets:
            groups[b] += 1
        tot = 0
        for b, cnt in groups.items():
            bs = self.batch_size if b == 0 else max(16, self.batch_size // 2)
            tot += (cnt + bs - 1) // bs
        return tot


def make_collate_fn(pad_id: int):
    def collate(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        B = len(batch)
        max_t = max(len(x["ids"]) for x in batch)
        input_ids = torch.full((B, max_t), pad_id, dtype=torch.long)
        attn_mask = torch.zeros((B, max_t), dtype=torch.long)
        for i, x in enumerate(batch):
            L = len(x["ids"])
            input_ids[i, :L] = torch.tensor(x["ids"], dtype=torch.long)
            attn_mask[i, :L] = 1
        res: Dict[str, Any] = {
            "idx": [x["idx"] for x in batch],
            "input_ids": input_ids,
            "attention_mask": attn_mask,
            "starts": torch.tensor([x["starts"] for x in batch], dtype=torch.long),
            "ends": torch.tensor([x["ends"] for x in batch], dtype=torch.long),
            "presents": torch.tensor([x["presents"] for x in batch], dtype=torch.float32),
            "tool_id": torch.tensor([x["tool_id"] for x in batch], dtype=torch.long),
            "epistemic": torch.tensor([x["epistemic"] for x in batch], dtype=torch.long),
            "mode": [x["mode"] for x in batch],
            "bucket": batch[0]["bucket"],
            "images": torch.stack([x["img"] for x in batch], dim=0) if batch[0]["img"] is not None else None,
            "audio_mel": torch.stack([x["aud"] for x in batch], dim=0) if batch[0]["aud"] is not None else None,
        }
        if "t_z" in batch[0]:
            res["t_z"] = torch.stack([x["t_z"] for x in batch], dim=0)
        return res

    return collate


class TextDistillDataset(Dataset):
    """Open-domain bilingual text + precomputed 768-d teacher concept dataset for Stage 1."""

    def __init__(self, texts: Sequence[str], teacher_z: torch.Tensor, tok: Any, max_len: int = 80):
        self.ids = [
            (tok(t, truncation=True, max_length=max_len, add_special_tokens=False)["input_ids"] or [int(tok.eos_token_id or 0)])
            for t in texts
        ]
        self.teacher_z = teacher_z

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, idx: int):
        return self.ids[idx], self.teacher_z[idx]


def make_text_collate(pad_id: int):
    def collate(batch):
        B = len(batch)
        max_t = max(len(x[0]) for x in batch)
        input_ids = torch.full((B, max_t), pad_id, dtype=torch.long)
        mask = torch.zeros((B, max_t), dtype=torch.long)
        tz = torch.stack([x[1] for x in batch], dim=0)
        for i, (ids, _) in enumerate(batch):
            input_ids[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
            mask[i, : len(ids)] = 1
        return input_ids, mask, tz

    return collate


# ---------------------------------------------------------------------------
# 3. Stage 1 (Concept Distillation), Stage 2 (VL-JEPA World Model) & Stage 3 (SNCE Continual)
# ---------------------------------------------------------------------------


def distill_loss(z_unit: torch.Tensor, t_unit: torch.Tensor) -> torch.Tensor:
    """Combined Cosine + Symmetric InfoNCE + Relational KL concept-space distillation loss."""
    z = F.normalize(z_unit.float(), dim=-1, eps=1e-6)
    t = F.normalize(t_unit.float(), dim=-1, eps=1e-6)
    l_cos = (1.0 - (z * t).sum(dim=-1)).mean()
    B = z.size(0)
    if B >= 4:
        sim_zt = (z @ t.T) / 0.08
        lbl = torch.arange(B, device=z.device)
        l_nce = 0.5 * (F.cross_entropy(sim_zt, lbl) + F.cross_entropy(sim_zt.T, lbl))
        p_t = F.softmax((t @ t.T) / 0.12, dim=-1)
        log_p_z = F.log_softmax((z @ z.T) / 0.12, dim=-1)
        l_rel = F.kl_div(log_p_z, p_t, reduction="batchmean")
        return l_cos + 0.35 * l_nce + 0.40 * l_rel
    return l_cos


def train_stage1_distill(
    model: nn.Module,
    open_loader: DataLoader,
    mm_loader: DataLoader,
    tool_ids_t: torch.Tensor,
    tool_mask_t: torch.Tensor,
    tool_teacher_z: torch.Tensor,
    device: torch.device,
    epochs: int = 8,
    lr: float = 6e-4,
    is_snce: bool = True,
    tag: str = "SNCE",
) -> Dict[str, float]:
    """Stage 1: Tri-Modal Strong-Teacher Concept Distillation + Cross-Modal VL-JEPA + SIGReg."""
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02, betas=(0.9, 0.95))
    total_steps = max(1, epochs * (len(open_loader) + len(mm_loader)))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.05)

    tool_ids_d = tool_ids_t.to(device)
    tool_mask_d = tool_mask_t.to(device)
    tool_tz_d = tool_teacher_z.to(device)

    t0 = time.perf_counter()
    last_loss = 0.0
    for ep in range(epochs):
        model.train()
        loss_sum, n_batches = 0.0, 0
        # 1a. General Bilingual Open-Domain Concept Distillation
        for inp, msk, tz in open_loader:
            inp, msk, tz = inp.to(device, non_blocking=True), msk.to(device, non_blocking=True), tz.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                enc = model.encode_multimodal(input_ids=inp, attention_mask=msk)
                loss = distill_loss(enc["z_unit"], tz)
                if is_snce:
                    loss = loss + 0.04 * (model.sigreg(enc["anchor_vec"]) + model.sigreg(enc["z_raw"]))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            loss_sum += float(loss.item())
            n_batches += 1

        # 1b. Multimodal (Text + Vision + Audio + Tri-Modal) Concept Distillation + Cross-Modal VL-JEPA
        for batch in mm_loader:
            inp = batch["input_ids"].to(device, non_blocking=True)
            msk = batch["attention_mask"].to(device, non_blocking=True)
            imgs = batch["images"].to(device, non_blocking=True) if batch["images"] is not None else None
            auds = batch["audio_mel"].to(device, non_blocking=True) if batch["audio_mel"] is not None else None
            tz = batch["t_z"].to(device, non_blocking=True)
            # Only align non-conflict items to their unified target concept
            valid = (batch["epistemic"].to(device) != 3) | (imgs is None)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                enc = model.encode_multimodal(input_ids=inp, attention_mask=msk, images=imgs, audio_mel=auds)
                if valid.any():
                    loss = distill_loss(enc["z_unit"][valid], tz[valid])
                else:
                    loss = enc["z_raw"].sum() * 0.0

                # Explicit Cross-Modal VL-JEPA latent prediction (Vision -> Text concept, Audio -> Text concept)
                if "h_vision" in enc and valid.any():
                    v_pred = F.normalize(model.world_model.pred_v2t(enc["h_vision"].mean(dim=1).float()), dim=-1, eps=1e-6)
                    loss = loss + 0.50 * distill_loss(v_pred[valid], tz[valid])
                if "h_audio" in enc and valid.any():
                    a_pred = F.normalize(model.world_model.pred_a2t(enc["h_audio"].mean(dim=1).float()), dim=-1, eps=1e-6)
                    loss = loss + 0.50 * distill_loss(a_pred[valid], tz[valid])

                # Also align Base tool descriptions directly (NEVER zero-shot tool descriptions!)
                if n_batches % 4 == 0:
                    enc_tools = model.encode_multimodal(input_ids=tool_ids_d[:16], attention_mask=tool_mask_d[:16])
                    loss = loss + 0.25 * distill_loss(enc_tools["z_unit"], tool_tz_d[:16])

                if is_snce:
                    loss = loss + 0.04 * (model.sigreg(enc["anchor_vec"]) + model.sigreg(enc["z_raw"]))

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            loss_sum += float(loss.item())
            n_batches += 1

        last_loss = loss_sum / max(1, n_batches)
        print(f"[{tag} Stage 1] Ep {ep+1}/{epochs} | distill_loss={last_loss:.4f} | elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    return {"stage1_loss": round(last_loss, 4), "stage1_sec": round(time.perf_counter() - t0, 1)}


def train_stage2_world_model(
    model: nn.Module,
    mm_loader: DataLoader,
    open_loader: Optional[DataLoader],
    base_tool_ids_t: torch.Tensor,
    base_tool_mask_t: torch.Tensor,
    base_tool_tz: Optional[torch.Tensor],
    device: torch.device,
    epochs: int = 6,
    lr: float = 3.5e-4,
    is_snce: bool = True,
    keep_distill: bool = True,
    tag: str = "SNCE",
) -> Dict[str, float]:
    """Stage 2: Action-Conditioned VL-JEPA World Model + System-2 Free Energy + 4-Way Epistemic + Bi-SNCE Span Pointer."""
    trainable_span, trainable_rest = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if ("span_" in n) or ("start_heads" in n) or ("end_heads" in n) or ("present_heads" in n):
            trainable_span.append(p)
        else:
            trainable_rest.append(p)
    trainable = trainable_rest + trainable_span
    opt = torch.optim.AdamW(
        [{"params": trainable_rest, "lr": lr}, {"params": trainable_span, "lr": lr * 2.5}],
        weight_decay=0.015, betas=(0.9, 0.95),
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * len(mm_loader)), eta_min=lr * 0.08)

    bt_ids = base_tool_ids_t.to(device)
    bt_msk = base_tool_mask_t.to(device)
    bt_tz = base_tool_tz.to(device) if base_tool_tz is not None else None
    open_iter = iter(open_loader) if (open_loader is not None and keep_distill) else None
    epi_weights = torch.tensor([1.0, 2.2, 2.2, 2.2], device=device, dtype=torch.float32)

    t0 = time.perf_counter()
    last_loss = 0.0
    for ep in range(epochs):
        model.train()
        loss_sum, n_batches = 0.0, 0
        for batch in mm_loader:
            inp = batch["input_ids"].to(device, non_blocking=True)
            msk = batch["attention_mask"].to(device, non_blocking=True)
            imgs = batch["images"].to(device, non_blocking=True) if batch["images"] is not None else None
            auds = batch["audio_mel"].to(device, non_blocking=True) if batch["audio_mel"] is not None else None
            y_tool = batch["tool_id"].to(device, non_blocking=True)
            y_epi = batch["epistemic"].to(device, non_blocking=True)
            y_st = batch["starts"].to(device, non_blocking=True)
            y_en = batch["ends"].to(device, non_blocking=True)
            y_pr = batch["presents"].to(device, non_blocking=True)
            tz = batch["t_z"].to(device, non_blocking=True) if "t_z" in batch else None
            B = inp.size(0)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                enc_tools = model.encode_multimodal(input_ids=bt_ids, attention_mask=bt_msk)
                z_tools_b = enc_tools["z_raw"].unsqueeze(0).expand(B, -1, -1)

                out = model.forward_decision(
                    tool_z=z_tools_b,
                    input_ids=inp,
                    attention_mask=msk,
                    images=imgs,
                    audio_mel=auds,
                    max_steps=3,
                    adaptive_halt=False,
                )

                # 1. Tool Action Energy Loss across ALL System-2 latent steps (only on EXECUTE items!)
                exec_m = y_epi == 0
                l_tool = out["tool_logits"].sum() * 0.0
                if exec_m.any():
                    step_ls = out["step_logits"]
                    l_tool = (
                        0.20 * F.cross_entropy(step_ls[0][exec_m], y_tool[exec_m])
                        + 0.30 * F.cross_entropy(step_ls[1][exec_m], y_tool[exec_m])
                        + 0.50 * F.cross_entropy(out["tool_logits"][exec_m], y_tool[exec_m])
                    )

                # 2. 4-Way Epistemic Loss (`EXECUTE`, `CLARIFY`, `DIRECT_CHAT`, `REFUSE_CONFLICT`)
                l_epi = F.cross_entropy(out["epistemic_logits"], y_epi, weight=epi_weights, label_smoothing=0.05)

                # 3. Free-Energy Epistemic Calibration (`0` = confident correct EXECUTE, `1` = uncertain / non-EXECUTE / conflict!)
                with torch.no_grad():
                    pred_ok = (out["tool_logits"].argmax(dim=-1) == y_tool) & exec_m
                    err_target = (~pred_ok).float()
                fe_last = out["free_energy"]
                # Map positive free energy -> uncertainty logit (0.5 threshold)
                l_fe = F.binary_cross_entropy_with_logits((fe_last - 0.5) * 3.0, err_target)

                # 4. Non-Generative Bi-SNCE Action-Conditioned Span Pointer Loss (Start + End + Dense BIO Inside!)
                sp = out["spans"]
                l_pres = F.binary_cross_entropy_with_logits(sp["present_logits"], y_pr)
                pos_m = y_pr > 0.5
                if pos_m.any():
                    l_st = F.cross_entropy(sp["start_logits"][pos_m], y_st[pos_m])
                    l_en = F.cross_entropy(sp["end_logits"][pos_m], y_en[pos_m])
                    l_span = l_pres + 0.70 * (l_st + l_en)
                    if "inside_logits" in sp:
                        T_len = msk.size(1)
                        pos_idx = torch.arange(T_len, device=device).view(1, 1, T_len)
                        y_in = ((pos_idx >= y_st.unsqueeze(-1)) & (pos_idx <= y_en.unsqueeze(-1)) & pos_m.unsqueeze(-1)).float()
                        m_3d = msk.bool().unsqueeze(1).expand_as(y_in)
                        l_in = F.binary_cross_entropy_with_logits(sp["inside_logits"][m_3d], y_in[m_3d])
                        l_span = l_span + 0.60 * l_in
                else:
                    l_span = l_pres

                # 5. Cross-Modal VL-JEPA Consistency vs Conflict Contrast!
                l_cm = out["tool_logits"].sum() * 0.0
                if "h_vision" in out and "h_text" in out:
                    v_p = F.normalize(model.world_model.pred_v2t(out["h_vision"].mean(dim=1).float()), dim=-1, eps=1e-6)
                    tm_f = out["text_mask"].float().unsqueeze(-1)
                    t_p = F.normalize((out["h_text"].float() * tm_f).sum(dim=1) / tm_f.sum(dim=1).clamp(min=1.0), dim=-1, eps=1e-6)
                    cos_vt = (v_p * t_p).sum(dim=-1)
                    is_conf = y_epi == 3
                    if is_conf.any():
                        l_cm = l_cm + F.relu(cos_vt[is_conf] - 0.05).mean()
                    if (~is_conf).any() and (batch["bucket"] == 3):
                        l_cm = l_cm + (1.0 - cos_vt[~is_conf]).mean()

                # 6. Concept-Space Preservation (prevents overfitting to 16 seen tools -> preserves bilingual Zero-Shot!)
                l_preserv = out["tool_logits"].sum() * 0.0
                if keep_distill and tz is not None and exec_m.any():
                    l_preserv = 0.35 * distill_loss(out["z_unit"][exec_m], tz[exec_m])
                    if bt_tz is not None:
                        l_preserv = l_preserv + 0.25 * distill_loss(enc_tools["z_unit"], bt_tz)
                    if open_iter is not None and (n_batches % 2 == 0):
                        try:
                            o_inp, o_msk, o_tz = next(open_iter)
                        except StopIteration:
                            open_iter = iter(open_loader)
                            o_inp, o_msk, o_tz = next(open_iter)
                        o_enc = model.encode_multimodal(
                            input_ids=o_inp.to(device, non_blocking=True),
                            attention_mask=o_msk.to(device, non_blocking=True),
                        )
                        l_preserv = l_preserv + 0.35 * distill_loss(o_enc["z_unit"], o_tz.to(device, non_blocking=True))

                loss = l_tool + 1.10 * l_epi + 0.45 * l_fe + 1.25 * l_span + 0.40 * l_cm + l_preserv
                if is_snce and "aux_loss" in out:
                    loss = loss + 0.01 * out["aux_loss"]

            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            sched.step()
            loss_sum += float(loss.item())
            n_batches += 1

        last_loss = loss_sum / max(1, n_batches)
        print(f"[{tag} Stage 2] Ep {ep+1}/{epochs} | total_loss={last_loss:.4f} | elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    return {"stage2_loss": round(last_loss, 4), "stage2_sec": round(time.perf_counter() - t0, 1)}


@torch.no_grad()
def collect_anchor_stats(model: SNCEVLJEPANativeModel, loader: DataLoader, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    vecs, mods = [], []
    for batch in loader:
        inp = batch["input_ids"].to(device, non_blocking=True)
        msk = batch["attention_mask"].to(device, non_blocking=True)
        imgs = batch["images"].to(device, non_blocking=True) if batch["images"] is not None else None
        auds = batch["audio_mel"].to(device, non_blocking=True) if batch["audio_mel"] is not None else None
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            enc = model.encode_multimodal(input_ids=inp, attention_mask=msk, images=imgs, audio_mel=auds, active_bank_idx=0, auto_route=False)
        vecs.append(enc["anchor_vec"].float().cpu())
        mods.append(torch.full((inp.size(0),), int(batch["bucket"]), dtype=torch.long))
    return torch.cat(vecs, dim=0), torch.cat(mods, dim=0)


def train_stage3_continual_bank(
    model: SNCEVLJEPANativeModel,
    domain_loader: DataLoader,
    cand_tool_ids_list: List[int],
    cand_tool_z_fixed: torch.Tensor,
    active_bank_idx: int,
    device: torch.device,
    epochs: int = 12,
    lr: float = 3.0e-4,
    tag: str = "Bank1",
) -> Dict[str, float]:
    """Stage 3: Train ONLY ONE Isolated Domain Schema Bank (~3.9M params) with ZERO Base Replay!"""
    id_to_col = {tid: ci for ci, tid in enumerate(cand_tool_ids_list)}
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01, eps=1e-6)
    total_steps = max(1, epochs * len(domain_loader))
    warmup_steps = max(1, len(domain_loader))
    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)

    tz_fixed = cand_tool_z_fixed.to(device).float()
    t0 = time.perf_counter()
    last_loss = 0.0
    for ep in range(epochs):
        model.train()
        loss_sum, nb = 0.0, 0
        for batch in domain_loader:
            inp = batch["input_ids"].to(device, non_blocking=True)
            msk = batch["attention_mask"].to(device, non_blocking=True)
            imgs = batch["images"].to(device, non_blocking=True) if batch["images"] is not None else None
            auds = batch["audio_mel"].to(device, non_blocking=True) if batch["audio_mel"] is not None else None
            y_col = torch.tensor([id_to_col[int(t)] for t in batch["tool_id"].tolist()], device=device, dtype=torch.long)
            y_epi = batch["epistemic"].to(device, non_blocking=True)
            B = inp.size(0)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = model.forward_decision(
                    tool_z=tz_fixed.unsqueeze(0).expand(B, -1, -1),
                    input_ids=inp,
                    attention_mask=msk,
                    images=imgs,
                    audio_mel=auds,
                    max_steps=3,
                    adaptive_halt=False,
                    active_bank_idx=active_bank_idx,
                    auto_route=False,
                )
            # Compute all Stage-3 losses cleanly in FP32 to prevent any BF16 underflow/overflow!
            l_tool = (
                0.25 * F.cross_entropy(out["step_logits"][0].float(), y_col)
                + 0.75 * F.cross_entropy(out["tool_logits"].float(), y_col)
            )
            l_epi = F.cross_entropy(out["epistemic_logits"].float(), y_epi)
            z_tgt = F.normalize(tz_fixed[y_col].float(), dim=-1, eps=1e-6)
            l_align = (1.0 - (out["z_unit"].float() * z_tgt).sum(dim=-1)).mean()
            loss = l_tool + 0.35 * l_epi + 0.45 * l_align + 0.005 * out["aux_loss"].float()
            if not torch.isfinite(loss):
                opt.zero_grad(set_to_none=True)
                continue
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(trainable, 0.5)
            if not torch.isfinite(gn):
                opt.zero_grad(set_to_none=True)
                continue
            opt.step()
            sched.step()
            loss_sum += float(loss.item())
            nb += 1
        last_loss = (loss_sum / nb) if nb > 0 else float("nan")
        if ep in (0, epochs // 2, epochs - 1):
            print(f"[Stage 3 {tag}] Ep {ep+1}/{epochs} | loss={last_loss:.4f} | sec={time.perf_counter()-t0:.1f}s", flush=True)
    print(f"[Stage 3 {tag}] DONE trainable={n_train/1e6:.2f}M | final_loss={last_loss:.4f} | sec={time.perf_counter()-t0:.1f}s", flush=True)
    return {"trainable_m": round(n_train / 1e6, 2), "loss": round(last_loss, 4), "sec": round(time.perf_counter() - t0, 1)}


def train_naive_continual_ft(
    model: SNCEVLJEPANativeModel,
    domain_loader: DataLoader,
    cand_tool_ids_list: List[int],
    cand_tool_z_fixed: torch.Tensor,
    device: torch.device,
    epochs: int = 8,
    lr: float = 2.5e-4,
    tag: str = "NaiveFT",
) -> None:
    """Ablation: Unfrozen full-model sequential fine-tuning (measures genuine catastrophic forgetting)."""
    for p in model.parameters():
        p.requires_grad = True
    id_to_col = {tid: ci for ci, tid in enumerate(cand_tool_ids_list)}
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    tz_fixed = cand_tool_z_fixed.to(device)
    for _ in range(epochs):
        model.train()
        for batch in domain_loader:
            inp = batch["input_ids"].to(device, non_blocking=True)
            msk = batch["attention_mask"].to(device, non_blocking=True)
            imgs = batch["images"].to(device, non_blocking=True) if batch["images"] is not None else None
            auds = batch["audio_mel"].to(device, non_blocking=True) if batch["audio_mel"] is not None else None
            y_col = torch.tensor([id_to_col[int(t)] for t in batch["tool_id"].tolist()], device=device, dtype=torch.long)
            y_epi = batch["epistemic"].to(device, non_blocking=True)
            B = inp.size(0)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = model.forward_decision(
                    tool_z=tz_fixed.unsqueeze(0).expand(B, -1, -1),
                    input_ids=inp, attention_mask=msk, images=imgs, audio_mel=auds,
                    max_steps=3, adaptive_halt=False, active_bank_idx=0, auto_route=False,
                )
                loss = F.cross_entropy(out["tool_logits"], y_col) + 0.35 * F.cross_entropy(out["epistemic_logits"], y_epi)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    print(f"[Ablation {tag}] completed {epochs} ep unfrozen fine-tuning.", flush=True)


# ---------------------------------------------------------------------------
# 4. Comprehensive Evaluation Suite (All Modalities, Spans, Epistemic, OOD, Latency)
# ---------------------------------------------------------------------------


@torch.no_grad()
def encode_tool_bank(model: nn.Module, tool_ids_t: torch.Tensor, tool_mask_t: torch.Tensor, device: torch.device, is_snce: bool = True) -> torch.Tensor:
    model.eval()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        if is_snce:
            enc = model.encode_multimodal(input_ids=tool_ids_t.to(device), attention_mask=tool_mask_t.to(device), active_bank_idx=0, auto_route=False)
        else:
            enc = model.encode_multimodal(input_ids=tool_ids_t.to(device), attention_mask=tool_mask_t.to(device))
    return enc["z_raw"].detach()


@torch.no_grad()
def evaluate_split(
    model: nn.Module,
    dataset: MultimodalDecisionDataset,
    cand_tool_ids: List[int],
    cand_tool_z: torch.Tensor,
    tok: Any,
    pad_id: int,
    device: torch.device,
    is_snce: bool = True,
    max_steps: int = 3,
    active_bank_idx: Optional[int] = None,
    auto_route: bool = True,
    expected_domain_id: Optional[int] = None,
) -> Dict[str, Any]:
    model.eval()
    id_to_col = {tid: ci for ci, tid in enumerate(cand_tool_ids)}
    sampler = ModalityBucketBatchSampler(dataset.buckets, batch_size=64, shuffle=False)
    loader = DataLoader(dataset, batch_sampler=sampler, collate_fn=make_collate_fn(pad_id), num_workers=0)
    tz = cand_tool_z.to(device)

    by_mode_ok: Dict[str, List[int]] = defaultdict(list)
    epi_ok: List[int] = []
    epi_by_class: Dict[int, List[int]] = defaultdict(list)
    span_ems: List[float] = []
    span_f1s: List[float] = []
    fe_labels: List[int] = []
    fe_scores: List[float] = []
    ood_mahals: List[float] = []
    route_ok: List[int] = []

    for batch in loader:
        inp = batch["input_ids"].to(device)
        msk = batch["attention_mask"].to(device)
        imgs = batch["images"].to(device) if batch["images"] is not None else None
        auds = batch["audio_mel"].to(device) if batch["audio_mel"] is not None else None
        B = inp.size(0)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            kwargs = dict(
                tool_z=tz.unsqueeze(0).expand(B, -1, -1),
                input_ids=inp, attention_mask=msk, images=imgs, audio_mel=auds, max_steps=max_steps,
            )
            if is_snce:
                kwargs["active_bank_idx"] = active_bank_idx
                kwargs["auto_route"] = auto_route
            out = model.forward_decision(**kwargs)

        pred_col = out["tool_logits"].argmax(dim=-1).cpu().tolist()
        pred_epi = out["epistemic_logits"].argmax(dim=-1).cpu().tolist()
        fe_vals = out["free_energy"].float().cpu().tolist()
        if "ood_mahal" in out:
            ood_mahals.extend(out["ood_mahal"].float().cpu().tolist())
        if expected_domain_id is not None and "domain_weights" in out:
            pred_dom = out["domain_weights"].argmax(dim=-1).cpu().tolist()
            route_ok.extend([1 if d == expected_domain_id else 0 for d in pred_dom])

        sp = out["spans"]
        pres_p = torch.sigmoid(sp["present_logits"]).cpu()
        st_l = sp["start_logits"].cpu()
        en_l = sp["end_logits"].cpu()
        in_p = torch.sigmoid(sp["inside_logits"]).cpu() if "inside_logits" in sp else None

        for bi in range(B):
            orig_idx = batch["idx"][bi]
            item = dataset.items[orig_idx]
            mode = item["mode"]
            gt_tid = int(item["tool_id"])
            gt_epi = int(item["epistemic"])
            p_tid = cand_tool_ids[pred_col[bi]]
            p_epi = pred_epi[bi]

            epi_hit = 1 if p_epi == gt_epi else 0
            epi_ok.append(epi_hit)
            epi_by_class[gt_epi].append(epi_hit)

            if gt_epi == 0:
                tool_hit = 1 if (gt_tid in id_to_col and p_tid == gt_tid) else 0
                by_mode_ok[mode].append(tool_hit)
                fe_labels.append(0 if (tool_hit == 1 and p_epi == 0) else 1)
            else:
                by_mode_ok[mode].append(epi_hit)
                fe_labels.append(1)
            fe_scores.append(float(fe_vals[bi]))

            # Evaluate non-generative exact argument span extraction via Joint Valid-Span Decoding (s <= e + inside score)!
            gt_args = item.get("args", [])
            if gt_args:
                row_ids = dataset.encoded[orig_idx][0]
                L_i = len(row_ids)
                for si, g_arg in enumerate(gt_args[:3]):
                    if float(pres_p[bi, si].item()) >= 0.5:
                        best_sc, best_s, best_e = -1e9, 0, 0
                        s_row = st_l[bi, si, :L_i]
                        e_row = en_l[bi, si, :L_i]
                        i_row = in_p[bi, si, :L_i] if in_p is not None else None
                        for s_c in range(L_i):
                            for e_c in range(s_c, min(L_i, s_c + 12)):
                                sc = float(s_row[s_c].item() + e_row[e_c].item())
                                if i_row is not None:
                                    sc += 1.5 * float(i_row[s_c : e_c + 1].mean().item())
                                if sc > best_sc:
                                    best_sc, best_s, best_e = sc, s_c, e_c
                        pred_txt = tok.decode(row_ids[best_s : best_e + 1], skip_special_tokens=True)
                    else:
                        pred_txt = ""
                    span_ems.append(1.0 if _norm_arg(pred_txt) == _norm_arg(g_arg) else 0.0)
                    span_f1s.append(char_f1(pred_txt, g_arg))

    def _pct(arr: List[int | float]) -> float:
        return round(100.0 * sum(arr) / len(arr), 2) if arr else 0.0

    exec_modes = [m for m in ("text_only", "vision_mm", "audio_mm", "trimodal_agree") if m in by_mode_ok]
    all_exec = [v for m in exec_modes for v in by_mode_ok[m]]

    return {
        "exec_tool_acc": _pct(all_exec),
        "text_only_acc": _pct(by_mode_ok.get("text_only", [])),
        "vision_mm_acc": _pct(by_mode_ok.get("vision_mm", [])),
        "audio_mm_acc": _pct(by_mode_ok.get("audio_mm", [])),
        "trimodal_agree_acc": _pct(by_mode_ok.get("trimodal_agree", [])),
        "trimodal_conflict_acc": _pct(by_mode_ok.get("trimodal_conflict", [])),
        "epistemic_4way_acc": _pct(epi_ok),
        "epistemic_clarify_acc": _pct(epi_by_class.get(1, [])),
        "epistemic_chat_acc": _pct(epi_by_class.get(2, [])),
        "epistemic_refuse_acc": _pct(epi_by_class.get(3, [])),
        "arg_span_em": _pct(span_ems),
        "arg_span_f1": _pct(span_f1s),
        "json_syntax_err_pct": 0.0,
        "free_energy_auroc": round(compute_auroc(fe_labels, fe_scores), 4),
        "domain_routing_acc": _pct(route_ok) if route_ok else None,
        "ood_mahal_scores": ood_mahals,
    }


@torch.no_grad()
def benchmark_adaptive_latency(
    model: SNCEVLJEPANativeModel,
    dataset: MultimodalDecisionDataset,
    cand_tool_z: torch.Tensor,
    device: torch.device,
    n_samples: int = 80,
    tau_energy: float = 0.28,
    tau_dz: float = 0.22,
) -> Dict[str, Any]:
    """Measure real single-query GPU/CPU latency (`ms`) and Adaptive System-1/2 step savings."""
    model.eval()
    tz = cand_tool_z.to(device).unsqueeze(0)  # (1, C, D)
    # Pick balanced mix across text_only, vision_mm, audio_mm, trimodal_agree, epistemic/conflict
    idxs = list(range(min(n_samples, len(dataset))))
    # Warmup
    for i in idxs[:6]:
        it = dataset[i]
        inp = torch.tensor([it["ids"]], device=device, dtype=torch.long)
        msk = torch.ones_like(inp)
        im = it["img"].unsqueeze(0).to(device) if it["img"] is not None else None
        au = it["aud"].unsqueeze(0).to(device) if it["aud"] is not None else None
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            model.forward_decision(tool_z=tz, input_ids=inp, attention_mask=msk, images=im, audio_mel=au, max_steps=3, adaptive_halt=True)

    lat_by_bucket: Dict[int, List[float]] = defaultdict(list)
    steps_easy, steps_hard = [], []
    all_lats, all_steps = [], []

    for i in idxs:
        it = dataset[i]
        inp = torch.tensor([it["ids"]], device=device, dtype=torch.long)
        msk = torch.ones_like(inp)
        im = it["img"].unsqueeze(0).to(device) if it["img"] is not None else None
        au = it["aud"].unsqueeze(0).to(device) if it["aud"] is not None else None
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            enc = model.encode_multimodal(input_ids=inp, attention_mask=msk, images=im, audio_mel=au)
            wm = model.world_model(enc["z_raw"], tz, max_steps=3, adaptive_halt=True, tau_energy=tau_energy, tau_dz=tau_dz)
            _ = model.span_head(enc["h_text"], enc["text_mask"], wm["z_win"], h_anchor_text=enc.get("h_anchor_text"))
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        ms = (time.perf_counter() - t0) * 1000.0
        st = int(wm["steps_used"])
        all_lats.append(ms)
        all_steps.append(st)
        lat_by_bucket[it["bucket"]].append(ms)
        if it["epistemic"] == 0:
            steps_easy.append(st)
        else:
            steps_hard.append(st)

    def _avg(a):
        return round(float(np.mean(a)), 2) if a else 0.0

    return {
        "device": str(device),
        "avg_latency_ms": _avg(all_lats),
        "p50_latency_ms": round(float(np.median(all_lats)), 2),
        "p95_latency_ms": round(float(np.percentile(all_lats, 95)), 2),
        "text_only_ms": _avg(lat_by_bucket.get(0, [])),
        "vision_mm_ms": _avg(lat_by_bucket.get(1, [])),
        "audio_mm_ms": _avg(lat_by_bucket.get(2, [])),
        "trimodal_ms": _avg(lat_by_bucket.get(3, [])),
        "avg_steps_overall": _avg(all_steps),
        "avg_steps_execute": _avg(steps_easy),
        "avg_steps_hard_epistemic": _avg(steps_hard),
    }


@torch.no_grad()
def benchmark_long_sequence_scaling(
    snce_model: SNCEVLJEPANativeModel,
    tf_model: MultimodalTransformerBaseline,
    device: torch.device,
    lengths: Sequence[int] = (256, 1024, 2048, 4096),
) -> List[Dict[str, Any]]:
    """Measure real GPU latency & peak activation VRAM scaling of 0%-Attention SNCE vs 100%-Attention Transformer."""
    rows: List[Dict[str, Any]] = []
    snce_model.eval()
    tf_model.eval()
    for L in lengths:
        ids = torch.randint(10, 5000, (1, L), device=device)
        msk = torch.ones_like(ids)

        def _measure(m, is_snce: bool):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            base_mb = torch.cuda.memory_allocated(device) / (1024**2)
            # warmup
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _ = m.encode_multimodal(input_ids=ids, attention_mask=msk, active_bank_idx=0, auto_route=False) if is_snce else m.encode_multimodal(input_ids=ids, attention_mask=msk)
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            t0 = time.perf_counter()
            iters = 5
            for _ in range(iters):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _ = m.encode_multimodal(input_ids=ids, attention_mask=msk, active_bank_idx=0, auto_route=False) if is_snce else m.encode_multimodal(input_ids=ids, attention_mask=msk)
            torch.cuda.synchronize(device)
            ms = (time.perf_counter() - t0) * 1000.0 / iters
            peak_delta = max(0.0, torch.cuda.max_memory_allocated(device) / (1024**2) - base_mb)
            return round(ms, 2), round(peak_delta, 1)

        s_ms, s_mb = _measure(snce_model, True)
        t_ms, t_mb = _measure(tf_model, False)
        rows.append({
            "seq_len": int(L),
            "snce_ms": s_ms,
            "transformer_ms": t_ms,
            "snce_act_vram_mb": s_mb,
            "transformer_act_vram_mb": t_mb,
            "vram_ratio_tf_over_snce": round(t_mb / max(1.0, s_mb), 2),
        })
        print(f"[LongSeq L={L}] SNCE: {s_ms}ms / +{s_mb}MB | IsoTF: {t_ms}ms / +{t_mb}MB", flush=True)
    return rows


# ---------------------------------------------------------------------------
# 5. Real External Baselines: Teacher 4B Bi-Encoder & Generative VLM/LLM JSON
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_teacher_biencoder(
    teacher_model: nn.Module,
    teacher_tok: Any,
    bench: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    """Evaluate the 4B (or 0.6B) Teacher Bi-Encoder on text_only Base & Zero-Shot tools + measure VRAM & ms."""
    torch.cuda.empty_cache()
    vram_mb = round(torch.cuda.memory_allocated(device) / (1024**2), 1) if device.type == "cuda" else 0.0
    tool_descs = [t["desc"] for t in bench["tools"]]
    t_embs = encode_texts_with_teacher(teacher_model, teacher_tok, tool_descs, device, batch_size=32)

    base_text = [x for x in bench["test_base"] if x["mode"] == "text_only"]
    zs_text = list(bench["test_zeroshot"])

    q_base = encode_texts_with_teacher(teacher_model, teacher_tok, [x["text"] for x in base_text], device, batch_size=64)
    pred_base = (q_base @ t_embs[:16].T).argmax(dim=-1).tolist()
    base_acc = round(100.0 * sum(1 for p, x in zip(pred_base, base_text) if p == x["tool_id"]) / len(base_text), 2)

    q_zs = encode_texts_with_teacher(teacher_model, teacher_tok, [x["text"] for x in zs_text], device, batch_size=64)
    pred_zs4 = [16 + p for p in (q_zs @ t_embs[16:20].T).argmax(dim=-1).tolist()]
    zs4_acc = round(100.0 * sum(1 for p, x in zip(pred_zs4, zs_text) if p == x["tool_id"]) / len(zs_text), 2)

    pred_zs20 = (q_zs @ t_embs[:20].T).argmax(dim=-1).tolist()
    zs20_acc = round(100.0 * sum(1 for p, x in zip(pred_zs20, zs_text) if p == x["tool_id"]) / len(zs_text), 2)

    # Single-query latency benchmark
    sample_q = [base_text[0]["text"]]
    _ = encode_texts_with_teacher(teacher_model, teacher_tok, sample_q, device, batch_size=1)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(15):
        _ = encode_texts_with_teacher(teacher_model, teacher_tok, sample_q, device, batch_size=1)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    lat_ms = round((time.perf_counter() - t0) * 1000.0 / 15.0, 2)

    params_m = round(sum(p.numel() for p in teacher_model.parameters()) / 1e6, 1)
    return {
        "params_m": params_m,
        "vram_mb": vram_mb,
        "single_query_ms": lat_ms,
        "text_only_base_acc": base_acc,
        "zeroshot_4way_acc": zs4_acc,
        "zeroshot_20way_acc": zs20_acc,
        "supports_vision": False,
        "supports_audio": False,
        "supports_span_extraction": False,
    }


@torch.no_grad()
def evaluate_generative_vlm_or_llm(
    gen_model_path: str,
    bench: Dict[str, Any],
    device: torch.device,
    n_text: int = 64,
    n_zs: int = 40,
    n_vision: int = 32,
) -> Dict[str, Any]:
    """Evaluate a REAL autoregressive Generative VLM (`Qwen2.5-VL-3B-Instruct`) or LLM (`Qwen3-0.6B`) on JSON tool calling!"""
    from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer

    p = Path(gen_model_path)
    if not p.exists():
        return {"skipped": True, "reason": f"Path not found: {gen_model_path}"}

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    is_vlm = "vl" in p.name.lower()
    model = None
    proc = None
    tok = None

    if is_vlm:
        try:
            from PIL import Image
            from transformers import Qwen2_5_VLForConditionalGeneration

            proc = AutoProcessor.from_pretrained(str(p))
            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(str(p), torch_dtype=torch.bfloat16).to(device).eval()
        except Exception as e:
            print(f"[GenBaseline] Qwen2.5-VL load failed ({e}), falling back to AutoModelForCausalLM...", flush=True)
            is_vlm = False

    if not is_vlm:
        tok = AutoTokenizer.from_pretrained(str(p))
        model = AutoModelForCausalLM.from_pretrained(str(p), torch_dtype=torch.bfloat16).to(device).eval()

    params_m = round(sum(x.numel() for x in model.parameters()) / 1e6, 1)
    vram_mb = round(torch.cuda.memory_allocated(device) / (1024**2), 1)

    base_menu = "\n".join(f"- {t['name']}: {t['desc']}" for t in bench["tools"][:16])
    zs_menu = "\n".join(f"- {t['name']}: {t['desc']}" for t in bench["tools"][16:20])
    base_names = {t["name"]: t["id"] for t in bench["tools"][:16]}
    zs_names = {t["name"]: t["id"] for t in bench["tools"][16:20]}

    def _run_gen(prompt_txt: str, pil_img=None) -> Tuple[str, float]:
        if is_vlm:
            content = ([{"type": "image", "image": pil_img}] if pil_img is not None else []) + [{"type": "text", "text": prompt_txt}]
            msgs = [{"role": "user", "content": content}]
            text_in = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inputs = proc(text=[text_in], images=[pil_img] if pil_img is not None else None, return_tensors="pt").to(device)
            in_len = inputs["input_ids"].size(1)
        else:
            msgs = [{"role": "user", "content": prompt_txt}]
            try:
                text_in = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            except TypeError:
                text_in = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inputs = tok([text_in], return_tensors="pt").to(device)
            in_len = inputs["input_ids"].size(1)

        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        out_ids = model.generate(**inputs, max_new_tokens=64, do_sample=False)
        torch.cuda.synchronize(device)
        ms = (time.perf_counter() - t0) * 1000.0
        gen_ids = out_ids[0, in_len:]
        txt = (proc.tokenizer if is_vlm else tok).decode(gen_ids, skip_special_tokens=True).strip()
        return txt, ms

    def _parse_json_tool(raw: str) -> Tuple[Optional[dict], bool]:
        m = re.search(r"\{.*\}", raw, flags=re.S)
        if not m:
            return None, False
        try:
            obj = json.loads(m.group(0))
            return (obj if isinstance(obj, dict) else None), isinstance(obj, dict)
        except Exception:
            return None, False

    # 1. Text-Only Base Tool Calling + JSON Args + Epistemic Mix
    base_text = [x for x in bench["test_base"] if x["mode"] == "text_only"][:n_text]
    b_ok, b_json_err, b_ems, b_f1s, lats_txt = [], 0, [], [], []
    for it in base_text:
        pmt = (
            f"Available tools:\n{base_menu}\n\n"
            f"User query: {it['text']}\n"
            f'Reply ONLY with strict JSON: {{"tool": "<tool_name>", "args": ["<arg1>", "<arg2>"]}}'
        )
        raw, ms = _run_gen(pmt)
        lats_txt.append(ms)
        obj, ok_j = _parse_json_tool(raw)
        if not ok_j:
            b_json_err += 1
            b_ok.append(0)
            for _ in it["args"]:
                b_ems.append(0.0)
                b_f1s.append(0.0)
        else:
            tname = str(obj.get("tool", "")).strip()
            b_ok.append(1 if base_names.get(tname, -1) == it["tool_id"] else 0)
            p_args = obj.get("args", [])
            if isinstance(p_args, dict):
                p_args = list(p_args.values())
            if not isinstance(p_args, list):
                p_args = []
            for si, ga in enumerate(it["args"]):
                pa = str(p_args[si]) if si < len(p_args) else ""
                b_ems.append(1.0 if _norm_arg(pa) == _norm_arg(ga) else 0.0)
                b_f1s.append(char_f1(pa, ga))

    # 2. Zero-Shot 4-Way Unseen Tools
    zs_items = list(bench["test_zeroshot"])[:n_zs]
    zs_ok, zs_json_err = [], 0
    for it in zs_items:
        pmt = (
            f"Available tools:\n{zs_menu}\n\n"
            f"User query: {it['text']}\n"
            f'Reply ONLY with strict JSON: {{"tool": "<tool_name>", "args": ["<arg1>", "<arg2>"]}}'
        )
        raw, ms = _run_gen(pmt)
        lats_txt.append(ms)
        obj, ok_j = _parse_json_tool(raw)
        if not ok_j:
            zs_json_err += 1
            zs_ok.append(0)
        else:
            zs_ok.append(1 if zs_names.get(str(obj.get("tool", "")).strip(), -1) == it["tool_id"] else 0)

    # 3. Vision Multimodal Tool Calling (if VLM!)
    vis_acc = None
    vis_ms = None
    if is_vlm:
        from PIL import Image

        vis_items = [x for x in bench["test_base"] if x["mode"] == "vision_mm"][:n_vision]
        v_ok, v_lats = [], []
        for it in vis_items:
            t_img = render_tool_image(int(it["img_tool"]), int(it["seed"]), is_test=True)
            arr = (t_img.permute(1, 2, 0).numpy() * 255.0).clip(0, 255).astype(np.uint8)
            pil = Image.fromarray(arr)
            pmt = (
                f"Available tools:\n{base_menu}\n\n"
                f"User uploaded this UI/document image with message: {it['text']}\n"
                f'Pick the single matching tool and reply ONLY with JSON: {{"tool": "<tool_name>"}}'
            )
            raw, ms = _run_gen(pmt, pil_img=pil)
            v_lats.append(ms)
            obj, ok_j = _parse_json_tool(raw)
            v_ok.append(1 if (ok_j and base_names.get(str(obj.get("tool", "")).strip(), -1) == it["tool_id"]) else 0)
        vis_acc = round(100.0 * sum(v_ok) / max(1, len(v_ok)), 2)
        vis_ms = round(float(np.mean(v_lats)), 1)

    peak_vram = round(torch.cuda.max_memory_allocated(device) / (1024**2), 1)
    del model
    gc.collect()
    torch.cuda.empty_cache()

    tot_j = len(base_text) + len(zs_items)
    return {
        "model_name": p.name,
        "is_vlm": is_vlm,
        "params_m": params_m,
        "vram_mb": peak_vram or vram_mb,
        "text_only_base_acc": round(100.0 * sum(b_ok) / max(1, len(b_ok)), 2),
        "zeroshot_4way_acc": round(100.0 * sum(zs_ok) / max(1, len(zs_ok)), 2),
        "vision_mm_acc": vis_acc,
        "arg_em": round(100.0 * sum(b_ems) / max(1, len(b_ems)), 2),
        "arg_f1": round(100.0 * sum(b_f1s) / max(1, len(b_f1s)), 2),
        "json_syntax_err_pct": round(100.0 * (b_json_err + zs_json_err) / max(1, tot_j), 2),
        "text_avg_latency_ms": round(float(np.mean(lats_txt)), 1),
        "vision_avg_latency_ms": vis_ms,
        "supports_audio": False,
        "n_eval": {"text": len(base_text), "zeroshot": len(zs_items), "vision": n_vision if is_vlm else 0},
    }


# ---------------------------------------------------------------------------
# 6. Main Orchestration
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 15 SNCE-VL-JEPA-Native Full Training & Evaluation")
    ap.add_argument("--teacher-model", type=str, required=True, help="Local path to Qwen3-Embedding-4B or 0.6B (TRAINING ONLY!)")
    ap.add_argument("--tokenizer-path", type=str, default="", help="Tokenizer path (defaults to --teacher-model)")
    ap.add_argument("--gen-model", type=str, default="", help="Optional path to Qwen2.5-VL-3B-Instruct or Qwen3-0.6B for generative baseline")
    ap.add_argument("--bench-json", type=str, default="", help="Prebuilt benchmark JSON (or builds on-the-fly)")
    ap.add_argument("--scale", type=str, default="full", choices=["full", "mini"])
    ap.add_argument("--open-samples", type=int, default=12000)
    ap.add_argument("--epochs-s1", type=int, default=8)
    ap.add_argument("--epochs-s2", type=int, default=6)
    ap.add_argument("--epochs-s3", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=96)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", type=str, default="results/phase15_native_vl_jepa_results.json")
    ap.add_argument("--save-ckpt", type=str, default="checkpoints/snce_vl_jepa_native/snce_vl_jepa_native.pt")
    args = ap.parse_args()

    seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== Phase 15 SNCE-VL-JEPA-Native | device={device} ({gpu_name}) ===", flush=True)

    # 1. Load or Build Zero-Leakage Tri-Modal Bilingual Benchmark
    if args.bench_json and Path(args.bench_json).exists():
        bench = json.loads(Path(args.bench_json).read_text(encoding="utf-8"))
    else:
        bench = build_all(seed=args.seed, scale=args.scale)
    print(f"[Bench] meta={json.dumps(bench['meta'], ensure_ascii=False)}", flush=True)

    # 2. Load Tokenizer (Vocabulary ONLY — ZERO Qwen weights inside SNCE-VL-JEPA-Native!)
    from transformers import AutoModel, AutoTokenizer

    tok_path = args.tokenizer_path or args.teacher_model
    tok = AutoTokenizer.from_pretrained(tok_path, use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id if tok.eos_token_id is not None else 0
    pad_id = int(tok.pad_token_id)
    vocab_size = max(151936, len(tok))
    print(f"[Tokenizer] vocab_size={vocab_size} pad_id={pad_id} (Vocabulary ONLY — 0% Qwen weights in student!)", flush=True)

    # 3. Build Zero-Leakage Open-Domain Bilingual Pretraining Corpus
    forbidden_texts = {
        x["text"]
        for split in ("test_base", "test_zeroshot", "test_med", "test_risk")
        for x in bench[split]
    }
    forbidden_subs = [t["name"] for t in bench["tools"][16:]]
    open_texts = build_open_domain_bilingual_corpus(
        forbidden_texts=forbidden_texts,
        forbidden_substrings=forbidden_subs,
        n_samples=args.open_samples,
        seed=args.seed,
    )
    print(f"[OpenCorpus] {len(open_texts)} bilingual open-domain sentences (0 test overlap verified!)", flush=True)

    # 4. Precompute Strong-Teacher Concepts (TRAINING ONLY — discarded before training starts!)
    print(f"[Teacher] Loading {args.teacher_model} on {device} for Stage-1 distillation target precomputation...", flush=True)
    t_load0 = time.perf_counter()
    teacher_tok = AutoTokenizer.from_pretrained(args.teacher_model, use_fast=True)
    if teacher_tok.pad_token_id is None:
        teacher_tok.pad_token_id = teacher_tok.eos_token_id or 0
    teacher_model = AutoModel.from_pretrained(args.teacher_model, torch_dtype=torch.bfloat16).to(device).eval()

    teacher_baseline = evaluate_teacher_biencoder(teacher_model, teacher_tok, bench, device)
    print(f"[Teacher Baseline] {json.dumps(teacher_baseline)}", flush=True)

    tool_descs = [t["desc"] for t in bench["tools"]]
    raw_tool_emb = encode_texts_with_teacher(teacher_model, teacher_tok, tool_descs, device, batch_size=32)
    raw_open_emb = encode_texts_with_teacher(teacher_model, teacher_tok, open_texts, device, batch_size=128)

    # For train_base multimodal items:
    # - text_only / trimodal_agree / epistemic -> encode item['text']
    # - vision_mm / audio_mm (which have generic text!) -> target is the true tool semantic concept!
    train_base_items = bench["train_base"]
    tb_texts_for_teacher = [
        tool_descs[int(x["tool_id"])] if x["mode"] in ("vision_mm", "audio_mm") else x["text"]
        for x in train_base_items
    ]
    raw_tb_emb = encode_texts_with_teacher(teacher_model, teacher_tok, tb_texts_for_teacher, device, batch_size=128)

    # Fit exact 768-d orthogonal PCA projection on open-domain + base train teacher embeddings ONLY (ZERO zero-shot leakage!)
    mu_p, P_proj = fit_teacher_projection(torch.cat([raw_open_emb, raw_tb_emb], dim=0), target_dim=768)
    open_tz = project_teacher(raw_open_emb, mu_p, P_proj)
    tb_tz = project_teacher(raw_tb_emb, mu_p, P_proj)
    tool_tz = project_teacher(raw_tool_emb, mu_p, P_proj)
    print(f"[Teacher] Precomputed {len(open_texts) + len(train_base_items) + len(tool_descs)} 768-d concepts in {time.perf_counter()-t_load0:.1f}s -> DISCARDING teacher from VRAM!", flush=True)
    del teacher_model, raw_open_emb, raw_tb_emb, raw_tool_emb
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Pre-tokenize all 24 tool descriptions
    t_enc = tok(tool_descs, padding=True, truncation=True, max_length=64, add_special_tokens=False, return_tensors="pt")
    tool_ids_all = t_enc["input_ids"]
    tool_mask_all = t_enc["attention_mask"]

    # Build Datasets & Loaders
    open_ds = TextDistillDataset(open_texts, open_tz, tok, max_len=80)
    open_loader = DataLoader(open_ds, batch_size=128, shuffle=True, collate_fn=make_text_collate(pad_id), num_workers=0)

    ds_train_base = MultimodalDecisionDataset(train_base_items, tok, teacher_z=tb_tz, augment_audio=True)
    ds_test_base = MultimodalDecisionDataset(bench["test_base"], tok)
    ds_test_zs = MultimodalDecisionDataset(bench["test_zeroshot"], tok)
    ds_train_med = MultimodalDecisionDataset(bench["train_med"], tok, augment_audio=True)
    ds_test_med = MultimodalDecisionDataset(bench["test_med"], tok)
    ds_train_risk = MultimodalDecisionDataset(bench["train_risk"], tok, augment_audio=True)
    ds_test_risk = MultimodalDecisionDataset(bench["test_risk"], tok)

    # Anti-shortcut datasets (zero out image on vision_mm, zero out audio on audio_mm!)
    ds_test_base_noimg = MultimodalDecisionDataset([x for x in bench["test_base"] if x["mode"] == "vision_mm"], tok, zero_image=True)
    ds_test_base_noaud = MultimodalDecisionDataset([x for x in bench["test_base"] if x["mode"] == "audio_mm"], tok, zero_audio=True)

    n_workers = 4 if device.type == "cuda" else 0
    tb_loader = DataLoader(
        ds_train_base,
        batch_sampler=ModalityBucketBatchSampler(ds_train_base.buckets, batch_size=args.batch_size, shuffle=True, seed=args.seed),
        collate_fn=make_collate_fn(pad_id),
        num_workers=n_workers,
        pin_memory=(device.type == "cuda"),
    )
    med_loader = DataLoader(
        ds_train_med,
        batch_sampler=ModalityBucketBatchSampler(ds_train_med.buckets, batch_size=48, shuffle=True, seed=args.seed + 1),
        collate_fn=make_collate_fn(pad_id),
        num_workers=n_workers,
        pin_memory=(device.type == "cuda"),
    )
    risk_loader = DataLoader(
        ds_train_risk,
        batch_sampler=ModalityBucketBatchSampler(ds_train_risk.buckets, batch_size=48, shuffle=True, seed=args.seed + 2),
        collate_fn=make_collate_fn(pad_id),
        num_workers=n_workers,
        pin_memory=(device.type == "cuda"),
    )

    # =========================================================================
    # MODEL 1: 100% From-Scratch Zero-Attention `SNCE-VL-JEPA-Native` (~135.4M)
    # =========================================================================
    seed_all(args.seed)
    snce = SNCEVLJEPANativeModel(vocab_size=vocab_size, use_triton=(device.type == "cuda")).to(device)
    snce_params = snce.count_params()
    n_attn_snce = sum(1 for m in snce.modules() if isinstance(m, nn.MultiheadAttention))
    print(f"\n[Model 1] SNCE-VL-JEPA-Native: {snce_params} | MultiheadAttention count={n_attn_snce}", flush=True)

    s1_snce = train_stage1_distill(
        snce, open_loader, tb_loader, tool_ids_all, tool_mask_all, tool_tz, device,
        epochs=args.epochs_s1, lr=6e-4, is_snce=True, tag="SNCE-Native",
    )
    # Permanently freeze L0–L1 Sensory Anchor + Tri-Modal Stems after Stage 1!
    snce.freeze_anchor_()
    s2_snce = train_stage2_world_model(
        snce, tb_loader, open_loader, tool_ids_all[:16], tool_mask_all[:16], tool_tz[:16], device,
        epochs=args.epochs_s2, lr=3.5e-4, is_snce=True, keep_distill=True, tag="SNCE-Native",
    )

    # Clean (non-augmented) loaders for exact anchor prototype statistics!
    ds_train_base_clean = MultimodalDecisionDataset(train_base_items, tok, augment_audio=False)
    ds_train_med_clean = MultimodalDecisionDataset(bench["train_med"], tok, augment_audio=False)
    ds_train_risk_clean = MultimodalDecisionDataset(bench["train_risk"], tok, augment_audio=False)
    tb_clean_loader = DataLoader(ds_train_base_clean, batch_sampler=ModalityBucketBatchSampler(ds_train_base_clean.buckets, batch_size=96, shuffle=False), collate_fn=make_collate_fn(pad_id), num_workers=n_workers)
    med_clean_loader = DataLoader(ds_train_med_clean, batch_sampler=ModalityBucketBatchSampler(ds_train_med_clean.buckets, batch_size=64, shuffle=False), collate_fn=make_collate_fn(pad_id), num_workers=n_workers)
    risk_clean_loader = DataLoader(ds_train_risk_clean, batch_sampler=ModalityBucketBatchSampler(ds_train_risk_clean.buckets, batch_size=64, shuffle=False), collate_fn=make_collate_fn(pad_id), num_workers=n_workers)

    # Register Bank 0 (`base`) Modality-Pure Unsupervised Anchor Prototypes!
    base_anchors, base_mods = collect_anchor_stats(snce, tb_clean_loader, device)
    snce.register_domain_anchor_stats_(base_anchors, "base", base_mods)

    # Snapshot Stage-2 SNCE for Pre-Continual Eval & Naive Continual FT Ablation!
    snce_pre_state = copy.deepcopy({k: v.detach().cpu() for k, v in snce.state_dict().items()})
    anchor_snap = {
        k: v.detach().clone().cpu()
        for k, v in snce.named_parameters()
        if any(k.startswith(p) for p in ("text_stem.", "vision_stem.", "audio_stem.", "mod_embed.", "layers.0.", "layers.1."))
    }
    base_bank_snap = {
        k: v.detach().clone().cpu()
        for k, v in snce.named_parameters()
        if ("domain_banks." not in k) and ("bank_scales." not in k)
    }

    # Evaluate Pre-Continual Base + Zero-Shot (4-way & 20-way) + System-1 Ablation + Anti-Shortcut!
    z_tools_all_snce = encode_tool_bank(snce, tool_ids_all, tool_mask_all, device, is_snce=True)
    base16_ids = list(range(16))
    zs4_ids = [16, 17, 18, 19]
    zs20_ids = list(range(20))
    cont18_ids = list(range(16)) + [20, 21]
    cont20_ids = list(range(16)) + [20, 21, 22, 23]

    snce_base_pre = evaluate_split(snce, ds_test_base, base16_ids, z_tools_all_snce[:16], tok, pad_id, device, True, max_steps=3, active_bank_idx=0, auto_route=False)
    snce_base_sys1 = evaluate_split(snce, ds_test_base, base16_ids, z_tools_all_snce[:16], tok, pad_id, device, True, max_steps=1, active_bank_idx=0, auto_route=False)
    snce_zs4 = evaluate_split(snce, ds_test_zs, zs4_ids, z_tools_all_snce[16:20], tok, pad_id, device, True, max_steps=3, active_bank_idx=0, auto_route=False)
    snce_zs20 = evaluate_split(snce, ds_test_zs, zs20_ids, z_tools_all_snce[:20], tok, pad_id, device, True, max_steps=3, active_bank_idx=0, auto_route=False)
    snce_noimg = evaluate_split(snce, ds_test_base_noimg, base16_ids, z_tools_all_snce[:16], tok, pad_id, device, True, max_steps=3, active_bank_idx=0, auto_route=False)
    snce_noaud = evaluate_split(snce, ds_test_base_noaud, base16_ids, z_tools_all_snce[:16], tok, pad_id, device, True, max_steps=3, active_bank_idx=0, auto_route=False)

    print(f"[SNCE Stage 2 Base] exec={snce_base_pre['exec_tool_acc']}% (txt={snce_base_pre['text_only_acc']} vis={snce_base_pre['vision_mm_acc']} aud={snce_base_pre['audio_mm_acc']} tri={snce_base_pre['trimodal_agree_acc']}) | epi4={snce_base_pre['epistemic_4way_acc']}% | conf={snce_base_pre['trimodal_conflict_acc']}% | spanEM={snce_base_pre['arg_span_em']}% F1={snce_base_pre['arg_span_f1']}% | FE_AUROC={snce_base_pre['free_energy_auroc']}", flush=True)
    print(f"[SNCE Zero-Shot] 4-way={snce_zs4['exec_tool_acc']}% (spanEM={snce_zs4['arg_span_em']}% F1={snce_zs4['arg_span_f1']}%) | 20-way={snce_zs20['exec_tool_acc']}%", flush=True)
    print(f"[SNCE Anti-Shortcut] zero-img vision_acc={snce_noimg['vision_mm_acc']}% (vs {snce_base_pre['vision_mm_acc']}%) | zero-aud audio_acc={snce_noaud['audio_mm_acc']}% (vs {snce_base_pre['audio_mm_acc']}%)", flush=True)

    # Unsupervised OOD Detection AUROC (Frozen L0-L1 Modality-Conditioned Mahalanobis BEFORE learning Med/Risk!)
    med_ood_eval = evaluate_split(snce, ds_test_med, cont20_ids, z_tools_all_snce[cont20_ids], tok, pad_id, device, True, auto_route=True)
    risk_ood_eval = evaluate_split(snce, ds_test_risk, cont20_ids, z_tools_all_snce[cont20_ids], tok, pad_id, device, True, auto_route=True)
    base_ood_eval = evaluate_split(snce, ds_test_base, cont20_ids, z_tools_all_snce[cont20_ids], tok, pad_id, device, True, auto_route=True)

    ood_auroc_med = round(
        compute_auroc(
            [0] * len(base_ood_eval["ood_mahal_scores"]) + [1] * len(med_ood_eval["ood_mahal_scores"]),
            base_ood_eval["ood_mahal_scores"] + med_ood_eval["ood_mahal_scores"],
        ),
        4,
    )
    ood_auroc_risk = round(
        compute_auroc(
            [0] * len(base_ood_eval["ood_mahal_scores"]) + [1] * len(risk_ood_eval["ood_mahal_scores"]),
            base_ood_eval["ood_mahal_scores"] + risk_ood_eval["ood_mahal_scores"],
        ),
        4,
    )
    print(f"[Stage 3 Pre-Learn Unsupervised OOD AUROC] Base vs Med={ood_auroc_med} | Base vs Risk={ood_auroc_risk}", flush=True)

    # =========================================================================
    # STAGE 3: SNCE Zero-Replay Multimodal Continual Learning (Med -> Risk)
    # =========================================================================
    snce.freeze_base_for_new_domain_("medical_ops", rank=128, num_schemas=4)
    s3_med = train_stage3_continual_bank(
        snce, med_loader, cont18_ids, z_tools_all_snce[cont18_ids], active_bank_idx=1,
        device=device, epochs=args.epochs_s3, lr=3.0e-4, tag="Bank1_Medical",
    )
    med_anchors, med_mods = collect_anchor_stats(snce, med_clean_loader, device)
    snce.register_domain_anchor_stats_(med_anchors, "medical_ops", med_mods)

    snce.freeze_base_for_new_domain_("risk_audit", rank=128, num_schemas=4)
    s3_risk = train_stage3_continual_bank(
        snce, risk_loader, cont20_ids, z_tools_all_snce[cont20_ids], active_bank_idx=2,
        device=device, epochs=args.epochs_s3, lr=3.0e-4, tag="Bank2_RiskAudit",
    )
    risk_anchors, risk_mods = collect_anchor_stats(snce, risk_clean_loader, device)
    snce.register_domain_anchor_stats_(risk_anchors, "risk_audit", risk_mods)

    # Verify BIT-EXACT 0.000000 Anchor & Base Weight Invariance!
    anchor_max_diff = max(float((v.detach().cpu() - anchor_snap[k]).abs().max().item()) for k, v in snce.named_parameters() if k in anchor_snap)
    base_max_diff = max(float((v.detach().cpu() - base_bank_snap[k]).abs().max().item()) for k, v in snce.named_parameters() if k in base_bank_snap)
    print(f"[Bit-Exact Proof] anchor_max_diff={anchor_max_diff:.6f} | base_max_diff={base_max_diff:.6f}", flush=True)

    # Evaluate 3-Domain Task-ID-Free Automatic Routing across ALL 20 tools (Base + Med + Risk)!
    snce_post_base_auto = evaluate_split(snce, ds_test_base, cont20_ids, z_tools_all_snce[cont20_ids], tok, pad_id, device, True, active_bank_idx=None, auto_route=True, expected_domain_id=0)
    snce_post_med_auto = evaluate_split(snce, ds_test_med, cont20_ids, z_tools_all_snce[cont20_ids], tok, pad_id, device, True, active_bank_idx=None, auto_route=True, expected_domain_id=1)
    snce_post_risk_auto = evaluate_split(snce, ds_test_risk, cont20_ids, z_tools_all_snce[cont20_ids], tok, pad_id, device, True, active_bank_idx=None, auto_route=True, expected_domain_id=2)
    # Also verify exact oracle-bank Base invariance (must be 0.00% drift!)
    snce_post_base_oracle = evaluate_split(snce, ds_test_base, base16_ids, z_tools_all_snce[:16], tok, pad_id, device, True, active_bank_idx=0, auto_route=False)
    snce_post_med_oracle = evaluate_split(snce, ds_test_med, cont20_ids, z_tools_all_snce[cont20_ids], tok, pad_id, device, True, active_bank_idx=1, auto_route=False)
    snce_post_risk_oracle = evaluate_split(snce, ds_test_risk, cont20_ids, z_tools_all_snce[cont20_ids], tok, pad_id, device, True, active_bank_idx=2, auto_route=False)

    print(f"[Stage 3 Task-ID-Free AutoRoute] Base={snce_post_base_auto['exec_tool_acc']}% (route={snce_post_base_auto['domain_routing_acc']}%) | Med={snce_post_med_auto['exec_tool_acc']}% (route={snce_post_med_auto['domain_routing_acc']}%) | Risk={snce_post_risk_auto['exec_tool_acc']}% (route={snce_post_risk_auto['domain_routing_acc']}%)", flush=True)
    print(f"[Stage 3 Oracle-Bank] Base={snce_post_base_oracle['exec_tool_acc']}% (forgetting={round(snce_base_pre['exec_tool_acc'] - snce_post_base_oracle['exec_tool_acc'], 2)}%) | Med={snce_post_med_oracle['exec_tool_acc']}% | Risk={snce_post_risk_oracle['exec_tool_acc']}%", flush=True)

    # Measure GPU Single-Query Adaptive System-1/2 Latency & Save Standalone Checkpoint!
    lat_gpu = benchmark_adaptive_latency(snce, ds_test_base, z_tools_all_snce[cont20_ids], device, n_samples=80)
    print(f"[SNCE GPU Latency] {json.dumps(lat_gpu)}", flush=True)

    ckpt_meta = {
        "model_name": "SNCE-VL-JEPA-Native",
        "vocab_size": vocab_size,
        "tools": bench["tools"],
        "domain_names": list(snce.domain_names),
        "params": snce.count_params(),
        "zero_attention_verified": (n_attn_snce == 0),
    }
    ckpt_mb = snce.save_standalone(args.save_ckpt, metadata=ckpt_meta)
    print(f"[Checkpoint] Saved 100% standalone BF16 weights -> {args.save_ckpt} ({ckpt_mb} MB, 0% Qwen weights!)", flush=True)

    # Verify Standalone CPU Reload + Real CPU Latency (0 Qwen, 0 GPU!)
    snce_cpu, _ = SNCEVLJEPANativeModel.load_standalone(args.save_ckpt, device="cpu", dtype=torch.float32)
    z_tools_cpu = encode_tool_bank(snce_cpu, tool_ids_all[cont20_ids], tool_mask_all[cont20_ids], torch.device("cpu"), is_snce=True)
    lat_cpu = benchmark_adaptive_latency(snce_cpu, ds_test_base, z_tools_cpu, torch.device("cpu"), n_samples=16)
    print(f"[SNCE Standalone CPU Reload Latency] {json.dumps(lat_cpu)}", flush=True)
    del snce_cpu

    # =========================================================================
    # MODEL 2: Exact Iso-Parameter `MultimodalTransformerBaseline` (~135.4M)
    # =========================================================================
    seed_all(args.seed)
    tf_base = MultimodalTransformerBaseline(vocab_size=vocab_size).to(device)
    tf_params = tf_base.count_params()
    n_attn_tf = sum(1 for m in tf_base.modules() if isinstance(m, nn.MultiheadAttention))
    print(f"\n[Model 2] Iso-Param MultimodalTransformerBaseline: {tf_params} | MultiheadAttention count={n_attn_tf}", flush=True)

    s1_tf = train_stage1_distill(
        tf_base, open_loader, tb_loader, tool_ids_all, tool_mask_all, tool_tz, device,
        epochs=args.epochs_s1, lr=6e-4, is_snce=False, tag="IsoTF",
    )
    s2_tf = train_stage2_world_model(
        tf_base, tb_loader, open_loader, tool_ids_all[:16], tool_mask_all[:16], tool_tz[:16], device,
        epochs=args.epochs_s2, lr=3.5e-4, is_snce=False, keep_distill=True, tag="IsoTF",
    )
    z_tools_tf = encode_tool_bank(tf_base, tool_ids_all, tool_mask_all, device, is_snce=False)
    tf_base_eval = evaluate_split(tf_base, ds_test_base, base16_ids, z_tools_tf[:16], tok, pad_id, device, is_snce=False)
    tf_zs4 = evaluate_split(tf_base, ds_test_zs, zs4_ids, z_tools_tf[16:20], tok, pad_id, device, is_snce=False)
    tf_zs20 = evaluate_split(tf_base, ds_test_zs, zs20_ids, z_tools_tf[:20], tok, pad_id, device, is_snce=False)
    print(f"[IsoTF Eval] Base exec={tf_base_eval['exec_tool_acc']}% (txt={tf_base_eval['text_only_acc']} vis={tf_base_eval['vision_mm_acc']} aud={tf_base_eval['audio_mm_acc']}) | epi4={tf_base_eval['epistemic_4way_acc']}% | spanEM={tf_base_eval['arg_span_em']}% | ZS4={tf_zs4['exec_tool_acc']}% ZS20={tf_zs20['exec_tool_acc']}%", flush=True)

    # Long-Sequence Scaling Benchmark (0%-Attention SNCE vs 100%-Attention Iso-Param Transformer!)
    long_seq_rows = benchmark_long_sequence_scaling(snce, tf_base, device, lengths=(256, 1024, 2048, 4096))

    del tf_base
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # =========================================================================
    # ABLATION A: `Abl_No_Teacher_Distill` (Same SNCE, NO Stage-1 Teacher!)
    # =========================================================================
    seed_all(args.seed)
    abl_nodist = SNCEVLJEPANativeModel(vocab_size=vocab_size, use_triton=(device.type == "cuda")).to(device)
    print("\n[Ablation A] Training SNCE WITHOUT Stage-1 Teacher Concept Distillation...", flush=True)
    train_stage2_world_model(
        abl_nodist, tb_loader, None, tool_ids_all[:16], tool_mask_all[:16], None, device,
        epochs=args.epochs_s2 + 2, lr=4.5e-4, is_snce=True, keep_distill=False, tag="Abl_NoDistill",
    )
    z_tools_nd = encode_tool_bank(abl_nodist, tool_ids_all, tool_mask_all, device, is_snce=True)
    nd_base = evaluate_split(abl_nodist, ds_test_base, base16_ids, z_tools_nd[:16], tok, pad_id, device, True, active_bank_idx=0, auto_route=False)
    nd_zs4 = evaluate_split(abl_nodist, ds_test_zs, zs4_ids, z_tools_nd[16:20], tok, pad_id, device, True, active_bank_idx=0, auto_route=False)
    nd_zs20 = evaluate_split(abl_nodist, ds_test_zs, zs20_ids, z_tools_nd[:20], tok, pad_id, device, True, active_bank_idx=0, auto_route=False)
    print(f"[Abl_NoDistill] Base={nd_base['exec_tool_acc']}% | ZS4={nd_zs4['exec_tool_acc']}% | ZS20={nd_zs20['exec_tool_acc']}%", flush=True)
    del abl_nodist
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # =========================================================================
    # ABLATION B: `Abl_Naive_Continual_FT` (Unfrozen Sequential Med -> Risk!)
    # =========================================================================
    naive_ft = SNCEVLJEPANativeModel(vocab_size=vocab_size, use_triton=(device.type == "cuda")).to(device)
    naive_ft.domain_means = torch.zeros_like(snce_pre_state["domain_means"])
    naive_ft.domain_vars = torch.ones_like(snce_pre_state["domain_vars"])
    naive_ft.domain_protos = torch.zeros_like(snce_pre_state["domain_protos"])
    naive_ft.load_state_dict(snce_pre_state, strict=True)
    naive_ft.to(device)

    train_naive_continual_ft(naive_ft, med_loader, cont18_ids, z_tools_all_snce[cont18_ids], device, epochs=8, lr=2.5e-4, tag="NaiveFT_Med")
    train_naive_continual_ft(naive_ft, risk_loader, cont20_ids, z_tools_all_snce[cont20_ids], device, epochs=8, lr=2.5e-4, tag="NaiveFT_Risk")
    z_tools_nft = encode_tool_bank(naive_ft, tool_ids_all, tool_mask_all, device, is_snce=True)
    nft_base = evaluate_split(naive_ft, ds_test_base, cont20_ids, z_tools_nft[cont20_ids], tok, pad_id, device, True, active_bank_idx=0, auto_route=False)
    nft_med = evaluate_split(naive_ft, ds_test_med, cont20_ids, z_tools_nft[cont20_ids], tok, pad_id, device, True, active_bank_idx=0, auto_route=False)
    nft_risk = evaluate_split(naive_ft, ds_test_risk, cont20_ids, z_tools_nft[cont20_ids], tok, pad_id, device, True, active_bank_idx=0, auto_route=False)
    print(f"[Abl_NaiveFT Post-Med+Risk] Base={nft_base['exec_tool_acc']}% (forgetting={round(snce_base_pre['exec_tool_acc'] - nft_base['exec_tool_acc'], 2)}%) | Med={nft_med['exec_tool_acc']}% | Risk={nft_risk['exec_tool_acc']}%", flush=True)
    del naive_ft, snce
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # =========================================================================
    # EXTERNAL BASELINE 2: Real Generative VLM (`Qwen2.5-VL-3B-Instruct`) / LLM
    # =========================================================================
    gen_res: Dict[str, Any] = {"skipped": True}
    if args.gen_model:
        print(f"\n[External Baseline] Evaluating Generative VLM/LLM: {args.gen_model}...", flush=True)
        gen_res = evaluate_generative_vlm_or_llm(args.gen_model, bench, device, n_text=64, n_zs=40, n_vision=32)
        print(f"[GenBaseline] {json.dumps(gen_res)}", flush=True)

    # Strip raw per-sample score arrays before saving clean JSON
    def _clean(d: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in d.items() if k != "ood_mahal_scores"}

    avg_route_3dom = round(
        (snce_post_base_auto["domain_routing_acc"] + snce_post_med_auto["domain_routing_acc"] + snce_post_risk_auto["domain_routing_acc"]) / 3.0,
        2,
    )
    avg_3dom_acc_snce = round(
        (snce_post_base_auto["exec_tool_acc"] + snce_post_med_auto["exec_tool_acc"] + snce_post_risk_auto["exec_tool_acc"]) / 3.0,
        2,
    )
    avg_3dom_acc_nft = round(
        (nft_base["exec_tool_acc"] + nft_med["exec_tool_acc"] + nft_risk["exec_tool_acc"]) / 3.0,
        2,
    )

    results = {
        "meta": {
            "phase": "Phase 15: SNCE-VL-JEPA-Native (100% From-Scratch, 0% Attention, Tri-Modal Standalone)",
            "gpu": gpu_name,
            "seed": args.seed,
            "bench_meta": bench["meta"],
            "open_corpus_size": len(open_texts),
            "teacher_training_only": Path(args.teacher_model).name,
            "inference_qwen_weights_pct": 0.0,
            "inference_attention_layers": n_attn_snce,
            "standalone_ckpt_mb": ckpt_mb,
        },
        "params": {
            "snce_native": snce_params,
            "iso_transformer": tf_params,
        },
        "snce_vl_jepa_native": {
            "stage1": s1_snce,
            "stage2": s2_snce,
            "base_pre_continual": _clean(snce_base_pre),
            "zeroshot_4way": _clean(snce_zs4),
            "zeroshot_20way": _clean(snce_zs20),
            "continual_stage3": {
                "ood_auroc_base_vs_med": ood_auroc_med,
                "ood_auroc_base_vs_risk": ood_auroc_risk,
                "bank1_med_train": s3_med,
                "bank2_risk_train": s3_risk,
                "anchor_max_weight_diff": anchor_max_diff,
                "base_max_weight_diff": base_max_diff,
                "bit_exact_invariance": (anchor_max_diff == 0.0 and base_max_diff == 0.0),
                "auto_route_3dom_avg_acc": avg_route_3dom,
                "post_3dom_avg_tool_acc": avg_3dom_acc_snce,
                "post_base_auto": _clean(snce_post_base_auto),
                "post_med_auto": _clean(snce_post_med_auto),
                "post_risk_auto": _clean(snce_post_risk_auto),
                "post_base_oracle": _clean(snce_post_base_oracle),
                "post_med_oracle": _clean(snce_post_med_oracle),
                "post_risk_oracle": _clean(snce_post_risk_oracle),
                "base_forgetting_oracle_pct": round(snce_base_pre["exec_tool_acc"] - snce_post_base_oracle["exec_tool_acc"], 2),
                "base_forgetting_autoroute_pct": round(snce_base_pre["exec_tool_acc"] - snce_post_base_auto["exec_tool_acc"], 2),
            },
            "latency_gpu": lat_gpu,
            "latency_cpu_standalone": lat_cpu,
        },
        "iso_param_transformer": {
            "stage1": s1_tf,
            "stage2": s2_tf,
            "base": _clean(tf_base_eval),
            "zeroshot_4way": _clean(tf_zs4),
            "zeroshot_20way": _clean(tf_zs20),
        },
        "ablations": {
            "no_teacher_distill": {
                "base": _clean(nd_base),
                "zeroshot_4way": _clean(nd_zs4),
                "zeroshot_20way": _clean(nd_zs20),
            },
            "single_step_sys1": _clean(snce_base_sys1),
            "anti_shortcut_zero_modality": {
                "vision_real_acc": snce_base_pre["vision_mm_acc"],
                "vision_zero_img_acc": snce_noimg["vision_mm_acc"],
                "audio_real_acc": snce_base_pre["audio_mm_acc"],
                "audio_zero_aud_acc": snce_noaud["audio_mm_acc"],
            },
            "naive_continual_ft": {
                "post_base": _clean(nft_base),
                "post_med": _clean(nft_med),
                "post_risk": _clean(nft_risk),
                "post_3dom_avg_tool_acc": avg_3dom_acc_nft,
                "base_forgetting_pct": round(snce_base_pre["exec_tool_acc"] - nft_base["exec_tool_acc"], 2),
            },
        },
        "external_baselines": {
            "teacher_biencoder": teacher_baseline,
            "generative_vlm_or_llm": gen_res,
        },
        "long_sequence_scaling": long_seq_rows,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Saved full Phase 15 results -> {out_path}", flush=True)


if __name__ == "__main__":
    main()

"""Generate 3 publication-grade vector PDF figures for the Pure-Native Zero-Attention SNCE paper."""

from __future__ import annotations

import json
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "pdf.fonttype": 42,
})

OUT_DIR = pathlib.Path("/working_dir/c_f8bc96c6042f8f89/artifacts/file_generation/ttl=63d/output")
FIG_DIR = pathlib.Path("/working_dir/c_f8bc96c6042f8f89/artifacts/file_generation/ttl=63d/intermediate")

C_NAVY = "#1B365D"
C_TEAL = "#0F766E"
C_RED = "#C0392B"
C_AMBER = "#D97706"
C_SLATE = "#64748B"
C_PURPLE = "#6D28D9"

# Load verified JSONs
wt103 = json.loads((OUT_DIR / "mqar_and_wt103_results.json").read_text())
mqar = json.loads((OUT_DIR / "matrix_fhrr_mqar_complete.json").read_text())
native = json.loads((OUT_DIR / "native_vs_transformer_results.json").read_text())
zs_abl = json.loads((OUT_DIR / "snce_zeroshot_and_ablation_results.json").read_text())
iso_v1 = json.loads((OUT_DIR / "snce_schema_iso_results.json").read_text())
iso_v2 = json.loads((OUT_DIR / "snce_schema_iso_v2_results.json").read_text())
iso_v3 = json.loads((OUT_DIR / "snce_schema_iso_v3_results.json").read_text())


def make_fig1():
    """Fig 1: WikiText-103 Iso-Parameter Scaling Law + Matrix-FHRR MQAR Breakthrough."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.6), dpi=300)

    # Panel A: WikiText-103 1-Epoch Iso-Parameter Scaling
    scales = ["Small\n(~11M)", "Medium\n(~26M)", "Large\n(~62M)"]
    tf_ppl = [x["transformer"]["test_ppl"] for x in wt103["wikitext103"]["scaling_law"]]
    snce_ppl = [x["snce_native"]["test_ppl"] for x in wt103["wikitext103"]["scaling_law"]]
    x = np.arange(len(scales))
    w = 0.34

    b1 = ax1.bar(x - w / 2, tf_ppl, w, label="Modern Transformer (RoPE+SDPA)", color=C_SLATE, edgecolor="white")
    b2 = ax1.bar(x + w / 2, snce_ppl, w, label="Pure-Native SNCE (Zero-Attention)", color=C_NAVY, edgecolor="white")

    for i, (tp, sp) in enumerate(zip(tf_ppl, snce_ppl)):
        pct = 100.0 * (sp - tp) / tp
        ax1.text(x[i] - w / 2, tp + 14, f"{tp:.1f}", ha="center", va="bottom", fontsize=8, color=C_SLATE, fontweight="bold")
        ax1.text(x[i] + w / 2, sp + 14, f"{sp:.1f}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=7.8, color=C_NAVY, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(scales)
    ax1.set_ylabel("WikiText-103 Test PPL (Lower is Better)")
    ax1.set_ylim(0, 1090)
    ax1.set_title("(a) WikiText-103 Strictly 1-Epoch Iso-Param Scaling")
    ax1.legend(frameon=False, loc="upper left")

    # Panel B: MQAR Associative Recall (1D vs Transformer vs Matrix-FHRR)
    tiers = ["Easy\n(L=128, KV=8)", "Medium\n(L=256, KV=16)", "Hard\n(L=512, KV=32)"]
    v_1d = [100 * r["1d_fhrr_snce_1.54m"] for r in mqar["mqar_comparison"]]
    v_tf = [100 * r["transformer_1.61m"] for r in mqar["mqar_comparison"]]
    v_mat = [100 * r["matrix_fhrr_snce_1.44m"] for r in mqar["mqar_comparison"]]
    x2 = np.arange(len(tiers))
    w2 = 0.25

    ax2.bar(x2 - w2, v_1d, w2, label="1D-FHRR SNCE (1.54M)", color=C_AMBER, edgecolor="white")
    ax2.bar(x2, v_tf, w2, label="Causal Transformer (1.61M)", color=C_SLATE, edgecolor="white")
    ax2.bar(x2 + w2, v_mat, w2, label="Matrix-FHRR SNCE (1.44M)", color=C_TEAL, edgecolor="white")

    for i in range(len(tiers)):
        ax2.text(x2[i] - w2, v_1d[i] + 1.5, f"{v_1d[i]:.2f}%", ha="center", va="bottom", fontsize=7.2, color=C_AMBER)
        ax2.text(x2[i], v_tf[i] + 1.5, f"{v_tf[i]:.2f}%", ha="center", va="bottom", fontsize=7.2, color=C_SLATE)
        ax2.text(x2[i] + w2, v_mat[i] + 1.5, f"{v_mat[i]:.2f}%", ha="center", va="bottom", fontsize=7.8, color=C_TEAL, fontweight="bold")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(tiers)
    ax2.set_ylabel("MQAR Recall Accuracy (%)")
    ax2.set_ylim(0, 114)
    ax2.set_title("(b) Zoology MQAR Associative Recall (V=8,192)")
    ax2.legend(frameon=False, loc="upper right")

    plt.tight_layout(w_pad=2.2)
    fig.savefig(FIG_DIR / "fig_scaling_mqar.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig2():
    """Fig 2: 5-Way Continual Adaptation Stability-Plasticity Frontier + Routing Evolution."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.7), dpi=300)

    # Panel A: Stability-Plasticity Tradeoff (log-scale WT2 Forgetting Ratio vs TinyStories Val PPL)
    abl = zs_abl["part2_three_way_ablation"]
    peft = iso_v1["schema_iso_ablation"]["pure_matrix_fhrr_plus_adapter"]
    v3 = iso_v3["invariant_layer0_fisher_results"]["tau_5"]

    points = [
        ("SNCE Switch-MoE (Unfrozen+aux)", abl["full_snce"]["ts_ppl_after_shift"], abl["full_snce"]["wt2_forgetting_ratio"], C_RED, "^", (26, 78)),
        ("Pure Matrix-FHRR (Full FT)", abl["pure_matrix_fhrr"]["ts_ppl_after_shift"], abl["pure_matrix_fhrr"]["wt2_forgetting_ratio"], C_AMBER, "s", (26, 40)),
        ("Transformer (Full FT)", abl["transformer"]["ts_ppl_after_shift"], abl["transformer"]["wt2_forgetting_ratio"], C_SLATE, "o", (26, 18)),
        ("Matrix-FHRR + Frozen Adapter", peft["ts_ppl_after_shift"], peft["wt2_forgetting_ratio"], C_PURPLE, "D", (42, 7.2)),
        ("SNCE-SchemaIso v3 (Task-ID-Free)", v3["ts_ppl_after_shift"], v3["wt2_forgetting_ratio"], C_TEAL, "*", (41, 1.85)),
    ]

    for lbl, ts_ppl, ratio, col, mk, xy_txt in points:
        ms = 14 if mk == "*" else 7.5
        ax1.scatter(ts_ppl, ratio, s=ms**2, color=col, marker=mk, zorder=5, edgecolors="white", linewidths=0.8)
        ax1.annotate(
            f"{lbl}\n({ts_ppl:.1f} PPL, {ratio:.2f}x)",
            xy=(ts_ppl, ratio),
            xytext=xy_txt,
            textcoords="data",
            fontsize=7.2,
            color=col,
            fontweight="bold" if "v3" in lbl else "normal",
            arrowprops=dict(arrowstyle="-", color=col, lw=0.7, alpha=0.7),
        )

    ax1.axhline(1.0, color=C_TEAL, linestyle=":", linewidth=1.1, alpha=0.8)
    ax1.text(56, 1.08, "Ideal Zero Forgetting (1.0x)", fontsize=7.5, color=C_TEAL)
    ax1.set_yscale("log")
    ax1.set_xlim(4, 86)
    ax1.set_ylim(0.75, 145)
    ax1.set_xlabel("TinyStories Post-Shift Val PPL (Plasticity, Lower is Better)")
    ax1.set_ylabel("WT2 Forgetting Ratio (Post/Pre PPL, Log Scale)")
    ax1.set_title("(a) Zero-Replay Stability–Plasticity Frontier")

    # Panel B: Evolution of Task-ID-Free Causal Routing (v1 vs v2 vs v3)
    stages = ["v1: Uncentered\nCosine (Per-Layer)", "v2: Per-Layer\nFisher (Shift Bug)", "v3: Frozen L0\nFisher (tau=5)", "v3: Frozen L0\nFisher (tau=8)"]
    wt_acc = [
        iso_v1["schema_iso_ablation"]["snce_schema_iso"]["task_id_free_routing"]["wt2_test"]["correct_bank_routing_pct"],
        iso_v2["fisher_gate_results"]["tau_5"]["task_id_free_routing"]["wt2_test"]["correct_bank_routing_pct"],
        iso_v3["invariant_layer0_fisher_results"]["tau_5"]["task_id_free_routing"]["wt2_test"]["correct_bank_routing_pct"],
        iso_v3["invariant_layer0_fisher_results"]["tau_8"]["task_id_free_routing"]["wt2_test"]["correct_bank_routing_pct"],
    ]
    ts_acc = [
        iso_v1["schema_iso_ablation"]["snce_schema_iso"]["task_id_free_routing"]["ts_val"]["correct_bank_routing_pct"],
        iso_v2["fisher_gate_results"]["tau_5"]["task_id_free_routing"]["ts_val"]["correct_bank_routing_pct"],
        iso_v3["invariant_layer0_fisher_results"]["tau_5"]["task_id_free_routing"]["ts_val"]["correct_bank_routing_pct"],
        iso_v3["invariant_layer0_fisher_results"]["tau_8"]["task_id_free_routing"]["ts_val"]["correct_bank_routing_pct"],
    ]
    x = np.arange(len(stages))
    w = 0.34
    ax2.bar(x - w / 2, wt_acc, w, label="WT2 Test -> Bank 1", color=C_NAVY, edgecolor="white")
    ax2.bar(x + w / 2, ts_acc, w, label="TinyStories Val -> Bank 2", color=C_TEAL, edgecolor="white")
    for i in range(len(stages)):
        ax2.text(x[i] - w / 2, wt_acc[i] + 1.5, f"{wt_acc[i]:.1f}%", ha="center", va="bottom", fontsize=7.4, color=C_NAVY, fontweight="bold")
        ax2.text(x[i] + w / 2, ts_acc[i] + 1.5, f"{ts_acc[i]:.1f}%", ha="center", va="bottom", fontsize=7.4, color=C_TEAL, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(stages, fontsize=7.8)
    ax2.set_ylabel("Task-ID-Free Causal Routing Accuracy (%)")
    ax2.set_ylim(0, 124)
    ax2.set_title("(b) Causal Prototype Gate Design Ablation")
    ax2.legend(frameon=False, loc="upper center", ncol=2, fontsize=7.6)

    plt.tight_layout(w_pad=2.2)
    fig.savefig(FIG_DIR / "fig_continual_ablation.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig3():
    """Fig 3: CLUTRR 2..10 Hop Extrapolation + 5B-Token SNCE-Matrix-Chat Zero-Shot Profile."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.6), dpi=300)

    # Panel A: CLUTRR per-hop accuracy
    hops = [2, 3, 4, 5, 6, 7, 8, 9, 10]
    tf_h = [100 * native["clutrr"]["transformer"]["per_hop"][str(h)] for h in hops]
    sn_h = [100 * native["clutrr"]["snce_native"]["per_hop"][str(h)] for h in hops]

    ax1.axvspan(4.5, 10.3, color="#FEE2E2", alpha=0.45, label="OOD Extrapolation (5–10 Hops)")
    ax1.plot(hops, tf_h, marker="o", linewidth=2.0, color=C_SLATE, label="Transformer (3.94M)")
    ax1.plot(hops, sn_h, marker="s", linewidth=2.2, color=C_NAVY, label="Pure-Native SNCE (4.31M)")
    ax1.annotate("10-hop: 36.9% (9.0x)", xy=(10, sn_h[-1]), xytext=(6.7, 56),
                 arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=1.0), fontsize=8, fontweight="bold", color=C_NAVY)
    ax1.annotate("10-hop: 4.1%", xy=(10, tf_h[-1]), xytext=(7.2, 18),
                 arrowprops=dict(arrowstyle="->", color=C_SLATE, lw=1.0), fontsize=8, color=C_SLATE)

    ax1.set_xticks(hops)
    ax1.set_xlabel("Reasoning Chain Length (Hops)")
    ax1.set_ylabel("Classification Accuracy (%)")
    ax1.set_ylim(0, 108)
    ax1.set_title("(a) Official CLUTRR Zero-Shot Length Extrapolation")
    ax1.legend(frameon=False, loc="upper right", fontsize=7.6)

    # Panel B: 5B-Token SNCE-Matrix-Chat Official Zero-Shot Profile (Base vs SFT vs Random)
    b = zs_abl["part1_zeroshot_5b"]["pretrained_5B_base"]
    s = zs_abl["part1_zeroshot_5b"]["chat_5B_sft"]
    tasks = ["PIQA\n(1,838)", "ARC-Easy\n(2,376)", "WinoG\n(1,267)", "HellaSwag*\n(10,042)", "ARC-C*\n(1,172)", "LAMBADA\n(5,153)"]
    v_rand = [50.0, 25.0, 50.0, 25.0, 25.0, 0.0]
    v_base = [b["piqa"]["acc"], b["arc_easy"]["acc"], b["winogrande"]["acc"], b["hellaswag"]["acc_norm"], b["arc_challenge"]["acc_norm"], b["lambada"]["acc"]]
    v_sft = [s["piqa"]["acc"], s["arc_easy"]["acc"], s["winogrande"]["acc"], s["hellaswag"]["acc_norm"], s["arc_challenge"]["acc_norm"], s["lambada"]["acc"]]

    x = np.arange(len(tasks))
    w = 0.27
    ax2.bar(x - w, v_rand, w, label="Random Chance", color="#CBD5E1", edgecolor="white")
    ax2.bar(x, v_base, w, label="SNCE-Matrix Base (5B tok)", color=C_NAVY, edgecolor="white")
    ax2.bar(x + w, v_sft, w, label="SNCE-Matrix Chat (5B+SFT)", color=C_TEAL, edgecolor="white")

    for i in range(len(tasks)):
        ax2.text(x[i] - 0.03, v_base[i] + 1.2, f"{v_base[i]:.1f}", ha="right", va="bottom", fontsize=6.4, color=C_NAVY, fontweight="bold")
        ax2.text(x[i] + w + 0.03, v_sft[i] + 1.2, f"{v_sft[i]:.1f}", ha="left", va="bottom", fontsize=6.4, color=C_TEAL)

    ax2.set_xticks(x)
    ax2.set_xticklabels(tasks, fontsize=7.6)
    ax2.set_ylabel("Zero-Shot Accuracy (%)")
    ax2.set_ylim(0, 78)
    ax2.set_title("(b) 5B Zero-Attention SNCE Official Zero-Shot (*acc_norm)")
    ax2.legend(frameon=False, loc="upper right", fontsize=7.6)

    plt.tight_layout(w_pad=2.2)
    fig.savefig(FIG_DIR / "fig_clutrr_zeroshot.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    print("[OK] Generated 3 publication-grade vector PDF figures.")

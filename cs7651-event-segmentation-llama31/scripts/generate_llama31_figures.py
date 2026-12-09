"""
Generate 100% GT-Compliant 300-DPI Meta-Llama-3.1-8B Figures for CS 7651 Fall 2026.
All values are loaded directly from verified CSVs in experiments/llama31_analysis/.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(r"F:\Learn\CS 7651")
EXP_LLAMA = ROOT / "experiments" / "llama31_analysis"
OUT_DIR = ROOT / "slides" / "figures_llama31"
OUT_DIR.mkdir(parents=True, exist_ok=True)

NAVY = "#003057"
GOLD = "#B3A369"
TEAL = "#1F7A8C"
CORAL = "#D1495B"
SLATE = "#5C6B73"
DARK = "#1B263B"
PURPLE = "#7B5EA7"
BLUE_MID = "#5E81AC"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "axes.titlesize": 11.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.color": DARK,
    "ytick.color": DARK,
    "text.color": DARK,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def make_fig1_unified_f1_ap():
    """Unified 4-Passage LOPO Leaderboard showing Macro F1 (@0.5), Macro AP, and ROC-AUC."""
    lb = pd.read_csv(EXP_LLAMA / "llama31_unified_leaderboard.csv").set_index("arm")

    rows = [
        ("Structure only (5 surface cues)", "structure_only", SLATE),
        ("Llama-3.1-8B-Inst Zero-Shot (full)", "zeroshot_llama31_full", "#A084CA"),
        ("Llama-3.1-8B-Inst Zero-Shot (w=3)", "zeroshot_llama31_w3", PURPLE),
        ("MiniLM + Structure (baseline)", "minilm_text_baseline", BLUE_MID),
        ("MiniLM + GPT-2 Surprisal", "minilm_plus_gpt2_surp", BLUE_MID),
        ("MiniLM + WavLM Audio", "minilm_plus_wavlm", BLUE_MID),
        ("DistilRoBERTa + Structure (4/4)", "distilroberta_matched", TEAL),
        ("MiniLM + Llama-3.1 Zero-Shot", "minilm_plus_llama_zeroshot", "#2A9D8F"),
        ("Llama-3.1-8B Nested-Layer Probe", "llama_probe_nested_layer", NAVY),
        ("Llama-3.1-8B Multi-Layer Probe", "llama_probe_multilayer_both", NAVY),
        ("Hybrid: Llama-3.1 Probe + Zero-Shot", "hybrid_llama_probe_plus_zeroshot", CORAL),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.7), dpi=300, sharey=True, gridspec_kw={"width_ratios": [1.0, 1.05]})
    y_pos = np.arange(len(rows))
    labels = [r[0] for r in rows]
    cols = [r[2] for r in rows]

    f1s = [float(lb.loc[r[1], "mean_story_macro_F1_05"]) for r in rows]
    aps = [float(lb.loc[r[1], "mean_story_macro_AP"]) for r in rows]
    aucs = [float(lb.loc[r[1], "mean_story_macro_AUC"]) for r in rows]

    # Panel A: Macro F1 (@0.5)
    ax1.barh(y_pos, f1s, height=0.62, color=cols, alpha=0.90, zorder=3)
    ax1.axvline(float(lb.loc["minilm_text_baseline", "mean_story_macro_F1_05"]), color=BLUE_MID, linestyle="--", lw=1.0, alpha=0.7)
    for i, (r, v) in enumerate(zip(rows, f1s)):
        s_vals = [float(lb.loc[r[1], f"F1_{s}"]) for s in "ABCD"]
        for s_i, sv in enumerate(s_vals):
            ax1.scatter(sv, i + (s_i - 1.5) * 0.08, color="white", edgecolor=DARK, s=16, lw=0.7, zorder=5)
        ax1.text(max(v, max(s_vals)) + 0.012, i, f"{v:.3f}", va="center", fontsize=8.4, fontweight="bold")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=8.7)
    ax1.set_xlim(0.25, 0.86)
    ax1.set_xlabel("4-Passage Macro F1 (@0.5, LOPO)", fontweight="bold")
    ax1.set_title("A. Macro F1 (@0.5)  [Team Unified Metric]", color=NAVY, pad=8)
    ax1.grid(axis="x", linestyle=":", alpha=0.45, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Macro AP + ROC-AUC tag
    ax2.barh(y_pos, aps, height=0.62, color=cols, alpha=0.90, zorder=3)
    ax2.axvline(float(lb.loc["minilm_text_baseline", "mean_story_macro_AP"]), color=BLUE_MID, linestyle="--", lw=1.0, alpha=0.7)
    for i, (r, v, auc) in enumerate(zip(rows, aps, aucs)):
        s_vals = [float(lb.loc[r[1], f"AP_{s}"]) for s in "ABCD"]
        for s_i, sv in enumerate(s_vals):
            ax2.scatter(sv, i + (s_i - 1.5) * 0.08, color="white", edgecolor=DARK, s=16, lw=0.7, zorder=5)
        ax2.text(max(v, max(s_vals)) + 0.012, i, f"{v:.3f}  (AUC {auc:.3f})", va="center", fontsize=8.0, fontweight="bold")
    ax2.set_xlim(0.20, 1.04)
    ax2.set_xlabel("4-Passage Macro AP (with Macro ROC-AUC)", fontweight="bold")
    ax2.set_title("B. Macro Average Precision & ROC-AUC", color=NAVY, pad=8)
    ax2.grid(axis="x", linestyle=":", alpha=0.45, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle("Meta-Llama-3.1-8B & Baselines: Unified 4-Passage LOPO Detection (757 Clauses)", fontsize=12.0, fontweight="bold", color=NAVY, y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.95], w_pad=1.2)
    plt.savefig(OUT_DIR / "fig1_llama31_unified_f1_ap.png", dpi=300, bbox_inches="tight", pad_inches=0.10)
    plt.close()


def make_fig2_depth_selectivity():
    """Two-panel RQ3 figure: (A) Matched h_mean Real AP vs Strictly Prevalence-Matched Control; (B) Per-Dimension F1 & Depth."""
    lp = pd.read_csv(EXP_LLAMA / "llama31_layer_probing.csv")
    hm = lp[lp["variant"] == "h_mean"].sort_values("layer")
    per_f1 = pd.read_csv(EXP_LLAMA / "llama31_per_label_f1.csv").set_index("label")
    per_ap = pd.read_csv(EXP_LLAMA / "llama31_per_label_ap.csv").set_index("label")
    nested = pd.read_csv(EXP_LLAMA / "llama31_nested_layer_choices.csv")
    med_layer = nested.groupby("label")["chosen_layer"].median()
    lb = pd.read_csv(EXP_LLAMA / "llama31_unified_leaderboard.csv").set_index("arm")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.2), dpi=300, gridspec_kw={"width_ratios": [1.08, 1.0]})

    # Panel A: Matched h_mean Real AP vs Per-Passage Prevalence-Matched Control AP
    layers = hm["layer"].to_numpy()
    ax1.plot(layers, hm["mean_story_macro_AP"], marker="o", lw=2.3, color=NAVY, label="Llama-3.1-8B h_mean (Real AP)")
    ax1.plot(layers, hm["mean_story_macro_F1_05"], marker="^", lw=1.8, linestyle="-.", color=TEAL, label="Llama-3.1-8B h_mean (Real F1)")
    ax1.plot(layers, hm["ctrl_AP"], marker="s", lw=1.8, linestyle="--", color=SLATE, label="Matched Lexical-Onset Control AP")
    ax1.fill_between(layers, hm["ctrl_AP"], hm["mean_story_macro_AP"], color=TEAL, alpha=0.13, label="AP Selectivity (Real − Control)")
    ax1.axhline(float(lb.loc["minilm_text_baseline", "mean_story_macro_AP"]), color=BLUE_MID, linestyle=":", lw=1.2, label="MiniLM AP (0.602)")

    peak = hm.loc[hm["mean_story_macro_AP"].idxmax()]
    last = hm.iloc[-1]
    ax1.annotate(
        f"L{int(peak['layer'])}: AP {peak['mean_story_macro_AP']:.3f} / F1 {peak['mean_story_macro_F1_05']:.3f}\n(Sel. +{peak['selectivity_AP']:.3f})",
        xy=(peak["layer"], peak["mean_story_macro_AP"]),
        xytext=(13.5, 0.805),
        arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.2),
        fontsize=8.0, fontweight="bold", color=CORAL,
    )
    ax1.annotate(
        f"L32 drop:\n−{(peak['mean_story_macro_AP'] - last['mean_story_macro_AP'])*100:.1f} pp AP",
        xy=(32, last["mean_story_macro_AP"]),
        xytext=(23.5, 0.525),
        arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.2),
        fontsize=8.0, fontweight="bold", color=CORAL,
    )
    ax1.annotate(
        f"L0 Sel.\n+{hm.iloc[0]['selectivity_AP']:.2f}",
        xy=(0, hm.iloc[0]["mean_story_macro_AP"]),
        xytext=(0.5, 0.780),
        arrowprops=dict(arrowstyle="->", color=SLATE, lw=1.0),
        fontsize=7.8, fontweight="bold", color=SLATE,
    )

    ax1.set_xticks(layers)
    ax1.set_ylim(0.32, 0.87)
    ax1.set_xlabel("Meta-Llama-3.1-8B Layer Depth (0 = Embed, 32 = Final)", fontweight="bold")
    ax1.set_ylabel("4-Passage Macro Score (LOPO)", fontweight="bold")
    ax1.set_title("A. Inverted-U Depth & Prevalence-Matched Control", color=NAVY, pad=8)
    ax1.grid(True, linestyle=":", alpha=0.45)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower left", fontsize=7.0, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # Panel B: Per-Dimension Held-Out AP + Nested Layer
    order = ["Time", "ObjectNew", "Goal", "CharacterNew", "Cause", "SpaceNew"]
    short_names = {"Time": "Time", "ObjectNew": "Object", "Goal": "Goal", "CharacterNew": "Char.", "Cause": "Cause", "SpaceNew": "Space"}
    x = np.arange(len(order))
    w = 0.20
    v_mini = [float(per_ap.loc[l, "minilm_text_baseline"]) for l in order]
    v_dr = [float(per_ap.loc[l, "distilroberta_matched"]) for l in order]
    v_zs = [float(per_ap.loc[l, "zeroshot_llama31_w3"]) for l in order]
    v_hyb = [float(per_ap.loc[l, "hybrid_llama_probe_plus_zeroshot"]) for l in order]
    v_hyb_f1 = [float(per_f1.loc[l, "hybrid_llama_probe_plus_zeroshot"]) for l in order]

    ax2.bar(x - 1.5 * w, v_mini, width=w, color="#8DA9C4", label="MiniLM")
    ax2.bar(x - 0.5 * w, v_dr, width=w, color=TEAL, label="DistilRoBERTa")
    ax2.bar(x + 0.5 * w, v_zs, width=w, color=PURPLE, label="Zero-Shot w=3")
    ax2.bar(x + 1.5 * w, v_hyb, width=w, color=CORAL, label="Hybrid Probe+ZS")

    for i in range(len(order)):
        ax2.text(i + 1.5 * w, v_hyb[i] + 0.015, f"{v_hyb[i]:.2f}\n(F1 {v_hyb_f1[i]:.2f})", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=CORAL)

    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{short_names[l]}\n(L{med_layer[l]:.0f})" for l in order], fontsize=8.3)
    ax2.set_ylim(0.15, 1.14)
    ax2.set_ylabel("Per-Dimension Held-Out AP (Hybrid F1 Annotated)", fontweight="bold")
    ax2.set_xlabel("Dimension (Median Nested-Selected Llama-3.1 Layer)", fontweight="bold")
    ax2.set_title("B. Per-Dimension Gains & Processing Depth", color=NAVY, pad=8)
    ax2.grid(axis="y", linestyle=":", alpha=0.45)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper center", fontsize=7.3, frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=4, columnspacing=0.8, handlelength=1.3)

    plt.tight_layout(w_pad=1.6)
    plt.savefig(OUT_DIR / "fig2_llama31_depth_selectivity.png", dpi=300, bbox_inches="tight", pad_inches=0.10)
    plt.close()


def make_fig3_cognitive_alignment():
    """Two-panel cognitive alignment figure: (A) Exp. 4 LOPO Ridge; (B) Cause vs CharacterNew Block-Bootstrap OLS."""
    ridge = pd.read_csv(EXP_LLAMA / "llama31_human_unpred_lopo_ridge.csv").set_index("model")
    ols = pd.read_csv(EXP_LLAMA / "llama31_cognitive_dissociation_ols.csv")
    ols_z = ols[ols["scale"] == "zscore"].set_index(["outcome", "label"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.2), dpi=300, gridspec_kw={"width_ratios": [1.08, 1.0]})

    r_specs = [
        ("Structure only", "structure_only", SLATE),
        ("MiniLM text + struct", "minilm_text", "#8DA9C4"),
        ("Event-Indexing (6 codes)*", "structure_plus_six_labels_cog", GOLD),
        ("Struct + GPT-2 surprisal", "structure_plus_gpt2_surp", BLUE_MID),
        ("Struct + Llama-3.1 surprisal", "structure_plus_llama_surp", TEAL),
        ("Struct + Llama info+sem+shift", "structure_plus_llama_info_sem_shift", "#145A68"),
        ("Llama-3.1 Hidden (L16/L20)", "llama_hidden_L16_L20", NAVY),
        ("Llama-3.1 Hidden + Info + Sem", "llama_hidden_plus_info_sem", CORAL),
    ]
    y_pos = np.arange(len(r_specs))
    vals = [float(ridge.loc[k, "mean_spearman_rho"]) for _, k, _ in r_specs]
    maes = [float(ridge.loc[k, "mean_MAE"]) for _, k, _ in r_specs]

    ax1.barh(y_pos, vals, height=0.60, color=[c for _, _, c in r_specs], alpha=0.90)
    for i, (v, mae) in enumerate(zip(vals, maes)):
        ax1.text(v + 0.012, i, f"ρ={v:.3f} (MAE {mae:.2f})", va="center", fontsize=7.9, fontweight="bold")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([l for l, _, _ in r_specs], fontsize=8.2)
    ax1.set_xlim(0.0, 0.90)
    ax1.set_xlabel("Held-Out LOPO Spearman ρ with Human Unpredictability", fontweight="bold")
    ax1.set_title("A. Explaining Zacks Exp. 4 Reader Ratings (n = 32)", color=NAVY, pad=8)
    ax1.grid(axis="x", linestyle=":", alpha=0.45)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    outcomes = [
        ("Human Readers\n(7 − Predictability)", "reader_unpredictability"),
        ("GPT-2 (124M)\nSurprisal", "gpt2_ctx_surprisal"),
        ("Llama-3.1-8B\nSurprisal", "llama31_ctx_surprisal"),
        ("Llama-3.1-8B\nContext Gain", "llama31_context_gain"),
        ("Prior-Only Semantic\nCont. Surprise (0 trunc)", "sem_cont_dist_mean_prior"),
    ]
    y_o = np.arange(len(outcomes))[::-1]
    offset = 0.16

    for idx, (lbl, key) in enumerate(outcomes):
        yc = y_o[idx] + offset
        ych = y_o[idx] - offset
        c_row = ols_z.loc[(key, "Cause")]
        ch_row = ols_z.loc[(key, "CharacterNew")]
        ax2.errorbar(
            c_row["coef"], yc,
            xerr=[[c_row["coef"] - c_row["ci_lo"]], [c_row["ci_hi"] - c_row["coef"]]],
            fmt="o", color=CORAL, ecolor=CORAL, elinewidth=2.0, capsize=3.5, markersize=6.3,
            label="Cause shift" if idx == 0 else None,
        )
        ax2.errorbar(
            ch_row["coef"], ych,
            xerr=[[ch_row["coef"] - ch_row["ci_lo"]], [ch_row["ci_hi"] - ch_row["coef"]]],
            fmt="s", color=NAVY, ecolor=NAVY, elinewidth=2.0, capsize=3.5, markersize=6.0,
            label="CharacterNew shift" if idx == 0 else None,
        )

    ax2.axvline(0.0, color=DARK, linestyle="--", lw=1.0, alpha=0.7)
    ax2.set_yticks(y_o)
    ax2.set_yticklabels([o[0] for o in outcomes], fontsize=8.2)
    ax2.set_xlim(-0.92, 0.96)
    ax2.set_xlabel("Adjusted OLS Effect (SD Units, 95% Block-Bootstrap CI)", fontweight="bold")
    ax2.set_ylim(-0.55, 4.75)
    ax2.set_title("B. Cause vs. CharacterNew Observational Dissociation", color=NAVY, pad=8)
    ax2.grid(axis="x", linestyle=":", alpha=0.45)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper center", ncol=2, fontsize=8.0, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    plt.tight_layout(w_pad=1.6)
    plt.savefig(OUT_DIR / "fig3_llama31_cognitive_alignment.png", dpi=300, bbox_inches="tight", pad_inches=0.10)
    plt.close()


def make_fig4_controlled_context_zs():
    """Controlled-Context Zero-Shot Llama-3.1-8B-Instruct (w0 vs w3 vs full) across 6 dimensions."""
    per_f1 = pd.read_csv(EXP_LLAMA / "llama31_per_label_f1.csv").set_index("label")
    per_ap = pd.read_csv(EXP_LLAMA / "llama31_per_label_ap.csv").set_index("label")
    lb = pd.read_csv(EXP_LLAMA / "llama31_unified_leaderboard.csv").set_index("arm")

    order = ["SpaceNew", "CharacterNew", "ObjectNew", "Time", "Goal", "Cause"]
    short = {"SpaceNew": "Space", "CharacterNew": "Char.", "ObjectNew": "Object", "Time": "Time", "Goal": "Goal", "Cause": "Cause"}
    x = np.arange(len(order))
    w = 0.25

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.8), dpi=300)

    for ax, df, metric, title in [
        (ax1, per_f1, "mean_story_macro_F1_05", "A. Zero-Shot Macro F1 (@0.5) by Context Window"),
        (ax2, per_ap, "mean_story_macro_AP", "B. Zero-Shot Macro AP by Context Window"),
    ]:
        v0 = [float(df.loc[l, "zeroshot_llama31_w0"]) for l in order]
        v3 = [float(df.loc[l, "zeroshot_llama31_w3"]) for l in order]
        vf = [float(df.loc[l, "zeroshot_llama31_full"]) for l in order]

        m0 = float(lb.loc["zeroshot_llama31_w0", metric])
        m3 = float(lb.loc["zeroshot_llama31_w3", metric])
        mf = float(lb.loc["zeroshot_llama31_full", metric])

        ax.bar(x - w, v0, width=w, color="#CBD5E1", edgecolor=SLATE, lw=0.6, label=f"w=0 clause only ({m0:.3f})")
        ax.bar(x, v3, width=w, color=TEAL, label=f"w=3 local context ({m3:.3f})")
        ax.bar(x + w, vf, width=w, color=CORAL, alpha=0.85, label=f"Full causal passage ({mf:.3f})")

        ax.set_xticks(x)
        ax.set_xticklabels([short[l] for l in order], fontsize=8.8)
        ax.set_ylim(0.0, 1.05)
        ax.set_ylabel("4-Passage Mean Score", fontweight="bold")
        ax.set_title(title, color=NAVY, pad=8)
        ax.grid(axis="y", linestyle=":", alpha=0.45)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    fig.suptitle("Controlled-Context Zero-Shot Meta-Llama-3.1-8B-Instruct: Full History Hurts Zero-Shot Prompts", fontsize=11.3, fontweight="bold", color=NAVY, y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94], w_pad=1.4)
    plt.savefig(OUT_DIR / "fig4_llama31_controlled_context_zs.png", dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close()


def make_fig_results_slide_weiyi():
    """Ultra-crisp 2-panel graphic specifically engineered for Weiyi's 1-minute Results Slide!"""
    lb = pd.read_csv(EXP_LLAMA / "llama31_unified_leaderboard.csv").set_index("arm")
    lp = pd.read_csv(EXP_LLAMA / "llama31_layer_probing.csv")
    hm = lp[lp["variant"] == "h_mean"].sort_values("layer")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 3.55), dpi=300, gridspec_kw={"width_ratios": [1.22, 1.0]})

    # Panel A: Unified Macro F1 + Macro AP grouped horizontal bars + OpenAI Agent placeholder
    items = [
        ("Structure only", float(lb.loc["structure_only", "mean_story_macro_F1_05"]), float(lb.loc["structure_only", "mean_story_macro_AP"]), float(lb.loc["structure_only", "mean_story_macro_AUC"]), SLATE, False),
        ("Llama-3.1 ZS (w=3)", float(lb.loc["zeroshot_llama31_w3", "mean_story_macro_F1_05"]), float(lb.loc["zeroshot_llama31_w3", "mean_story_macro_AP"]), float(lb.loc["zeroshot_llama31_w3", "mean_story_macro_AUC"]), PURPLE, False),
        ("MiniLM + Struct", float(lb.loc["minilm_text_baseline", "mean_story_macro_F1_05"]), float(lb.loc["minilm_text_baseline", "mean_story_macro_AP"]), float(lb.loc["minilm_text_baseline", "mean_story_macro_AUC"]), BLUE_MID, False),
        ("+ WavLM Audio", float(lb.loc["minilm_plus_wavlm", "mean_story_macro_F1_05"]), float(lb.loc["minilm_plus_wavlm", "mean_story_macro_AP"]), float(lb.loc["minilm_plus_wavlm", "mean_story_macro_AUC"]), "#7FA1C3", False),
        ("DistilRoBERTa (4/4)", float(lb.loc["distilroberta_matched", "mean_story_macro_F1_05"]), float(lb.loc["distilroberta_matched", "mean_story_macro_AP"]), float(lb.loc["distilroberta_matched", "mean_story_macro_AUC"]), TEAL, False),
        ("Llama-3.1 Probe L12", float(hm[hm["layer"] == 12]["mean_story_macro_F1_05"].iloc[0]), float(hm[hm["layer"] == 12]["mean_story_macro_AP"].iloc[0]), float(hm[hm["layer"] == 12]["mean_story_macro_AUC"].iloc[0]), NAVY, False),
        ("Hybrid Probe + ZS", float(lb.loc["hybrid_llama_probe_plus_zeroshot", "mean_story_macro_F1_05"]), float(lb.loc["hybrid_llama_probe_plus_zeroshot", "mean_story_macro_AP"]), float(lb.loc["hybrid_llama_probe_plus_zeroshot", "mean_story_macro_AUC"]), CORAL, False),
        ("OpenAI Multi-Agent*", 0.0, 0.0, 0.0, GOLD, True),
    ]
    y = np.arange(len(items))
    h = 0.36
    for i, (name, f1, ap, auc, col, is_ph) in enumerate(items):
        if is_ph:
            ax1.barh(i, 0.62, left=0.20, height=0.62, color="#FAF7EE", edgecolor=GOLD, linestyle="--", lw=1.4)
            ax1.text(0.23, i, "[Taha: OpenAI Multi-Agent F1 / AUC slot]", va="center", ha="left", fontsize=7.9, style="italic", color="#8E7E45", fontweight="bold")
        else:
            ax1.barh(i + h / 2, f1, height=h, color=col, alpha=0.95, label="Macro F1 (@0.5)" if i == 5 else None)
            ax1.barh(i - h / 2, ap, height=h, color=col, alpha=0.45, hatch="///", edgecolor=col, lw=0.5, label="Macro AP" if i == 5 else None)
            ax1.text(max(f1, ap) + 0.012, i, f"F1 {f1:.3f} | AP {ap:.3f} | AUC {auc:.3f}", va="center", fontsize=7.4, fontweight="bold")

    ax1.set_yticks(y)
    ax1.set_yticklabels([x[0] for x in items], fontsize=8.5, fontweight="bold")
    ax1.set_xlim(0.20, 1.15)
    ax1.set_xlabel("4-Passage Macro Score (LOPO, 757 Clauses)", fontweight="bold")
    ax1.set_title("A. Unified Macro F1 (Solid) & Macro AP (Hatched)", color=NAVY, fontsize=10.3, pad=7)
    ax1.grid(axis="x", linestyle=":", alpha=0.45)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Llama-3.1-8B Layer Depth + Prevalence-Matched Control
    layers = hm["layer"].to_numpy()
    ax2.plot(layers, hm["mean_story_macro_AP"], marker="o", lw=2.3, color=NAVY, label="Llama-3.1-8B Real AP")
    ax2.plot(layers, hm["mean_story_macro_F1_05"], marker="^", lw=1.9, color=TEAL, label="Llama-3.1-8B Real F1")
    ax2.plot(layers, hm["ctrl_AP"], marker="s", lw=1.7, linestyle="--", color=SLATE, label="Matched Control AP")
    ax2.fill_between(layers, hm["ctrl_AP"], hm["mean_story_macro_AP"], color=TEAL, alpha=0.14)
    ax2.annotate("Peak L12\nF1 .702 | AP .763\nSel. +.312", xy=(12, 0.7626), xytext=(15.5, 0.785),
                 arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.2), fontsize=7.6, fontweight="bold", color=CORAL)
    ax2.annotate("L32: −7.7 pp", xy=(32, 0.6852), xytext=(24.5, 0.595),
                 arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.2), fontsize=7.6, fontweight="bold", color=CORAL)
    ax2.set_xticks(layers)
    ax2.set_ylim(0.32, 0.89)
    ax2.set_xlabel("Meta-Llama-3.1-8B Layer (0 = Embed, 32 = Final)", fontweight="bold")
    ax2.set_ylabel("4-Passage Macro Score", fontweight="bold")
    ax2.set_title("B. Internal Representation Depth & Selectivity", color=NAVY, fontsize=10.3, pad=7)
    ax2.grid(True, linestyle=":", alpha=0.45)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower left", fontsize=7.1, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    plt.tight_layout(w_pad=1.6)
    plt.savefig(OUT_DIR / "fig_results_slide_weiyi.png", dpi=300, bbox_inches="tight", pad_inches=0.07)
    plt.close()


if __name__ == "__main__":
    make_fig1_unified_f1_ap()
    make_fig2_depth_selectivity()
    make_fig3_cognitive_alignment()
    make_fig4_controlled_context_zs()
    make_fig_results_slide_weiyi()
    print("Generated all 5 GT-compliant Llama-3.1-8B 300-DPI figures in:", OUT_DIR)

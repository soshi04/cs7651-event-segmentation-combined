"""Figures for the belief-segmentation and boundary-surprisal results.

Usage: python figures_beliefs.py <out_dir> <fig_dir>
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

S1, S2, S3 = "#257de0", "#f47230", "#00b894"
INK, INK2, SURFACE = "#191919", "#666666", "#ffffff"
STORIES = ["A", "B", "C", "D"]


def style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(axis="x" if ax.get_yaxis().get_label().get_text() == "" else "y",
            color="#e6e6e6", lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#cccccc")
    ax.tick_params(colors=INK2, labelsize=9, length=0)


def fig_blockiness(out, figdir):
    d = pd.read_csv(os.path.join(out, "belief_blockiness.csv"))
    modes = [("w0", "no context", S1), ("w3", "3 clauses", S2), ("full", "whole story", S3)]
    fig, ax = plt.subplots(figsize=(7.2, 4.0), facecolor=SURFACE)
    w = 0.26
    for i, (m, lab, col) in enumerate(modes):
        sub = d[d.ctx_mode == m].set_index("story").reindex(STORIES)
        xs = [j + (i - 1) * (w + 0.012) for j in range(len(STORIES))]
        ax.bar(xs, -sub["z"].to_numpy(), width=w, color=col, label=lab, zorder=3)
    ax.set_xticks(range(len(STORIES)))
    ax.set_xticklabels([f"Story {s}" for s in STORIES], color=INK, fontsize=10)
    ax.set_ylabel("segments tighter than shuffled order (z)", color=INK, fontsize=10)
    ax.set_title("Llama's stated situation model gets blockier with more context",
                 color=INK, fontsize=11.5, loc="left", pad=12)
    style(ax)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK2, ncol=3,
              loc="upper center", bbox_to_anchor=(0.5, -0.11))
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "belief_blockiness.png"), dpi=170,
                bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def fig_surprisal(out, figdir):
    d = pd.read_csv(os.path.join(out, "boundary_surprisal_summary.csv"))
    d = d[(d.adjust == "raw") & (d.offset == 0)]
    measures = [
        ("llama_context_gain", "how much context helps"),
        ("llama_entropy_reduction", "how much context cuts uncertainty"),
        ("llama_ctx_nats_per_word", "surprisal per word"),
        ("llama_ctx_max_tok_surp", "peak token surprisal"),
    ]
    srcs = [("activation_w3", "boundaries from activations", S1),
            ("human_NumChanges", "boundaries from human labels", S2)]
    fig, ax = plt.subplots(figsize=(7.6, 4.2), facecolor=SURFACE)
    h = 0.32
    for i, (src, lab, col) in enumerate(srcs):
        vals = [float(d[(d.source == src) & (d.measure == m)]["combined_z"].iloc[0])
                for m, _ in measures]
        ys = [j + (0.5 - i) * (h + 0.015) for j in range(len(measures))]
        ax.barh(ys, vals, height=h, color=col, label=lab, zorder=3)
    for x in (-1.96, 1.96):
        ax.axvline(x, color=INK2, lw=1.0, ls=(0, (4, 3)), zorder=2)
    ax.set_yticks(range(len(measures)))
    ax.set_yticklabels([lab for _, lab in measures], color=INK, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlabel("combined z at boundary clauses (dashed lines: significance)",
                  color=INK, fontsize=10)
    ax.set_title("Boundaries are not where the model is surprised,\n"
                 "they are where context stops helping",
                 color=INK, fontsize=11.5, loc="left", pad=12)
    style(ax)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK2, ncol=2,
              loc="upper center", bbox_to_anchor=(0.5, -0.14))
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "boundary_context_gain.png"), dpi=170,
                bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    out, figdir = sys.argv[1], sys.argv[2]
    os.makedirs(figdir, exist_ok=True)
    fig_blockiness(out, figdir)
    fig_surprisal(out, figdir)
    print("wrote belief_blockiness.png, boundary_context_gain.png")

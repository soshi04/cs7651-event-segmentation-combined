"""Figure for the steering run: what each direction did to the six readouts.

    python figures_steer.py <steer_out_dir> <fig_dir> [positions] [alpha]
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

LABELS = ["Time", "SpaceNew", "ObjectNew", "CharacterNew", "Cause", "Goal"]
HI, NEUTRAL, INK, INK2, SURFACE = "#257de0", "#c2c2c2", "#191919", "#666666", "#ffffff"
TITLES = {"Goal": "Goal direction", "Time": "Time direction",
          "random": "random direction", "shuffled": "shuffled-label direction"}


def main():
    out, figdir = sys.argv[1], sys.argv[2]
    pos = sys.argv[3] if len(sys.argv) > 3 else "last"
    alpha = float(sys.argv[4]) if len(sys.argv) > 4 else -0.4
    os.makedirs(figdir, exist_ok=True)

    s = pd.read_csv(os.path.join(out, "steer_logodds_summary.csv"))
    s = s[(s.positions == pos) & (s.alpha == alpha)]
    order = [d for d in ["Goal", "Time", "random", "shuffled"] if d in set(s.direction)]
    lim = max(abs(s.ci_lo.min()), abs(s.ci_hi.max())) * 1.12

    fig, axes = plt.subplots(2, 2, figsize=(8.4, 5.6), facecolor=SURFACE, sharex=True, sharey=True)
    for ax, d in zip(axes.ravel(), order):
        g = s[s.direction == d].set_index("label").reindex(LABELS)
        cols = [HI if lab == d else NEUTRAL for lab in LABELS]
        ax.bar(range(len(LABELS)), g["mean_dlo"], color=cols, width=0.68, zorder=3)
        ax.errorbar(range(len(LABELS)), g["mean_dlo"],
                    yerr=[g["mean_dlo"] - g["ci_lo"], g["ci_hi"] - g["mean_dlo"]],
                    fmt="none", ecolor=INK2, elinewidth=1.0, capsize=2.5, zorder=4)
        ax.axhline(0, color="#999999", lw=1.0, zorder=2)
        ax.set_title(TITLES.get(d, d), color=INK, fontsize=10.5, loc="left", pad=6)
        ax.set_ylim(-lim, lim)
        ax.set_facecolor(SURFACE)
        ax.grid(axis="y", color="#ededed", lw=0.8, zorder=0)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color("#cccccc")
        ax.tick_params(colors=INK2, labelsize=8.5, length=0)
        ax.set_xticks(range(len(LABELS)))
        ax.set_xticklabels(LABELS, rotation=38, ha="right")

    for ax in axes[:, 0]:
        ax.set_ylabel("log-odds shift", color=INK, fontsize=9.5)
    fig.suptitle("What each steering direction did to the six readouts (blue: its own label)",
                 color=INK, fontsize=11.5, x=0.012, ha="left", y=0.985)
    fig.tight_layout(rect=(0, 0, 1, 0.945))
    fig.savefig(os.path.join(figdir, "steer_profiles.png"), dpi=170,
                bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print("wrote steer_profiles.png")


if __name__ == "__main__":
    main()

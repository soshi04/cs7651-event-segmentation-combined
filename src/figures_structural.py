import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

RESULTS, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
INK2, MUTED = "#52514e", "#898781"
BLUE, ORANGE, SURFACE = "#2a78d6", "#eb6834", "#fcfcfb"
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
                     "savefig.facecolor": SURFACE, "axes.edgecolor": "#c3c2b7",
                     "axes.labelcolor": INK2, "font.size": 9})


P = pd.read_csv(os.path.join(RESULTS, "encoder_redundancy_probe.csv"), index_col=0)
col = "encoder + 3 clauses (w=3)"
P = P.sort_values(col)
colors = [BLUE if d == "current clause" else ORANGE for d in P["describes"]]
fig, ax = plt.subplots(figsize=(7.6, 4.6))
ax.barh(range(len(P)), P[col], color=colors, height=.68)
ax.axvline(.5, color=MUTED, lw=1, ls="--")
ax.set_yticks(range(len(P)))
ax.set_yticklabels(P.index, fontsize=9)
ax.set_xlim(.4, 1.0)
ax.set_xlabel("ridge probe AUC")
ax.set_title("Structural features recovered from the frozen encoder", fontsize=11, loc="left")
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
ax.legend(handles=[Patch(color=BLUE, label="current clause"),
                   Patch(color=ORANGE, label="previous clause or transition")],
          loc="lower right", frameon=False, fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "encoder_redundancy_probe.png"), dpi=200, bbox_inches="tight")


c = pd.read_csv(os.path.join(RESULTS, "structural_contrasts.csv"))
m = c[c["comparison"].str.startswith("3B joint (w=3) + structural vs 3B joint (w=3)")]
m = m[m["label"] != "macro"].set_index("label")
m = m.loc[["Time", "SpaceNew", "ObjectNew", "Cause", "Goal", "CharacterNew"]]
fig, ax = plt.subplots(figsize=(7.2, 3.8))
yy = np.arange(len(m))[::-1]
colors = [ORANGE if l == "CharacterNew" else BLUE for l in m.index]
ax.hlines(yy, m["CI_low"], m["CI_high"], color=colors, lw=2.4, alpha=.45)
ax.scatter(m["gain"], yy, color=colors, s=52, zorder=3)
ax.axvline(0, color=MUTED, lw=1)
ax.set_yticks(yy)
ax.set_yticklabels(m.index)
ax.set_xlabel("change in mean per-story AP")
ax.set_title("Adding structural features to the joint encoder (w = 3)", fontsize=11, loc="left")
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
ax.legend(handles=[Patch(color=BLUE, label="other labels"),
                   Patch(color=ORANGE, label="CharacterNew (defined by subject change)")],
          loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2, frameon=False, fontsize=8.5)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "structural_feature_gains.png"), dpi=200, bbox_inches="tight")


r1 = pd.read_csv(os.path.join(RESULTS, "predictability_regression_robust_semdist_w1.csv"), index_col=0)
r3 = pd.read_csv(os.path.join(RESULTS, "predictability_regression_robust_semdist_w3.csv"), index_col=0)
fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.0), sharex=True)
for ax, r, t in zip(axes, [r1, r3], ["semantic distance, w = 1", "semantic distance, w = 3"]):
    yy = np.arange(len(r))[::-1]
    ax.hlines(yy + .13, r["OLS CI low"], r["OLS CI high"], color=MUTED, lw=2.2)
    ax.hlines(yy - .13, r["block boot CI low"], r["block boot CI high"], color=BLUE, lw=2.2)
    ax.scatter(r["standardized beta"], yy, color="#0b0b0b", s=24, zorder=3)
    ax.axvline(0, color="#e34948", lw=1, ls="--")
    ax.set_yticks(yy)
    ax.set_yticklabels(r.index)
    ax.set_title(t, fontsize=10, loc="left")
    ax.set_xlabel("standardized beta")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
fig.legend(handles=[Patch(color=MUTED, label="OLS"), Patch(color=BLUE, label="block bootstrap")],
           loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=2, frameon=False, fontsize=8.5)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "predictability_robust_intervals.png"), dpi=200, bbox_inches="tight")
print("wrote:", sorted(os.listdir(OUT)))

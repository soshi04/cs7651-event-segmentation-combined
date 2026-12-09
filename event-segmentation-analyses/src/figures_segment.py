import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

import segment as hs

STAGE, OUT, RESULTS = sys.argv[1], sys.argv[2], sys.argv[3]
data = hs.load_data(STAGE)
REPS = hs.load_reps(STAGE, data)
groups = data["Story"].to_numpy()
os.makedirs(OUT, exist_ok=True)
INK2, MUTED = "#52514e", "#898781"
BLUE, ORANGE, SURFACE = "#2a78d6", "#eb6834", "#fcfcfb"
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
                     "savefig.facecolor": SURFACE, "axes.edgecolor": "#c3c2b7",
                     "axes.labelcolor": INK2, "font.size": 9})

HEAD = "DistilRoBERTa w=3 (current pool)"
sweep = pd.read_csv(os.path.join(RESULTS, "k_sweep.csv"))
conf = pd.read_csv(os.path.join(RESULTS, "segment_controls.csv"))


fig, axes = plt.subplots(1, 4, figsize=(13, 3.1), sharey=True)
for ax, rep in zip(axes, sweep["rep"].unique()):
    for order, col in [("real", BLUE), ("shuffled clauses", MUTED)]:
        g = sweep[(sweep.rep == rep) & (sweep.order == order)].groupby("K")["z"].mean()
        ax.plot(g.index, g.values, color=col, lw=1.8, label=order)
    ax.axhline(0, color="#c3c2b7", lw=1)
    ax.set_title(rep, fontsize=9, loc="left")
    ax.set_xlabel("number of segments (K)")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
axes[0].set_ylabel("z vs length-matched null")
axes[0].legend(frameon=False, fontsize=8, loc="upper left")
fig.suptitle("Do unsupervised boundaries in model activations land on annotated changes?",
             fontsize=11, x=.005, ha="left")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "z_vs_k.png"), dpi=200, bbox_inches="tight")


order_labels = ["Time", "SpaceNew", "ObjectNew", "CharacterNew", "Cause", "Goal"]
sub = conf[conf.rep == HEAD]
piv = sub.pivot_table(index="target", columns="null", values="z").loc[order_labels]
fig, ax = plt.subplots(figsize=(7.0, 3.4))
y = np.arange(len(piv))[::-1]
ax.barh(y + .18, piv["plain"], height=.34, color=BLUE, label="vs length-matched null")
ax.barh(y - .18, piv["stratified"], height=.34, color=ORANGE,
        label="also matched on sentence starts")
ax.axvline(0, color=MUTED, lw=1)
ax.set_yticks(y)
ax.set_yticklabels(piv.index)
ax.set_xlabel("z")
ax.set_title(f"Which annotated dimensions the boundaries track\n{HEAD}, K = 20",
             fontsize=10.5, loc="left")
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "by_label.png"), dpi=200, bbox_inches="tight")


E = REPS[HEAD]
idx = np.flatnonzero(groups == "B")
X = hs.zscore(E[idx])
cuts = hs.all_segmentations(X, 20)[20]
nchg = data["NumChanges"].to_numpy(float)[idx]
fig, ax = plt.subplots(figsize=(12, 2.6))
ax.bar(np.arange(len(idx)), nchg, color="#cdd5de", width=.9)
for c in cuts:
    ax.axvline(c - .5, color=ORANGE, lw=1.6)
ax.set_xlim(-1, len(idx))
ax.set_xlabel("clause (story B, in order)")
ax.set_ylabel("coded changes")
ax.set_title("Model boundaries (orange) against the human-coded changes (bars)\n"
             f"{HEAD}, K = 20, fit without labels", fontsize=10.5, loc="left")
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "story_B.png"), dpi=200, bbox_inches="tight")


t = sweep[(sweep.rep == HEAD) & (sweep.order == "real")]
per_story = t.pivot_table(index="story", columns="K", values="z")
keep = [k for k in [5, 10, 15, 20, 25, 30] if k in per_story.columns]
print(f"=== {HEAD}: z by story and K (real order) ===")
print(per_story[keep].round(2).to_string())
print("\n=== headline, K = 20, NumChanges ===")
h = conf[(conf.rep == HEAD) & (conf.target == "NumChanges")]
print(h[["story", "null", "obs", "base", "null_mean", "z", "p"]].round(3).to_string(index=False))
print("\nwrote:", sorted(os.listdir(OUT)))

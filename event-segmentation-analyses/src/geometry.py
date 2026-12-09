"""Concept directions, per-dimension selectivity, and what the context window changes."""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

STAGE, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
LABELS = ["Time", "SpaceNew", "ObjectNew", "CharacterNew", "Cause", "Goal"]
STORIES = ["A", "B", "C", "D"]

data = pd.read_csv(os.path.join(STAGE, "zacks_data.txt"), sep="\t")
groups = data["Story"].to_numpy()
W0 = np.load(os.path.join(STAGE, "distilroberta_w0_correct_orig.npz"))["cur"].astype(np.float64)
W3 = np.load(os.path.join(STAGE, "distilroberta_w3_correct_orig.npz"))["cur"].astype(np.float64)

Z = (W3 - W3.mean(0)) / (W3.std(0) + 1e-9)


U, S, Vt = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
var = S ** 2 / (S ** 2).sum()

dirs = {}
for l in LABELS:
    y = data[l].to_numpy()
    d = Z[y == 1].mean(0) - Z[y == 0].mean(0)
    dirs[l] = d / np.linalg.norm(d)

rows = []
for l in LABELS:
    d = dirs[l]
    proj = Vt @ d
    cum = np.cumsum(proj ** 2)
    rows.append(dict(label=l,
                     frac_in_top5=cum[4], frac_in_top10=cum[9], frac_in_top20=cum[19],
                     frac_in_top50=cum[49],
                     var_weighted_alignment=float((proj ** 2 * var).sum() / (var ** 2).sum() ** .5)))
A = pd.DataFrame(rows).set_index("label")
print("=== A. how much of each label's direction sits in the dominant directions of variation ===")
print("(a random direction in 768 dims would put ~0.7% in the top 5, ~1.3% in top 10)")
print((A[["frac_in_top5", "frac_in_top10", "frac_in_top20", "frac_in_top50"]] * 100)
      .round(1).to_string())

ang = pd.DataFrame(index=LABELS, columns=LABELS, dtype=float)
for a in LABELS:
    for b in LABELS:
        ang.loc[a, b] = float(dirs[a] @ dirs[b])
print("\n=== angles between label directions (cosine) ===")
print(ang.round(2).to_string())


def loso_auc(X, y):
    out = np.empty(len(y))
    for tr, te in LeaveOneGroupOut().split(X, y, groups):
        m = Pipeline([("s", StandardScaler()),
                      ("c", LogisticRegression(class_weight="balanced", max_iter=4000))])
        m.fit(X[tr], y[tr])
        out[te] = m.predict_proba(X[te])[:, 1]
    return roc_auc_score(y, out)


rows = []
for l in LABELS:
    y = data[l].to_numpy()
    full = loso_auc(Z, y)
    order = np.argsort(-np.abs(dirs[l]))
    r = dict(label=l, all_768=full)
    for k in [1, 5, 20, 100]:
        r[f"top{k}"] = loso_auc(Z[:, order[:k]], y)
    rows.append(r)
B = pd.DataFrame(rows).set_index("label")
print("\n=== B. AUC using only the top-k dimensions for that label ===")
print(B.round(3).to_string())


D = W3 - W0
Dz = (D - D.mean(0)) / (D.std(0) + 1e-9)
print("\n=== C. the context delta (w=3 minus w=0), probed for each label ===")
rows = []
for l in LABELS:
    y = data[l].to_numpy()
    rows.append(dict(label=l, from_w0=loso_auc((W0 - W0.mean(0)) / (W0.std(0) + 1e-9), y),
                     from_w3=loso_auc(Z, y), from_delta=loso_auc(Dz, y)))
C = pd.DataFrame(rows).set_index("label")
print(C.round(3).to_string())
print(f"\ndelta magnitude: mean ||w3-w0|| / ||w0|| = "
      f"{(np.linalg.norm(D, axis=1) / np.linalg.norm(W0, axis=1)).mean():.3f}")

A.to_csv(os.path.join(OUT, "geometry_concept_directions.csv"))
ang.to_csv(os.path.join(OUT, "geometry_direction_angles.csv"))
B.to_csv(os.path.join(OUT, "geometry_topk_dims.csv"))
C.to_csv(os.path.join(OUT, "geometry_context_delta.csv"))
print("\nwrote 4 csvs")

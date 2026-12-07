"""PCA and kernel choice for the segmentation: how much each one changes the result."""
import os
import sys
import numpy as np
import pandas as pd

from segment import (LABELS, STORIES, load_data, load_reps, zscore, gram,
                     cost_matrix, length_matched_null)

STAGE, OUT = sys.argv[1], sys.argv[2]
data = load_data(STAGE)
REPS_ALL = load_reps(STAGE, data)
groups = data["Story"].to_numpy()
NCHG = data["NumChanges"].to_numpy(float)
os.makedirs(OUT, exist_ok=True)
KS = [10, 15, 20, 25, 30]
NDRAW = 1000
rng = np.random.default_rng(3)


def segment_from_cost(C, kmax):
    n = C.shape[0] - 1
    best = np.full((kmax + 1, n + 1), np.inf)
    arg = np.zeros((kmax + 1, n + 1), dtype=int)
    best[0, 0] = 0.0
    for k in range(1, kmax + 1):
        tot = best[k - 1][:, None] + C
        arg[k] = np.argmin(tot, axis=0)
        best[k] = tot[arg[k], np.arange(n + 1)]
    out = {}
    for K in range(2, kmax + 1):
        if not np.isfinite(best[K, n]):
            continue
        cuts, j = [], n
        for k in range(K, 0, -1):
            i = arg[k, j]
            cuts.append(i)
            j = i
        out[K] = np.array(sorted(c for c in cuts if 0 < c < n), dtype=int)
    return out


def pca(X, d):
    if d is None or d >= X.shape[1]:
        return X
    Xc = X - X.mean(0)
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    return Xc @ Vt[:d].T


def evaluate(cuts, n, tgt):
    if len(cuts) == 0:
        return np.nan, np.nan
    obs = tgt[cuts].mean()
    lens = np.diff(np.r_[0, cuts, n])
    nd = np.array([tgt[np.cumsum(rng.permutation(lens))[:-1]].mean() for _ in range(NDRAW)])
    return (obs - nd.mean()) / (nd.std() + 1e-12), float((nd >= obs).mean())


REPS = {k: v for k, v in REPS_ALL.items() if "w=3 (current" in k or "MiniLM" in k}
rows = []
for rep_name, E in REPS.items():
    for s in STORIES:
        idx = np.flatnonzero(groups == s)
        n = len(idx)
        tgt = NCHG[idx]
        X0 = zscore(E[idx])
        for d in [10, 20, 50, 100, None]:
            Xd = pca(X0, d)
            for kern in ["linear", "cosine", "rbf"]:
                G = gram(Xd, kern)
                C = cost_matrix(G)
                segs = segment_from_cost(C, max(KS))
                for K in KS:
                    if K not in segs:
                        continue
                    z, p = evaluate(segs[K], n, tgt)
                    rows.append(dict(rep=rep_name, story=s, dims=(d or Xd.shape[1]),
                                     kernel=kern, K=K, z=z, p=p))
        print(f"  {rep_name:34s} story {s} done", flush=True)

df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT, "kernel_pca.csv"), index=False)
print("\n=== mean z across stories and K ===")
for rep, g in df.groupby("rep"):
    print(f"\n{rep}")
    print(g.pivot_table(index="dims", columns="kernel", values="z").round(2).to_string())
print("\n=== best cell per rep ===")
for rep, g in df.groupby("rep"):
    m = g.groupby(["dims", "kernel"])["z"].mean()
    print(f"  {rep:34s} best: dims={m.idxmax()[0]} kernel={m.idxmax()[1]}  z={m.max():.2f}"
          f"   (baseline 768/linear: {m.loc[(g.dims.max(), 'linear')]:.2f})")

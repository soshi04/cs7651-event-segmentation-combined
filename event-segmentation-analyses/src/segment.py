"""Event segmentation of model activations.

Fits a strictly left-to-right HMM to each story's clause representations: K states, visited once
in order, Gaussian emissions with shared spherical covariance. The MAP state path is then the
contiguous K-segmentation minimising within-segment scatter, which dynamic programming solves
exactly. Kernelising the scatter generalises this to changes in distribution rather than mean.

Labels are never used to fit anything.
"""
import argparse
import os

import numpy as np
import pandas as pd

LABELS = ["Time", "SpaceNew", "ObjectNew", "CharacterNew", "Cause", "Goal"]
STORIES = ["A", "B", "C", "D"]


def load_data(stage):
    data = pd.read_csv(os.path.join(stage, "zacks_data.txt"), sep="\t")
    data["Text"] = data["Text"].fillna("").astype(str)
    data["clean_text"] = data["Text"].str.strip()
    data["starts_sentence"] = data.groupby("Story")["PuncTBin"].shift(1).fillna(1).astype(int)
    return data


def load_reps(stage, data):
    def one(name, key):
        z = np.load(os.path.join(stage, name))
        assert list(z["clause_ids"]) == list(data["Clause"]), f"order mismatch in {name}"
        return (z[key] if key in z else z["emb"]).astype(np.float64)

    return {
        "DistilRoBERTa w=0": one("distilroberta_w0_correct_orig.npz", "cur"),
        "DistilRoBERTa w=3 (current pool)": one("distilroberta_w3_correct_orig.npz", "cur"),
        "DistilRoBERTa w=3 (whole-seq pool)": one("distilroberta_w3_correct_orig.npz", "full"),
        "MiniLM clause": one("minilm_clause_orig.npz", "emb"),
    }


def zscore(X):
    sd = X.std(0)
    return (X - X.mean(0)) / np.where(sd > 1e-9, sd, 1.0)


def gram(X, kernel="cosine", gamma=None):
    if kernel == "linear":
        return X @ X.T
    if kernel == "cosine":
        Z = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
        return Z @ Z.T
    if kernel == "rbf":
        sq = (X ** 2).sum(1)
        D = np.maximum(sq[:, None] + sq[None, :] - 2 * X @ X.T, 0)
        if gamma is None:
            gamma = 1.0 / (np.median(D[np.triu_indices_from(D, 1)]) + 1e-12)
        return np.exp(-gamma * D)
    raise ValueError(kernel)


def cost_matrix(G):
    """cost[i, j] = within-segment kernel scatter for clauses i .. j-1."""
    n = len(G)
    S = np.zeros((n + 1, n + 1))
    S[1:, 1:] = G.cumsum(0).cumsum(1)
    diag = np.r_[0.0, np.cumsum(np.diag(G))]
    i = np.arange(n + 1)[:, None]
    j = np.arange(n + 1)[None, :]
    m = (j - i).astype(float)
    blk = S[j, j] - S[i, j] - S[j, i] + S[i, i]
    with np.errstate(divide="ignore", invalid="ignore"):
        C = (diag[None, :] - diag[:, None]) - blk / m
    C[m <= 0] = np.inf
    return C


def all_segmentations(X, kmax, kernel="cosine"):
    """One DP pass. Returns {K: boundary positions} for every K up to kmax."""
    C = cost_matrix(gram(X, kernel))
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


def length_matched_null(n, cuts, target, rng, n_draws=1000):
    """Keeps the multiset of segment lengths and shuffles their order."""
    lens = np.diff(np.r_[0, cuts, n])
    return np.array([target[np.cumsum(rng.permutation(lens))[:-1]].mean()
                     for _ in range(n_draws)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("out")
    ap.add_argument("--kmax", type=int, default=40)
    ap.add_argument("--draws", type=int, default=1000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    data = load_data(a.stage)
    reps = load_reps(a.stage, data)
    groups = data["Story"].to_numpy()
    nchg = data["NumChanges"].to_numpy(float)
    rng = np.random.default_rng(0)

    rows = []
    for rep_name, E in reps.items():
        for s in STORIES:
            idx = np.flatnonzero(groups == s)
            n = len(idx)
            tgt = nchg[idx]
            for order, X in [("real", zscore(E[idx])),
                             ("shuffled clauses", zscore(E[idx][rng.permutation(n)]))]:
                for K, cuts in all_segmentations(X, min(a.kmax, n // 3), "linear").items():
                    if len(cuts) == 0:
                        continue
                    obs = tgt[cuts].mean()
                    nulls = length_matched_null(n, cuts, tgt, rng, a.draws)
                    rows.append(dict(rep=rep_name, order=order, story=s, n=n, K=K,
                                     n_bounds=len(cuts), obs=obs, null_mean=nulls.mean(),
                                     z=(obs - nulls.mean()) / (nulls.std() + 1e-12),
                                     p=float((nulls >= obs).mean()), base_rate=tgt.mean()))
            print(f"  {rep_name:36s} story {s} done", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "k_sweep.csv"), index=False)
    print("\nmean z across K and stories, vs a length-matched null")
    print(df.groupby(["rep", "order"])["z"].mean().unstack().round(2).to_string())


if __name__ == "__main__":
    main()

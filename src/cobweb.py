"""COBWEB/CLASSIT incremental concept formation, as an alternative to the ordered segmentation.

Unlike the left-to-right HMM it can reuse a concept later, so recurring situations are
representable. The boundary signal is a concept switch.
"""
import os
import sys
import numpy as np
import pandas as pd

from segment import STORIES, load_data, load_reps, zscore

STAGE, OUT = sys.argv[1], sys.argv[2]
data = load_data(STAGE)
REPS = load_reps(STAGE, data)
groups = data["Story"].to_numpy()
NCHG = data["NumChanges"].to_numpy(float)
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(5)
NDRAW = 2000


class Concept:
    __slots__ = ("n", "s", "ss")

    def __init__(self, d):
        self.n = 0
        self.s = np.zeros(d)
        self.ss = np.zeros(d)

    def add(self, x):
        self.n += 1
        self.s += x
        self.ss += x * x

    def sigma(self, acuity):
        if self.n < 2:
            return np.full_like(self.s, acuity)
        var = self.ss / self.n - (self.s / self.n) ** 2
        return np.sqrt(np.maximum(var, acuity ** 2))


def inv_sigma_sum(c, acuity):
    return (1.0 / c.sigma(acuity)).sum()


def classit(X, acuity):
    """Returns the concept id assigned to each clause, in narrative order."""
    n, d = X.shape
    concepts = []
    assign = np.empty(n, dtype=int)
    for t in range(n):
        x = X[t]
        if not concepts:
            c = Concept(d)
            c.add(x)
            concepts.append(c)
            assign[t] = 0
            continue
        N = sum(c.n for c in concepts)
        best_score, best_k = -np.inf, None

        for k, c in enumerate(concepts):
            tot = 0.0
            for j, cj in enumerate(concepts):
                if j == k:
                    tmp = Concept(d)
                    tmp.n, tmp.s, tmp.ss = cj.n + 1, cj.s + x, cj.ss + x * x
                    tot += (tmp.n / (N + 1)) * inv_sigma_sum(tmp, acuity)
                else:
                    tot += (cj.n / (N + 1)) * inv_sigma_sum(cj, acuity)
            score = tot / len(concepts)
            if score > best_score:
                best_score, best_k = score, k

        tmp = Concept(d)
        tmp.add(x)
        tot = (1 / (N + 1)) * inv_sigma_sum(tmp, acuity)
        for cj in concepts:
            tot += (cj.n / (N + 1)) * inv_sigma_sum(cj, acuity)
        score_new = tot / (len(concepts) + 1)
        if score_new > best_score:
            c = Concept(d)
            c.add(x)
            concepts.append(c)
            assign[t] = len(concepts) - 1
        else:
            concepts[best_k].add(x)
            assign[t] = best_k
    return assign


def pca(X, d):
    Xc = X - X.mean(0)
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    return Xc @ Vt[:d].T


def switches(assign):
    return np.flatnonzero(np.diff(assign) != 0) + 1


def z_and_p(cuts, n, tgt):
    if len(cuts) < 2:
        return np.nan, np.nan
    obs = tgt[cuts].mean()
    lens = np.diff(np.r_[0, cuts, n])
    nd = np.array([tgt[np.cumsum(rng.permutation(lens))[:-1]].mean() for _ in range(NDRAW)])
    return (obs - nd.mean()) / (nd.std() + 1e-12), float((nd >= obs).mean())


E = REPS["DistilRoBERTa w=3 (current pool)"]
rows = []
for s in STORIES:
    idx = np.flatnonzero(groups == s)
    n = len(idx)
    tgt = NCHG[idx]
    X = pca(zscore(E[idx]), 10)
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    X = X / X.std(0)
    for acuity in [0.11,0.12,0.13,0.14,0.15,0.16,0.17,0.18,0.19]:
        a = classit(X, acuity)
        cuts = switches(a)
        z, p = z_and_p(cuts, n, tgt)
        n_rev = int(sum(1 for i, c in enumerate(cuts)
                        if a[c] in set(a[:c]) and a[c] != a[c - 1]))
        rows.append(dict(story=s, acuity=acuity, n_concepts=len(set(a)),
                         n_switches=len(cuts), revisits=n_rev, z=z, p=p))
    print(f"  story {s} done", flush=True)

df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT, "cobweb.csv"), index=False)
print("\n=== CLASSIT concept switches vs annotated changes ===")
print(df.pivot_table(index="acuity", columns="story", values="z").round(2).to_string())
print("\n=== concepts / switches / revisits (story B) ===")
print(df[df.story == "B"][["acuity", "n_concepts", "n_switches", "revisits", "z", "p"]]
      .round(3).to_string(index=False))
print("\n=== mean z by acuity, and comparison with the HMM ===")
print(df.groupby("acuity")[["z", "n_switches", "revisits"]].mean().round(2).to_string())
print("\nHMM at K=20 (cosine, same representation) mean z was 3.00")

"""Does the boundary effect survive controlling for sentence structure and clause length?"""
import os
import sys
import numpy as np
import pandas as pd

STAGE, OUT = sys.argv[1], sys.argv[2]
from segment import all_segmentations, zscore, load_data, load_reps, LABELS, STORIES

data = load_data(STAGE)
REPS = load_reps(STAGE, data)
groups = data["Story"].to_numpy()

os.makedirs(OUT, exist_ok=True)
K_FIXED = 20
NDRAW = 5000
rng = np.random.default_rng(1)

data["starts_sentence"] = data.groupby("Story")["PuncTBin"].shift(1).fillna(1).astype(int)
TARGETS = LABELS + ["NumChanges", "starts_sentence", "NumSyll"]

rows = []
for rep_name, E in REPS.items():
    for s in STORIES:
        idx = np.flatnonzero(groups == s)
        n = len(idx)
        X = zscore(E[idx])
        cuts = all_segmentations(X, K_FIXED)[K_FIXED]
        if len(cuts) == 0:
            continue
        ss = data["starts_sentence"].to_numpy()[idx]
        n_ss = int(ss[cuts].sum())


        lens = np.diff(np.r_[0, cuts, n])
        plain = np.array([np.cumsum(rng.permutation(lens))[:-1] for _ in range(NDRAW)])
        pool_ss = np.flatnonzero(ss == 1)
        pool_ns = np.flatnonzero(ss == 0)
        strat = []
        for _ in range(NDRAW):
            a = rng.choice(pool_ss, min(n_ss, len(pool_ss)), replace=False)
            b = rng.choice(pool_ns, len(cuts) - len(a), replace=False) if len(cuts) > len(a) else []
            strat.append(np.sort(np.r_[a, b].astype(int)))

        for t in TARGETS:
            v = data[t].to_numpy(float)[idx]
            obs = v[cuts].mean()
            for null_name, draws in [("plain", plain), ("stratified", strat)]:
                nd = np.array([v[d].mean() for d in draws])
                rows.append(dict(rep=rep_name, story=s, target=t, K=K_FIXED,
                                 obs=obs, base=v.mean(), null_mean=nd.mean(),
                                 z=(obs - nd.mean()) / (nd.std() + 1e-12),
                                 p=float((nd >= obs).mean()), null=null_name))
        print(f"  {rep_name:36s} story {s}  ({n_ss}/{len(cuts)} boundaries at sentence starts)",
              flush=True)

df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT, "segment_controls.csv"), index=False)

print("\n=== mean z across the four stories, K = 20 ===")
for null_name in ["plain", "stratified"]:
    print(f"\n--- null: {null_name} ---")
    piv = df[df.null == null_name].pivot_table(index="rep", columns="target", values="z")
    print(piv[TARGETS].round(2).to_string())

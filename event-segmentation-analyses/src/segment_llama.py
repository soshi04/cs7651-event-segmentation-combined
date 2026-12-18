"""Unsupervised segmentation of Llama-3.1-8B hidden states, at every extracted layer.

Reads llama31_8b_hidden_and_shifts.npz from pace_llama31_extract.py: h_end and h_mean,
shape (757, len(probe_layers), 4096), float16, at layers [0,3,6,9,12,16,20,24,28,30,32].

No GPU needed. Labels are never used to fit anything.
"""
import argparse
import os

import numpy as np
import pandas as pd

from segment import STORIES, all_segmentations, length_matched_null, zscore


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", help="directory holding zacks_data.txt")
    ap.add_argument("npz", help="path to llama31_8b_hidden_and_shifts.npz")
    ap.add_argument("out")
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--kmax", type=int, default=40)
    ap.add_argument("--draws", type=int, default=2000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    data = pd.read_csv(os.path.join(a.stage, "zacks_data.txt"), sep="\t")
    groups = data["Story"].to_numpy()
    nchg = data["NumChanges"].to_numpy(float)
    rng = np.random.default_rng(0)

    with np.load(a.npz, allow_pickle=False) as z:
        layers = z["probe_layers"].tolist()
        reps = {"h_end": z["h_end"].astype(np.float32),
                "h_mean": z["h_mean"].astype(np.float32)}
    assert next(iter(reps.values())).shape[0] == len(data), "clause count mismatch"
    print(f"layers: {layers}")

    rows = []
    for variant, H in reps.items():
        for pi, layer in enumerate(layers):
            E = H[:, pi, :]
            for s in STORIES:
                idx = np.flatnonzero(groups == s)
                n = len(idx)
                tgt = nchg[idx]
                for order in ("real", "shuffled"):
                    X = zscore(E[idx])
                    if order == "shuffled":
                        X = X[rng.permutation(n)]
                    segs = all_segmentations(X, min(a.kmax, n // 3), "cosine")
                    for K, cuts in segs.items():
                        if len(cuts) == 0:
                            continue
                        obs = tgt[cuts].mean()
                        nulls = length_matched_null(n, cuts, tgt, rng, a.draws)
                        rows.append(dict(variant=variant, layer=layer, story=s, order=order,
                                         K=K, n=n, obs=obs, null_mean=nulls.mean(),
                                         z=(obs - nulls.mean()) / (nulls.std() + 1e-12),
                                         p=float((nulls >= obs).mean())))
            print(f"  {variant} layer {layer:2d} done", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "segment_llama_layers.csv"), index=False)

    real = df[df.order == "real"]
    print("\nmean z by layer (real order, averaged over stories and K)")
    print(real.pivot_table(index="layer", columns="variant", values="z").round(2).to_string())
    print("\nshuffled control")
    print(df[df.order == "shuffled"].pivot_table(index="layer", columns="variant",
                                                 values="z").round(2).to_string())
    at_k = real[real.K == a.k]
    if len(at_k):
        print(f"\nat K = {a.k}, mean z by layer and story (h_mean)")
        print(at_k[at_k.variant == "h_mean"]
              .pivot_table(index="layer", columns="story", values="z").round(2).to_string())
    best = real.groupby(["variant", "layer"])["z"].mean().idxmax()
    print(f"\nbest: {best[0]} layer {best[1]}  "
          f"(DistilRoBERTa final layer was 3.00 at K=20)")


if __name__ == "__main__":
    main()

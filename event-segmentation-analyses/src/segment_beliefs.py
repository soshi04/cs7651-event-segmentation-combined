"""Segmentation of Llama-3.1-8B-Instruct's stated situation model.

Each clause becomes a 6-dim vector of the model's log-odds from the zero-shot run. Tests
whether that trajectory is blockier than the same clauses shuffled, which labels are
elevated at the breaks, and whether the breaks line up with DistilRoBERTa's.

Needs llama31_8b_instruct_zeroshot.csv. Writes the boundaries boundary_surprisal.py reads.

    python segment_beliefs.py <data_dir> <out_dir>
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from segment import (LABELS, STORIES, all_segmentations, cost_matrix, gram,  # noqa: E402
                     load_data, zscore)

K = 20
N_DRAWS = 1000
CTX_MODES = ["w0", "w3", "full"]


def objective(X, cuts, kernel="cosine"):
    C = cost_matrix(gram(X, kernel))
    edges = np.r_[0, cuts, len(X)]
    return float(sum(C[a, b] for a, b in zip(edges[:-1], edges[1:])))


def belief_matrix(zs, data, ctx_mode):
    """(n_clauses, 6) log-odds in the canonical clause order."""
    w = zs[zs.ctx_mode == ctx_mode].pivot(index="clause", columns="label", values="log_odds")
    w = w.reindex(index=data["Clause"], columns=LABELS)
    assert not w.isna().any().any(), f"missing cells for {ctx_mode}"
    return w.to_numpy(float)


def cuts_for(X, k):
    return all_segmentations(zscore(X), min(k, len(X) // 3), "cosine")[min(k, len(X) // 3)]


def blockiness(X, k, rng, n_draws=200):
    """Objective for the real order vs the same vectors in shuffled order."""
    Z = zscore(X)
    real = objective(Z, cuts_for(X, k))
    null = []
    for _ in range(n_draws):
        Y = Z[rng.permutation(len(Z))]
        null.append(objective(Y, all_segmentations(Y, min(k, len(Y) // 3), "cosine")[min(k, len(Y) // 3)]))
    null = np.array(null)
    return real, null.mean(), (real - null.mean()) / (null.std() + 1e-12)


def match_rate(a, b, tol=1):
    """Fraction of cuts in `a` within `tol` clauses of some cut in `b`."""
    if len(a) == 0 or len(b) == 0:
        return np.nan
    return float(np.mean([np.min(np.abs(b - c)) <= tol for c in a]))


def main():
    stage, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(0)

    data = load_data(stage)
    zs = pd.read_csv(os.path.join(stage, "llama31_8b_instruct_zeroshot.csv"))
    act = np.load(os.path.join(stage, "distilroberta_w3_correct_orig.npz"))
    assert list(act["clause_ids"]) == list(data["Clause"]), "activation order mismatch"
    act = act["cur"].astype(np.float64)

    beliefs = {m: belief_matrix(zs, data, m) for m in CTX_MODES}

    block_rows, align_rows, agree_rows = [], [], []
    for m in CTX_MODES:
        for story in STORIES:
            ix = np.where(data["Story"].to_numpy() == story)[0]
            n = len(ix)
            k = min(K, n // 3)
            Xb = beliefs[m][ix]
            cuts_b = cuts_for(Xb, K)

            real, nmean, z = blockiness(Xb, K, rng)
            block_rows.append({"ctx_mode": m, "story": story, "n": n, "K": k,
                               "obj_real": real, "obj_shuffled_mean": nmean, "z": z})

            lens = np.diff(np.r_[0, cuts_b, n])
            for lab in LABELS + ["NumChanges", "starts_sentence"]:
                tgt = data[lab].to_numpy(float)[ix]
                obs = tgt[cuts_b].mean()
                null = np.array([tgt[np.cumsum(rng.permutation(lens))[:-1]].mean()
                                 for _ in range(N_DRAWS)])
                align_rows.append({
                    "ctx_mode": m, "story": story, "label": lab, "K": k,
                    "obs": obs, "null_mean": null.mean(),
                    "z": (obs - null.mean()) / (null.std() + 1e-12),
                    "p": float((null >= obs).mean()), "base_rate": tgt.mean()})

            cuts_a = cuts_for(act[ix], K)
            obs_m = match_rate(cuts_b, cuts_a)
            null_m = []
            for _ in range(N_DRAWS):
                fake = np.cumsum(rng.permutation(lens))[:-1]
                null_m.append(match_rate(fake, cuts_a))
            null_m = np.array(null_m)
            agree_rows.append({
                "ctx_mode": m, "story": story, "K": k,
                "n_cuts_belief": len(cuts_b), "n_cuts_activation": len(cuts_a),
                "match_rate": obs_m, "null_mean": null_m.mean(),
                "z": (obs_m - null_m.mean()) / (null_m.std() + 1e-12),
                "p": float((null_m >= obs_m).mean())})

    pd.DataFrame(block_rows).to_csv(os.path.join(out, "belief_blockiness.csv"), index=False)
    pd.DataFrame(align_rows).to_csv(os.path.join(out, "belief_label_alignment.csv"), index=False)
    pd.DataFrame(agree_rows).to_csv(os.path.join(out, "belief_activation_agreement.csv"), index=False)

    # boundary_surprisal.py reads these.
    cut_rows = []
    for story in STORIES:
        ix = np.where(data["Story"].to_numpy() == story)[0]
        for src, X in [("activation_w3", act[ix])] + [(f"belief_{m}", beliefs[m][ix]) for m in CTX_MODES]:
            for c in cuts_for(X, K):
                cut_rows.append({"source": src, "story": story, "cut": int(c),
                                 "clause": data["Clause"].to_numpy()[ix][c]})
    pd.DataFrame(cut_rows).to_csv(os.path.join(out, "boundary_positions.csv"), index=False)

    bl = pd.DataFrame(block_rows)
    print("block structure (negative z = tighter segments than shuffled order):")
    print(bl.pivot_table(index="ctx_mode", columns="story", values="z").round(2).to_string())
    print("\nlabel alignment, mean z across stories:")
    print(pd.DataFrame(align_rows).pivot_table(index="ctx_mode", columns="label",
                                               values="z").round(2).to_string())
    print("\nbelief vs activation boundary agreement:")
    print(pd.DataFrame(agree_rows).pivot_table(index="ctx_mode", columns="story",
                                               values=["match_rate", "z"]).round(2).to_string())


if __name__ == "__main__":
    main()

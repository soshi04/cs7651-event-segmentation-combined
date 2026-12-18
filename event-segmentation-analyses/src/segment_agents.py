"""Blockiness of the GPT-4o-mini agent predictions, against human gold.

test1 is stateless, test2 carries per-dimension state across the story. Predictions are
binary, so segments are scored by Euclidean scatter; about 30% of rows are all-zero and
have no cosine direction. The null reshuffles clause order, preserving each system's mix
of patterns.

    python segment_agents.py <courseproject_results_dir> <out_dir>
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from segment import all_segmentations, cost_matrix, gram  # noqa: E402

LABELS = ["Time", "SpaceNew", "ObjectNew", "CharacterNew", "Cause", "Goal"]
STORIES = ["A", "B", "C", "D"]
K = 20
N_DRAWS = 300


def objective(X, cuts):
    C = cost_matrix(gram(X, "linear"))
    edges = np.r_[0, cuts, len(X)]
    return float(sum(C[a, b] for a, b in zip(edges[:-1], edges[1:])))


def cuts_for(X, k):
    kk = min(k, len(X) // 3)
    return all_segmentations(X, kk, "linear")[kk], kk


def blockiness(X, rng):
    real_cuts, kk = cuts_for(X, K)
    real = objective(X, real_cuts)
    null = np.array([objective(Y, cuts_for(Y, K)[0])
                     for Y in (X[rng.permutation(len(X))] for _ in range(N_DRAWS))])
    return real, float(null.mean()), float((real - null.mean()) / (null.std() + 1e-12)), kk


def main():
    src, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(0)

    d1 = json.load(open(os.path.join(src, "test1_gpt-4o-mini_ABCD.json")))
    d2 = json.load(open(os.path.join(src, "test2_gpt-4o-mini_ABCD.json")))
    assert [r["clause_id"] for r in d1] == [r["clause_id"] for r in d2]
    story = np.array([r["story"] for r in d1])

    systems = {
        "gold": np.array([[r["gold"][k] for k in LABELS] for r in d1], float),
        "test1_stateless": np.array([[r["pred"][k] for k in LABELS] for r in d1], float),
        "test2_memory": np.array([[r["pred"][k] for k in LABELS] for r in d2], float),
    }
    gold = systems["gold"]

    rows = []
    for name, P in systems.items():
        for s in STORIES:
            ix = story == s
            real, nmean, z, kk = blockiness(P[ix], rng)
            rows.append({"system": name, "story": s, "n": int(ix.sum()), "K": kk,
                         "obj_real": real, "obj_shuffled_mean": nmean, "z": z,
                         "elementwise_acc": float((P[ix] == gold[ix]).mean()),
                         "pred_rate": float(P[ix].mean()),
                         "distinct_patterns": len(set(map(tuple, P[ix])))})
    df = pd.DataFrame(rows)
    df.round(4).to_csv(os.path.join(out, "agent_blockiness.csv"), index=False)

    print("blockiness z (more negative = blockier than the same predictions shuffled):")
    print(df.pivot_table(index="system", columns="story", values="z").round(2).to_string())
    print("\nmean z:", df.groupby("system").z.mean().round(2).to_dict())
    print("\nelementwise accuracy against gold:")
    print(df.pivot_table(index="system", columns="story",
                         values="elementwise_acc").round(3).to_string())
    print("\npositive-prediction rate and distinct patterns per story:")
    print(df.pivot_table(index="system", columns="story",
                         values=["pred_rate", "distinct_patterns"]).round(3).to_string())


if __name__ == "__main__":
    main()

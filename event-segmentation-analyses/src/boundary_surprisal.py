"""Event boundaries against Llama's prediction error.

Event Segmentation Theory puts boundaries where the situation model stops predicting well.
Tests per-clause surprisal, entropy and contextual information gain at boundary clauses
against a null that keeps the segment lengths and reshuffles their order. Boundaries come
from activations, from the stated beliefs, and from human annotation. Each measure is also
tested after residualising on starts_sentence.

Needs llama31_8b_clause_signals.csv, and boundary_positions.csv from segment_beliefs.py.

    python boundary_surprisal.py <data_dir> <out_dir>
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from segment import STORIES, load_data  # noqa: E402

N_DRAWS = 2000

MEASURES = [
    "llama_ctx_nats_per_word",
    "llama_ctx_first_tok_surp",
    "llama_ctx_max_tok_surp",
    "llama_ctx_entropy_mean",
    "llama_context_gain",
    "llama_entropy_reduction",
    "sem_cont_dist_mean",
]


def residualise(y, x):
    """Remove the part of y linearly predictable from x, keeping y's mean."""
    ok = np.isfinite(y) & np.isfinite(x)
    if ok.sum() < 3 or np.std(x[ok]) < 1e-12:
        return y
    b = np.polyfit(x[ok], y[ok], 1)
    return y - (b[0] * x + b[1]) + np.nanmean(y[ok])


def test_at(cuts, n, tgt, rng, offset=0):
    """Mean of tgt at boundary clauses vs boundaries with the same segment lengths reshuffled.

    offset=0 scores the first clause of each new segment, offset=-1 the last clause of the
    one before it, since prediction error could spike either side of a boundary.
    """
    # Position 0 starts every story, so it carries no information.
    cuts = np.asarray(sorted(c for c in set(int(x) for x in cuts) if 0 < c < n), dtype=int)
    if len(cuts) == 0:
        return None
    at = np.clip(cuts + offset, 0, n - 1)
    if not np.isfinite(tgt[at]).any():
        return None
    obs = np.nanmean(tgt[at])
    lens = np.diff(np.r_[0, cuts, n])
    null = np.array([np.nanmean(tgt[np.clip(np.cumsum(rng.permutation(lens))[:-1] + offset,
                                            0, n - 1)])
                     for _ in range(N_DRAWS)])
    sd = np.nanstd(null)
    hi, lo = float(np.mean(null >= obs)), float(np.mean(null <= obs))
    return {"obs": obs, "null_mean": float(np.nanmean(null)),
            "z": float((obs - np.nanmean(null)) / (sd + 1e-12)),
            "p": hi, "p_two": min(1.0, 2 * min(hi, lo)),
            "n_cuts": len(cuts), "null_sd": float(sd)}


def bh_fdr(p):
    """Benjamini-Hochberg adjusted p-values."""
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    adj[o] = np.minimum.accumulate((p[o] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    return np.minimum(adj, 1.0)


def main():
    stage, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(0)

    data = load_data(stage)
    sig = pd.read_csv(os.path.join(stage, "llama31_8b_clause_signals.csv"))
    assert list(sig["clause"]) == list(data["Clause"]), "signal order mismatch"
    pos = pd.read_csv(os.path.join(out, "boundary_positions.csv"))

    rows = []
    for story in STORIES:
        ix = np.where(data["Story"].to_numpy() == story)[0]
        n = len(ix)
        starts = data["starts_sentence"].to_numpy(float)[ix]

        sources = {s: g["cut"].to_numpy(int)
                   for s, g in pos[pos.story == story].groupby("source")}
        sources["human_NumChanges"] = np.where(
            data["NumChanges"].to_numpy()[ix] > 0)[0]

        for measure in MEASURES:
            raw = sig[measure].to_numpy(float)[ix]
            for adj, tgt in [("raw", raw), ("minus_sentence_start", residualise(raw, starts))]:
                for src, cuts in sources.items():
                    for offset in (0, -1):
                        r = test_at(cuts, n, tgt, rng, offset)
                        if r is None:
                            continue
                        rows.append({"story": story, "measure": measure, "adjust": adj,
                                     "source": src, "offset": offset, **r,
                                     "story_mean": float(np.nanmean(tgt)),
                                     "story_sd": float(np.nanstd(tgt))})

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "boundary_surprisal.csv"), index=False)

    # Stouffer across the four stories.
    agg = (df.groupby(["adjust", "offset", "source", "measure"])
             .agg(mean_z=("z", "mean"), n_stories=("z", "size"),
                  n_stories_p05=("p", lambda s: int((s < 0.05).sum())),
                  mean_obs=("obs", "mean"), mean_null=("null_mean", "mean"),
                  mean_null_sd=("null_sd", "mean"), mean_story_sd=("story_sd", "mean"))
             .reset_index())
    agg["combined_z"] = agg["mean_z"] * np.sqrt(agg["n_stories"])
    agg["detectable_effect_sd"] = 1.96 * agg["mean_null_sd"] / agg["mean_story_sd"]
    agg["effect_sd"] = (agg["mean_obs"] - agg["mean_null"]) / agg["mean_story_sd"]
    from math import erfc, sqrt as _sqrt
    agg["p_combined"] = [erfc(abs(z) / _sqrt(2)) for z in agg["combined_z"]]
    agg["p_fdr"] = bh_fdr(agg["p_combined"])
    agg = agg.sort_values("p_combined")
    agg.round(4).to_csv(os.path.join(out, "boundary_surprisal_summary.csv"), index=False)

    # Rules out gain simply rising with position while real boundaries sit early.
    conf = []
    for story in STORIES:
        ix = np.where(data["Story"].to_numpy() == story)[0]
        n = len(ix)
        g = sig["llama_context_gain"].to_numpy(float)[ix]
        conf_row = {"story": story,
                    "r_gain_vs_position": float(np.corrcoef(g, np.arange(n))[0, 1])}
        for src, cuts in [("activation_w3",
                           pos[(pos.source == "activation_w3") & (pos.story == story)]["cut"].to_numpy(int)),
                          ("human_NumChanges", np.where(data["NumChanges"].to_numpy()[ix] > 0)[0])]:
            cuts = np.array(sorted(c for c in set(int(x) for x in cuts) if 0 < c < n))
            lens = np.diff(np.r_[0, cuts, n])
            null = [np.mean(np.cumsum(rng.permutation(lens))[:-1]) / n for _ in range(N_DRAWS)]
            conf_row[f"{src}_mean_pos"] = float(cuts.mean() / n)
            conf_row[f"{src}_null_pos"] = float(np.mean(null))
            conf_row[f"{src}_pos_z"] = float((cuts.mean() / n - np.mean(null)) / (np.std(null) + 1e-12))
        conf.append(conf_row)
    pd.DataFrame(conf).round(4).to_csv(os.path.join(out, "boundary_position_confound.csv"),
                                       index=False)

    main_rows = agg[(agg.adjust == "raw") & (agg.offset == 0)]
    print("\ncombined z across the four stories (|z| > 1.96 would be significant):")
    print(main_rows.pivot_table(index="source", columns="measure",
                                values="combined_z").round(2).to_string())
    print("\nsame, boundary-preceding clause (offset -1):")
    print(agg[(agg.adjust == "raw") & (agg.offset == -1)]
          .pivot_table(index="source", columns="measure", values="combined_z")
          .round(2).to_string())
    print("\nsame, after removing the sentence-start effect:")
    print(agg[(agg.adjust == "minus_sentence_start") & (agg.offset == 0)]
          .pivot_table(index="source", columns="measure", values="combined_z")
          .round(2).to_string())
    print(f"\nlargest |combined z| anywhere in {len(agg)} tests: "
          f"{agg.combined_z.abs().max():.2f}")
    print("detectable effect, in story SDs (median across tests): "
          f"{agg.detectable_effect_sd.median():.2f}")
    keep = agg[agg.p_fdr < 0.10]
    print(f"\n{len(keep)} of {len(agg)} tests survive FDR < 0.10:")
    if len(keep):
        print(keep[["source", "measure", "offset", "adjust", "combined_z",
                    "effect_sd", "p_fdr"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()

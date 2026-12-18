"""Analysis of a steering run, in log-odds.

The six readouts sit at very different baselines (Cause 0.44, Goal 0.07) and a sigmoid is
steepest near 0.5, so comparing them in probability space reports baseline position as
selectivity. Log-odds avoids that.

    python steer_analysis.py <steer_out_dir>
"""
import os
import sys

import numpy as np
import pandas as pd

LABELS = ["Time", "SpaceNew", "ObjectNew", "CharacterNew", "Cause", "Goal"]
KEY = ["positions", "story", "clause", "label"]


def logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def main():
    out = sys.argv[1]
    raw = pd.read_csv(os.path.join(out, "steer_raw.csv"))
    if "positions" not in raw.columns:
        raw["positions"] = "all"
    raw["lo"] = logit(raw["p_yes"].to_numpy())

    base = raw[raw.direction == "none"]
    base_tab = (base.groupby(["positions", "label"])
                    .agg(baseline_p_yes=("p_yes", "mean"), label_rate=("actual", "mean"))
                    .reset_index())
    base_tab.round(4).to_csv(os.path.join(out, "steer_baselines.csv"), index=False)

    bl = base.set_index(KEY)["lo"]
    assert bl.index.is_unique, "duplicate baseline rows"
    eff = raw[raw.direction != "none"].copy()
    eff["dlo"] = eff["lo"].to_numpy() - bl.reindex(pd.MultiIndex.from_frame(eff[KEY])).to_numpy()
    assert eff["dlo"].notna().all(), "steered rows with no matching baseline"

    summ = (eff.groupby(["positions", "direction", "alpha", "label"])["dlo"]
               .agg(mean_dlo="mean", sd="std", n="size").reset_index())
    summ["se"] = summ["sd"] / np.sqrt(summ["n"])
    summ["ci_lo"] = summ["mean_dlo"] - 1.96 * summ["se"]
    summ["ci_hi"] = summ["mean_dlo"] + 1.96 * summ["se"]
    summ.round(5).to_csv(os.path.join(out, "steer_logodds_summary.csv"), index=False)

    rows = []
    for (pos, d, al), g in summ.groupby(["positions", "direction", "alpha"]):
        v = g.set_index("label")["mean_dlo"]
        scale = v.abs().mean()
        own = v.get(d, np.nan)
        rows.append({"positions": pos, "direction": d, "alpha": al,
                     "own_label_dlo": own,
                     "mean_abs_dlo": scale,
                     "selectivity": abs(own) / scale if scale > 0 else np.nan,
                     "largest_label": v.abs().idxmax(),
                     "largest_dlo": v[v.abs().idxmax()],
                     "uniformity": v.abs().min() / v.abs().max()})
    sel = pd.DataFrame(rows)
    sel.round(4).to_csv(os.path.join(out, "steer_selectivity.csv"), index=False)

    print("unsteered baselines:")
    print(base_tab.round(3).to_string(index=False))
    for pos in sorted(summ.positions.unique()):
        print(f"\nmean log-odds shift, positions={pos}:")
        print(summ[summ.positions == pos]
              .pivot_table(index=["direction", "alpha"], columns="label", values="mean_dlo")
              .round(3).to_string())
    print("\nselectivity (|own label| / mean |all labels|; 1.0 means no preference), "
          "and uniformity (1.0 means every label moved the same):")
    print(sel[sel.direction.isin(LABELS)]
          .pivot_table(index=["positions", "direction"], columns="alpha",
                       values="selectivity").round(2).to_string())
    print("\nwhich label each direction moved most:")
    print(sel.pivot_table(index=["positions", "direction"], columns="alpha",
                          values="largest_label", aggfunc="first").to_string())
    print("\nuniformity by direction:")
    print(sel.pivot_table(index=["positions", "direction"], columns="alpha",
                          values="uniformity").round(2).to_string())


if __name__ == "__main__":
    main()

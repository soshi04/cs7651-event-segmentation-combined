"""Re-score every model on mean per-story AP, bootstrapping that same quantity."""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score as AP

STAGE, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
LABELS = ["Time", "SpaceNew", "ObjectNew", "CharacterNew", "Cause", "Goal"]
STORIES = ["A", "B", "C", "D"]

oof = pd.read_csv(os.path.join(STAGE, "oof_predictions.csv"))
extra = os.path.join(OUT, "structural_oof_predictions.csv")
if os.path.exists(extra):
    oof = pd.concat([oof, pd.read_csv(extra)], ignore_index=True)

W = {(m, l): g.sort_values("Clause") for (m, l), g in oof.groupby(["model", "label"])}
ref0 = W[("TF-IDF", "Time")]
story = ref0["Story"].to_numpy()
rng = np.random.default_rng(7)
POS = {s: np.flatnonzero(story == s) for s in STORIES}
BOOT = [np.concatenate([rng.choice(POS[s], len(POS[s]), replace=True) for s in STORIES])
        for _ in range(1000)]


def per_story(y, p):
    out = {}
    for s in STORIES:
        m = story == s
        out[s] = AP(y[m], p[m]) if 0 < y[m].sum() < m.sum() else np.nan
    return out


def boot_gain(y, pa, pb):
    d = []
    for i in BOOT:
        gi, yi = story[i], y[i]
        va, vb = [], []
        for s in STORIES:
            m = gi == s
            if 0 < yi[m].sum() < m.sum():
                va.append(AP(yi[m], pa[i][m]))
                vb.append(AP(yi[m], pb[i][m]))
        if va:
            d.append(np.mean(va) - np.mean(vb))
    return np.nanpercentile(d, [2.5, 97.5])


KEY = ["TF-IDF", "TF-IDF + sentence start", "MiniLM (clause only)", "3A compare (w=3)",
       "3A compare (nested w)", "3B joint (w=0)", "3B joint (w=3)", "3B joint (nested w)",
       "3C fine-tuned (w=3)", "Structural only", "3B joint (w=0) + structural",
       "3B joint (w=3) + structural"]
MODELS = [m for m in oof["model"].unique()]

rows = []
for lab in LABELS:
    base = W[("TF-IDF", lab)]
    y = base["actual"].to_numpy(float)
    pb = base["prob"].to_numpy(float)
    bps = per_story(y, pb)
    for mod in MODELS:
        g = W.get((mod, lab))
        if g is None:
            continue
        pa = g["prob"].to_numpy(float)
        ps = per_story(y, pa)
        r = dict(model=mod, label=lab,
                 mean_per_story=np.nanmean(list(ps.values())),
                 **{f"AP_{s}": ps[s] for s in STORIES},
                 pooled_raw=AP(y, pa),
                 gain_per_story=np.nanmean(list(ps.values())) - np.nanmean(list(bps.values())),
                 gain_pooled_raw=AP(y, pa) - AP(y, pb),
                 stories_improved=int(sum(ps[s] > bps[s] for s in STORIES if not np.isnan(ps[s]))))
        if mod in KEY and mod != "TF-IDF":
            lo, hi = boot_gain(y, pa, pb)
            r["CI_low"], r["CI_high"] = lo, hi
            r["excludes_0"] = bool(lo > 0 or hi < 0)
        rows.append(r)

res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT, "per_story_ap_all_models.csv"), index=False)
macro = res.groupby("model")[["mean_per_story", "pooled_raw", "gain_per_story", "gain_pooled_raw"]].mean()
macro.to_csv(os.path.join(OUT, "per_story_ap_macro.csv"))
print("=== macro, mean per-story AP (vs pooled, which mixes four fold-specific score scales) ===")
print(macro.reindex([k for k in KEY if k in macro.index]).round(3).to_string())


PAIRS = [("3B joint (w=3)", "3B joint (w=0)"), ("3B joint (nested w)", "3B joint (w=0)"),
         ("3A compare (w=3)", "3A compare (w=0)"), ("3B joint (w=3, unrelated s0)", "3B joint (w=3)")]
crows = []
for a, b in PAIRS:
    for lab in LABELS:
        ga, gb = W.get((a, lab)), W.get((b, lab))
        if ga is None or gb is None:
            continue
        y = ga["actual"].to_numpy(float)
        pa, pb = ga["prob"].to_numpy(float), gb["prob"].to_numpy(float)
        sa, sb = per_story(y, pa), per_story(y, pb)
        lo, hi = boot_gain(y, pa, pb)
        crows.append(dict(model=a, reference=b, label=lab,
                          gain_per_story=np.nanmean(list(sa.values())) - np.nanmean(list(sb.values())),
                          gain_pooled_raw=AP(y, pa) - AP(y, pb),
                          CI_low=lo, CI_high=hi, excludes_0=bool(lo > 0 or hi < 0),
                          stories_improved=int(sum(sa[s] > sb[s] for s in STORIES if not np.isnan(sa[s])))))
cdf = pd.DataFrame(crows)
cdf.to_csv(os.path.join(OUT, "context_contrasts_per_story.csv"), index=False)
for (a, b), g in cdf.groupby(["model", "reference"], sort=False):
    print(f"\n=== {a} vs {b} ===")
    print(g.set_index("label")[["gain_per_story", "gain_pooled_raw", "CI_low", "CI_high",
                                "excludes_0", "stories_improved"]].round(3).to_string())
    print(f"  macro per-story {g['gain_per_story'].mean():+.3f}   macro pooled {g['gain_pooled_raw'].mean():+.3f}")
print("\nwrote:", sorted(os.listdir(OUT)))

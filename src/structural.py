"""Fit the three structural-feature model rows."""
import os
import re
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

STAGE = sys.argv[1]
OUT = sys.argv[2]
os.makedirs(OUT, exist_ok=True)

LABELS = ["Time", "SpaceNew", "ObjectNew", "CharacterNew", "Cause", "Goal"]
STORIES = ["A", "B", "C", "D"]
C_GRID = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0]
MAIN_CONTEXT = 3


data = pd.read_csv(os.path.join(STAGE, "zacks_data.txt"), sep="\t")
data["Text"] = data["Text"].fillna("").astype(str)
data["clean_text"] = data["Text"].str.strip()
data["starts_sentence"] = data.groupby("Story")["PuncTBin"].shift(1).fillna(1).astype(int)
groups = data["Story"].to_numpy()
assert len(data) == 757


src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "notebook_cells.py")).read().split("# %% ")
cell1 = "\n".join(src[1].splitlines()[1:])
ns = dict(re=re, np=np, pd=pd, data=data, LABELS=LABELS, STORIES=STORIES, groups=groups,
          display=lambda *a, **k: None, Markdown=lambda x: x)
pd.DataFrame.style = property(lambda self: type("S", (), {"format": lambda s, *a, **k: s})())
exec(compile(cell1, "cell1", "exec"), ns)
STRUCT_DF, STRUCT = ns["STRUCT_DF"], ns["STRUCT"]
print(f"STRUCT: {STRUCT.shape}")

JOINT = {w: np.load(os.path.join(STAGE, f"distilroberta_w{w}_correct_orig.npz"))
         for w in (0, MAIN_CONTEXT)}
for w, z in JOINT.items():
    assert list(z["clause_ids"]) == list(data["Clause"]), f"embedding order mismatch at w={w}"
JOINT = {w: z["cur"].astype(np.float64) for w, z in JOINT.items()}


FOLDS = list(LeaveOneGroupOut().split(np.zeros(len(data)), groups=groups))
assert [groups[te][0] for _, te in FOLDS] == STORIES
INNER = []
for (tr, te), s in zip(FOLDS, STORIES):
    inner = list(LeaveOneGroupOut().split(np.zeros(len(tr)), groups=groups[tr]))
    for itr, iva in inner:
        assert s not in set(groups[tr[itr]]) | set(groups[tr[iva]])
    INNER.append(inner)


def dense_model(C):
    return Pipeline([("scale", StandardScaler()),
                     ("clf", LogisticRegression(C=C, class_weight="balanced", max_iter=5000))])


def safe_ap(y, p):
    return average_precision_score(y, p) if 0 < y.sum() < len(y) else np.nan


def run_cv(name, X, store):
    assert len(X) == len(data)
    oof = pd.DataFrame(np.nan, index=data.index, columns=LABELS)
    picks = []
    for label in LABELS:
        y = data[label].to_numpy()
        for k, (tr, te) in enumerate(FOLDS):
            scores = {}
            for C in C_GRID:
                aps = [safe_ap(y[tr[iva]],
                               dense_model(C).fit(X[tr[itr]], y[tr[itr]])
                               .predict_proba(X[tr[iva]])[:, 1])
                       for itr, iva in INNER[k]]
                scores[C] = float(np.nanmean(aps))
            best = max(C_GRID, key=lambda c: scores[c])
            m = dense_model(best).fit(X[tr], y[tr])
            oof.iloc[te, LABELS.index(label)] = m.predict_proba(X[te])[:, 1]
            picks.append(dict(model=name, label=label, held_out=STORIES[k], C=best,
                              inner_AP=scores[best]))
    v = oof.to_numpy()
    assert np.isfinite(v).all() and (v >= 0).all() and (v <= 1).all()
    store[name] = oof
    macro = np.mean([average_precision_score(data[l], oof[l]) for l in LABELS])
    print(f"  {name:36s} pooled macro AP {macro:.3f}")
    return pd.DataFrame(picks)


OOF_NEW, allpicks = {}, []
for name, X in [
    ("Structural only", STRUCT.astype(np.float64)),
    ("3B joint (w=0) + structural", np.hstack([JOINT[0], STRUCT])),
    (f"3B joint (w={MAIN_CONTEXT}) + structural", np.hstack([JOINT[MAIN_CONTEXT], STRUCT])),
]:
    allpicks.append(run_cv(name, X, OOF_NEW))

pd.concat(allpicks).to_csv(os.path.join(OUT, "structural_hyperparameters.csv"), index=False)


ref = pd.read_csv(os.path.join(STAGE, "oof_predictions.csv"))
for m in ref["model"].unique():
    g = ref[ref.model == m]
    w = g.pivot(index="Clause", columns="label", values="prob").reindex(data["Clause"])
    OOF_NEW.setdefault(m, pd.DataFrame(w[LABELS].to_numpy(), index=data.index, columns=LABELS))

long = []
for m in ["Structural only", "3B joint (w=0) + structural", f"3B joint (w={MAIN_CONTEXT}) + structural"]:
    for l in LABELS:
        long.append(pd.DataFrame(dict(model=m, Clause=data["Clause"], Story=data["Story"],
                                      label=l, prob=OOF_NEW[m][l].to_numpy(),
                                      actual=data[l].to_numpy())))
pd.concat(long).to_csv(os.path.join(OUT, "structural_oof_predictions.csv"), index=False)


def per_story(m, l):
    p = OOF_NEW[m][l].to_numpy(float)
    y = data[l].to_numpy()
    return {s: (average_precision_score(y[groups == s], p[groups == s])
                if y[groups == s].sum() else np.nan) for s in STORIES}


def zscore(m, l):
    p = OOF_NEW[m][l].to_numpy(float).copy()
    for s in STORIES:
        k = groups == s
        sd = p[k].std()
        p[k] = (p[k] - p[k].mean()) / (sd if sd > 0 else 1)
    return p


rng = np.random.default_rng(7)
POS = {s: np.flatnonzero(groups == s) for s in STORIES}
BOOT = [np.concatenate([rng.choice(POS[s], len(POS[s]), replace=True) for s in STORIES])
        for _ in range(1000)]


def contrast(new, refm):
    rows = []
    for l in LABELS:
        y = data[l].to_numpy(float)
        a, b = per_story(new, l), per_story(refm, l)
        pa, pb = OOF_NEW[new][l].to_numpy(float), OOF_NEW[refm][l].to_numpy(float)

        d = []
        for i in BOOT:
            gi, yi = groups[i], y[i]
            va, vb = [], []
            for s in STORIES:
                m = gi == s
                if yi[m].sum() == 0 or yi[m].sum() == m.sum():
                    continue
                va.append(average_precision_score(yi[m], pa[i][m]))
                vb.append(average_precision_score(yi[m], pb[i][m]))
            if va:
                d.append(np.mean(va) - np.mean(vb))
        d = np.array(d)
        lo, hi = np.nanpercentile(d, [2.5, 97.5])
        rows.append(dict(label=l,
                         new=np.nanmean(list(a.values())), ref=np.nanmean(list(b.values())),
                         gain=np.nanmean(list(a.values())) - np.nanmean(list(b.values())),
                         CI_low=lo, CI_high=hi, excludes_0=bool(lo > 0 or hi < 0),
                         stories_improved=int(sum(a[s] > b[s] for s in STORIES
                                                  if not np.isnan(a[s])))))
    out = pd.DataFrame(rows).set_index("label")
    out.loc["macro"] = [out["new"].mean(), out["ref"].mean(), out["gain"].mean(),
                        out["CI_low"].mean(), out["CI_high"].mean(), "", ""]
    out.insert(0, "comparison", f"{new} vs {refm}")
    return out


PAIRS = [(f"3B joint (w={MAIN_CONTEXT}) + structural", f"3B joint (w={MAIN_CONTEXT})"),
         ("3B joint (w=0) + structural", "3B joint (w=0)"),
         ("Structural only", "TF-IDF"),
         (f"3B joint (w={MAIN_CONTEXT}) + structural", "3C fine-tuned (w=3)")]
tables = [contrast(a, b) for a, b in PAIRS]
pd.concat(tables).to_csv(os.path.join(OUT, "structural_contrasts.csv"))

for t in tables:
    print("\n" + t["comparison"].iloc[0])
    print(t.drop(columns="comparison").round(3).to_string())


rows = []
for m in sorted(set([p for pr in PAIRS for p in pr])):
    for l in LABELS:
        ps = per_story(m, l)
        rows.append(dict(model=m, label=l, mean_per_story=np.nanmean(list(ps.values())),
                         **{f"AP_{s}": ps[s] for s in STORIES},
                         pooled_raw=average_precision_score(data[l], OOF_NEW[m][l]),
                         pooled_z=average_precision_score(data[l], zscore(m, l))))
tab = pd.DataFrame(rows)
tab.to_csv(os.path.join(OUT, "structural_per_story_ap.csv"), index=False)
print("\n=== macro per-story AP ===")
print(tab.groupby("model")[["mean_per_story", "pooled_raw", "pooled_z"]].mean().round(3).to_string())
print("\nwrote:", sorted(os.listdir(OUT)))

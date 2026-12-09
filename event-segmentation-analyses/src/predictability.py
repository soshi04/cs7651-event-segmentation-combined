"""Predictability regression with OLS, story-clustered and block-bootstrap intervals."""
import os
import sys
import numpy as np
import pandas as pd
from scipy import stats

STAGE, OUT = sys.argv[1], sys.argv[2]
SEMVAR = sys.argv[3] if len(sys.argv) > 3 else "semdist_w1"
os.makedirs(OUT, exist_ok=True)
LABELS = ["Time", "SpaceNew", "ObjectNew", "CharacterNew", "Cause", "Goal"]
STORIES = ["A", "B", "C", "D"]
BLOCK = 20
B = 2000

data = pd.read_csv(os.path.join(STAGE, "zacks_data.txt"), sep="\t")
groups = data["Story"].to_numpy()

clause = np.load(os.path.join(STAGE, "minilm_clause_orig.npz"))
assert list(clause["clause_ids"]) == list(data["Clause"])
E = clause["emb"].astype(np.float64)


def semantic_distance(w):
    ctx = np.load(os.path.join(STAGE, f"minilm_ctx_w{w}_correct_orig.npz"))["emb"].astype(np.float64)
    has = np.linalg.norm(ctx, axis=1) > 1e-8
    a = E / np.linalg.norm(E, axis=1, keepdims=True)
    b = np.where(has[:, None], ctx / np.where(has[:, None], np.linalg.norm(ctx, axis=1, keepdims=True), 1), 0)
    d = np.where(has, 1 - (a * b).sum(1), np.nan)
    return d


data["semdist_w1"] = semantic_distance(1)
data["semdist_w3"] = semantic_distance(3)


def block_boot_idx(valid):
    """moving-block resample within each story, restricted to rows in `valid`"""
    out = []
    for s in STORIES:
        idx = np.flatnonzero((groups == s) & valid)
        if len(idx) == 0:
            continue
        n_blocks = int(np.ceil(len(idx) / BLOCK))
        starts = rng.integers(0, max(1, len(idx) - BLOCK + 1), n_blocks)
        out.append(np.concatenate([idx[st:st + BLOCK] for st in starts])[:len(idx)])
    return np.concatenate(out)


rng = np.random.default_rng(11)
rows = []
targets = ["NumChanges"] + LABELS + ["semdist_w1", "semdist_w3", "NumSyll"]
y_all = data["MeanPredictability"].to_numpy(float)
for t in targets:
    x = data[t].to_numpy(float)
    valid = np.isfinite(x) & np.isfinite(y_all)
    rho = stats.spearmanr(x[valid], y_all[valid]).statistic
    draws = []
    for _ in range(B):
        i = block_boot_idx(valid)
        if len(np.unique(x[i])) < 2:
            continue
        draws.append(stats.spearmanr(x[i], y_all[i]).statistic)
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])

    r = stats.rankdata
    if t != "NumSyll":
        xr, yr, nr = r(x[valid]), r(y_all[valid]), r(data["NumSyll"].to_numpy(float)[valid])
        ex = xr - np.poly1d(np.polyfit(nr, xr, 1))(nr)
        ey = yr - np.poly1d(np.polyfit(nr, yr, 1))(nr)
        partial = np.corrcoef(ex, ey)[0, 1]
    else:
        partial = np.nan
    rows.append(dict(variable=t, n=int(valid.sum()), rho=rho,
                     block_CI_low=lo, block_CI_high=hi,
                     partial_rho_given_length=partial))
corr = pd.DataFrame(rows).set_index("variable")
corr.round(3).to_csv(os.path.join(OUT, "predictability_correlations_blockboot.csv"))
print(f"Spearman rho with MeanPredictability (95% CI = moving-block bootstrap, block = {BLOCK} clauses)")
print(corr.round(3).to_string())


PRED = ["NumChanges", SEMVAR, "NumSyll"]
valid = np.isfinite(data[PRED].to_numpy(float)).all(1) & np.isfinite(y_all)
sub = data.loc[valid]


def design(df):
    X = df[PRED].to_numpy(float)
    X = (X - X.mean(0)) / X.std(0)
    D = pd.get_dummies(df["Story"], drop_first=True).to_numpy(float)
    return np.c_[X, D, np.ones(len(df))]


def fit(df):
    X = design(df)
    y = df["MeanPredictability"].to_numpy(float)
    y = (y - y.mean()) / y.std()
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    return beta, X, resid, y


beta, X, resid, y = fit(sub)
n, k = X.shape
XtXi = np.linalg.pinv(X.T @ X)

se_ols = np.sqrt(np.diag(XtXi * (resid @ resid) / (n - k)))


meat = np.zeros((k, k))
for s in STORIES:
    m = (sub["Story"] == s).to_numpy()
    u = X[m].T @ resid[m]
    meat += np.outer(u, u)
G = len(STORIES)
se_cl = np.sqrt(np.diag(XtXi @ meat @ XtXi) * (G / (G - 1)) * ((n - 1) / (n - k)))


rng = np.random.default_rng(12)
draws = []
for _ in range(B):
    i = block_boot_idx(valid)
    try:
        b, *_ = fit(sub.loc[data.index[i]].reset_index(drop=True))
        draws.append(b[:len(PRED)])
    except np.linalg.LinAlgError:
        continue
draws = np.array(draws)
blo, bhi = np.percentile(draws, [2.5, 97.5], axis=0)

reg = pd.DataFrame({
    "standardized beta": beta[:len(PRED)],
    "OLS CI low": beta[:len(PRED)] - 1.96 * se_ols[:len(PRED)],
    "OLS CI high": beta[:len(PRED)] + 1.96 * se_ols[:len(PRED)],
    "clustered CI low": beta[:len(PRED)] - 1.96 * se_cl[:len(PRED)],
    "clustered CI high": beta[:len(PRED)] + 1.96 * se_cl[:len(PRED)],
    "block boot CI low": blo,
    "block boot CI high": bhi,
}, index=PRED)
reg["OLS width"] = reg["OLS CI high"] - reg["OLS CI low"]
reg["block width"] = reg["block boot CI high"] - reg["block boot CI low"]
reg["survives block boot"] = (np.sign(reg["block boot CI low"]) == np.sign(reg["block boot CI high"]))
reg.round(3).to_csv(os.path.join(OUT, f"predictability_regression_robust_{SEMVAR}.csv"))

r2 = 1 - (resid @ resid) / ((y - y.mean()) @ (y - y.mean()))
print(f"\nRegression of MeanPredictability on {PRED} with story fixed effects, n = {int(valid.sum())}, R2 = {r2:.3f}")
print(reg.round(3).to_string())
print("\nNote: 4 clusters is far too few for cluster-robust inference to be trusted; the "
      "moving-block bootstrap is the estimator to quote.")
print("\nwrote:", sorted(os.listdir(OUT)))

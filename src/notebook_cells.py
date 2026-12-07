# Structural subject features. Paste as new cells at the end of contextaware.ipynb.


# %% CELL 1 - features
from collections import Counter

TOK = re.compile(r"[A-Za-z][A-Za-z']*")
SUBJ_PRON = {"he", "she", "they", "it", "i", "we", "you"}
SKIP = {
    "and", "but", "so", "or", "yet", "then", "also", "still", "again", "just", "only", "now",
    "soon", "there", "here", "as", "while", "when", "until", "because", "since", "if", "though",
    "although", "after", "before", "that", "which", "who", "whom", "whose", "finally", "suddenly",
    "immediately", "slowly", "quickly", "abruptly", "apparently", "evidently", "seemingly",
    "alternately", "sometimes", "meanwhile", "nearly", "almost", "even", "perhaps", "maybe",
}
DET = {
    "the", "a", "an", "his", "her", "their", "its", "my", "our", "your", "this", "that", "these",
    "those", "several", "some", "most", "many", "two", "three", "four", "both", "all", "each",
    "every", "another", "one", "no", "few",
}


def causal_gazetteers(df):
    """Name set per clause, from that clause and earlier ones in the same story only."""
    out = [None] * len(df)
    for _, idx in df.groupby("Story", sort=False).groups.items():
        cap, lower = Counter(), set()
        for i in idx:
            t = df.at[i, "clean_text"]
            for m in TOK.finditer(t):
                w = m.group()
                if w[0].islower():
                    lower.add(w.lower())
                    continue
                before = t[:m.start()].rstrip()
                if m.start() == 0 or (before and before[-1] in '"\'.!?:('):
                    continue
                lw = w.lower()
                cap[lw] += 1
                if lw.endswith("'s"):
                    cap[lw[:-2]] += 1
            out[i] = frozenset({w for w in cap if w not in lower} - SUBJ_PRON)
    return out


def subject_of(text, names):
    """(class, identity) for a clause's subject; class in {name, pronoun, other, none}."""
    toks = TOK.findall(text)
    i = 0
    while i < len(toks) and toks[i].lower() in SKIP:
        i += 1
    if i >= len(toks):
        return "none", ""
    w = toks[i]
    lw = w.lower()
    if lw in SUBJ_PRON:
        return "pronoun", lw
    if lw in names:
        return "name", lw[:-2] if lw.endswith("'s") else lw
    if lw in DET:
        return "other", ""
    if lw.endswith(("ing", "ed")):
        return "none", ""
    if w[0].islower():
        return "none", ""
    return "other", ""


gaz = causal_gazetteers(data)
_subj = [subject_of(data.at[i, "clean_text"], gaz[i]) for i in data.index]
subj_cls = pd.Series([s[0] for s in _subj], index=data.index)
subj_id = pd.Series([s[1] for s in _subj], index=data.index)

prev_cls = subj_cls.groupby(data["Story"]).shift(1)
prev_id = subj_id.groupby(data["Story"]).shift(1)
has_prev = prev_cls.notna()
same_subj = (subj_cls == prev_cls) & (((subj_id == "") & (prev_id == "")) | (subj_id == prev_id))

_first = data["clean_text"].str.lstrip('"\' ').str.extract(r"^([A-Za-z][A-Za-z']*)", expand=False)
_first = _first.fillna("").str.lower()

STRUCT_DF = pd.DataFrame(index=data.index)
STRUCT_DF["starts_sentence"] = data["starts_sentence"].astype(int)
for c in ["name", "pronoun", "other", "none"]:
    STRUCT_DF[f"subj_{c}"] = (subj_cls == c).astype(int)
    STRUCT_DF[f"prev_subj_{c}"] = (prev_cls == c).astype(int)
STRUCT_DF["subj_changed"] = (has_prev & ~same_subj).astype(int)
STRUCT_DF["subj_pron_to_name"] = (has_prev & (prev_cls == "pronoun") & (subj_cls == "name")).astype(int)
STRUCT_DF["subj_name_to_pron"] = (has_prev & (prev_cls == "name") & (subj_cls == "pronoun")).astype(int)
STRUCT_DF["subj_dropped"] = (has_prev & (prev_cls != "none") & (subj_cls == "none")).astype(int)
STRUCT_DF["begins_name"] = pd.Series([int(_first.at[i] in gaz[i]) for i in data.index], index=data.index)

STRUCT = STRUCT_DF.to_numpy(np.float32)
assert STRUCT.shape[0] == len(data)
assert np.isfinite(STRUCT).all()
print(f"STRUCT: {STRUCT.shape[1]} columns x {STRUCT.shape[0]} clauses")
display(STRUCT_DF.mean().rename("rate").to_frame().T.style.format("{:.3f}"))


# %% CELL 2 - verification
display(Markdown("**Subject class distribution**"))
display(subj_cls.value_counts().rename("clauses").to_frame().T)

display(Markdown("**Samples per class**"))
for c in ["name", "pronoun", "other", "none"]:
    print(f"\n[{c}]")
    for t in data.loc[subj_cls == c, "clean_text"].head(5):
        print("   ", t[:90])

display(Markdown("**Overlap with the labels**"))
_diag = pd.DataFrame({
    "P(label=1 | subject changed)": [data.loc[STRUCT_DF.subj_changed == 1, l].mean() for l in LABELS],
    "P(label=1 | subject same)": [data.loc[STRUCT_DF.subj_changed == 0, l].mean() for l in LABELS],
    "base rate": [data[l].mean() for l in LABELS],
    "exact agreement": [(STRUCT_DF.subj_changed == data[l]).mean() for l in LABELS],
}, index=LABELS)
display(_diag.style.format("{:.3f}"))

display(Markdown("**Lift over base rate, per feature**"))
_lift = pd.DataFrame(
    {l: [data.loc[STRUCT_DF[c] == 1, l].mean() / data[l].mean() if STRUCT_DF[c].sum() else np.nan
         for c in STRUCT_DF.columns] for l in LABELS},
    index=STRUCT_DF.columns).assign(rate=STRUCT_DF.mean())
display(_lift.style.format("{:.2f}").background_gradient(cmap=DIV, vmin=0, vmax=2, subset=LABELS))


# %% CELL 3 - model rows
STRUCT_INPUTS = ("Text", "PuncTBin")

run_cv("Structural only", STRUCT, dense_model, C_grid=C_GRID, inputs=STRUCT_INPUTS)
run_cv("3B joint (w=0) + structural", np.hstack([JOINT[0]["cur"], STRUCT]),
       dense_model, C_grid=C_GRID, inputs=STRUCT_INPUTS, context=0)
run_cv(f"3B joint (w={MAIN_CONTEXT}) + structural", np.hstack([JOINT[MAIN_CONTEXT]["cur"], STRUCT]),
       dense_model, C_grid=C_GRID, inputs=STRUCT_INPUTS, context=MAIN_CONTEXT)


# %% CELL 4 - contrast
HEADLINE = (f"3B joint (w={MAIN_CONTEXT}) + structural", f"3B joint (w={MAIN_CONTEXT})")
EXTRA = [("3B joint (w=0) + structural", "3B joint (w=0)"),
         ("Structural only", "TF-IDF")]


def per_story_ap(name, label):
    p = OOF[name][label]
    return {s: (average_precision_score(data.loc[groups == s, label], p[groups == s])
                if data.loc[groups == s, label].sum() else np.nan) for s in STORIES}


_rng = np.random.default_rng(7)
_pos = {s: np.flatnonzero(groups == s) for s in STORIES}
_BOOT = [np.concatenate([_rng.choice(_pos[s], len(_pos[s]), replace=True) for s in STORIES])
         for _ in range(1000)]


def per_story_contrast(new, ref):
    rows = []
    for label in LABELS:
        y = data[label].to_numpy(float)
        pa = OOF[new][label].to_numpy(float)
        pb = OOF[ref][label].to_numpy(float)
        a, b = per_story_ap(new, label), per_story_ap(ref, label)
        d = []
        for i in _BOOT:
            gi, yi = groups[i], y[i]
            va, vb = [], []
            for s in STORIES:
                m = gi == s
                if 0 < yi[m].sum() < m.sum():
                    va.append(average_precision_score(yi[m], pa[i][m]))
                    vb.append(average_precision_score(yi[m], pb[i][m]))
            if va:
                d.append(np.mean(va) - np.mean(vb))
        lo, hi = np.nanpercentile(d, [2.5, 97.5])
        rows.append(dict(
            label=label,
            new=np.nanmean(list(a.values())), ref=np.nanmean(list(b.values())),
            gain=np.nanmean(list(a.values())) - np.nanmean(list(b.values())),
            CI_low=lo, CI_high=hi, excludes_0=bool(lo > 0 or hi < 0),
            stories_improved=int(sum(a[s] > b[s] for s in STORIES if not np.isnan(a[s]))),
        ))
    out = pd.DataFrame(rows).set_index("label")
    out.loc["macro"] = out.mean(numeric_only=True)
    out.loc["macro", ["excludes_0", "stories_improved"]] = ["", ""]
    return out


for new, ref in [HEADLINE] + EXTRA:
    display(Markdown(f"**{new}** vs **{ref}** - mean per-story AP"))
    display(per_story_contrast(new, ref).style.format(
        {c: "{:.3f}" for c in ["new", "ref", "gain", "CI_low", "CI_high"]}, na_rep=""))


# %% CELL 5 - encoder probe
def _ridge_loso(X, y, lam=10.0):
    Xa = np.c_[X, np.ones(len(X))]
    out = np.empty(len(y))
    for s in STORIES:
        tr, te = groups != s, groups == s
        A = Xa[tr]
        G = A.T @ A + lam * np.eye(A.shape[1])
        G[-1, -1] -= lam
        out[te] = Xa[te] @ np.linalg.solve(G, A.T @ y[tr])
    return out


_probe = {}
for w in (0, MAIN_CONTEXT):
    E = JOINT[w]["cur"].astype(np.float64)
    E = (E - E.mean(0)) / (E.std(0) + 1e-8)
    _probe[f"3B w={w}"] = [
        roc_auc_score(STRUCT_DF[c], _ridge_loso(E, STRUCT_DF[c].to_numpy(float)))
        if 0 < STRUCT_DF[c].sum() < len(data) else np.nan
        for c in STRUCT_DF.columns]

_probe = pd.DataFrame(_probe, index=STRUCT_DF.columns).assign(rate=STRUCT_DF.mean())
display(Markdown("**Encoder redundancy probe**"))
display(_probe.sort_values(f"3B w={MAIN_CONTEXT}").style.format("{:.3f}"))
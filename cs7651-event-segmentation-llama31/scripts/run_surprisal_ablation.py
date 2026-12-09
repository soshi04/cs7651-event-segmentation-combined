"""
CS7651 Core Local Experiment Suite (Track A):
Leave-One-Passage-Out (LOPO) Situation-Change Classification, GPT-2 Contextual Surprisal Ablations,
Controlled Small Tree Models, Threshold Calibration, Leakage Audit, and Cognitive Stratified Analyses.

All preprocessing (imputation, standardization, block centering, L2 normalization, PCA, and nested
threshold selection) is strictly fit on the 3 training passages in each outer LOPO fold.
"""
from __future__ import annotations

import argparse
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.utils.class_weight import compute_sample_weight

LABELS = ["Time", "SpaceNew", "ObjectNew", "CharacterNew", "Cause", "Goal"]
STORIES = ["A", "B", "C", "D"]
EXPECTED_COUNTS = {"A": 178, "B": 192, "C": 172, "D": 215}
CS = [0.3, 1.0, 3.0]
EMBED_BLOCKS = {"text", "text_current", "text_window", "wavlm"}


def independent_ap(y: np.ndarray, p: np.ndarray) -> float:
    """Independent Average Precision matching check_results.py (step-function precision-recall area)."""
    order = np.argsort(-p, kind="stable")
    y_ord = y[order]
    p_ord = p[order]
    ends = np.r_[np.flatnonzero(np.diff(p_ord)), len(p_ord) - 1]
    tp = np.cumsum(y_ord)[ends]
    if tp[-1] == 0:
        return float("nan")
    return float((np.diff(np.r_[0, tp]) * (tp / (ends + 1))).sum() / tp[-1])


def make_blocks(blocks: dict[str, np.ndarray], tr: np.ndarray, te: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Exact block preprocessing matching zacks_cross_story_classification/shared_model.py.
    Dense embeddings: center by train mean, then row L2-normalize.
    Tabular blocks: train-median impute, train StandardScaler, clip [-5, 5], divide by sqrt(d).
    """
    ans: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name, x in blocks.items():
        if name in EMBED_BLOCKS:
            mean = x[tr].mean(axis=0)
            ans[name] = (normalize(x[tr] - mean), normalize(x[te] - mean))
        else:
            im = SimpleImputer(strategy="median", keep_empty_features=True).fit(x[tr])
            x_tr_i = im.transform(x[tr])
            x_te_i = im.transform(x[te])
            sc = StandardScaler().fit(x_tr_i)
            scale = np.sqrt(x.shape[1])
            ans[name] = (
                np.clip(sc.transform(x_tr_i), -5.0, 5.0) / scale,
                np.clip(sc.transform(x_te_i), -5.0, 5.0) / scale,
            )
    return ans


def load_all_inputs(cls_zip: Path, surp_zip: Path, trans_zip: Path) -> tuple[dict, dict]:
    """Load and audit all cached inputs from the three verified experiment archives."""
    audit: dict = {}

    with zipfile.ZipFile(cls_zip) as zc:
        src = pd.read_csv(io.BytesIO(zc.read("source.tsv")), sep="\t")
        with np.load(io.BytesIO(zc.read("text_features.npz")), allow_pickle=False) as tf:
            tf_ids = tf["ids"].astype(str).tolist()
            text_ctx = tf["context"]
            text_cur = tf["current"]
            ctx_inputs = tf["context_inputs"].astype(str).tolist()
            cur_inputs = tf["current_inputs"].astype(str).tolist()
        with np.load(io.BytesIO(zc.read("feature_index.npz")), allow_pickle=False) as fi:
            fi_ids = fi["clause_ids"].astype(str).tolist()
            fi_stories = fi["story_ids"].astype(str).tolist()
            wavlm = fi["embeddings"]
        baseline_oof = pd.read_csv(io.BytesIO(zc.read("result/oof.csv")))
        baseline_summary = pd.read_csv(io.BytesIO(zc.read("result/summary.csv")))

    # Reorder source.tsv in canonical A, B, C, D order (matching evaluate.py)
    src = pd.concat([src[src.Story.eq(s)] for s in STORIES], ignore_index=True)
    assert src.Story.value_counts().to_dict() == EXPECTED_COUNTS
    assert len(src) == 757 and src.Clause.is_unique
    assert tf_ids == src.Clause.tolist(), "text_features.npz clause_ids mismatch"
    assert fi_ids == src.Clause.tolist(), "feature_index.npz clause_ids mismatch"
    assert fi_stories == src.Story.tolist(), "feature_index.npz story_ids mismatch"
    assert np.isfinite(text_ctx).all() and np.isfinite(text_cur).all() and np.isfinite(wavlm).all()

    # Verify strict causality of context inputs (no cross-story bleed)
    src["text_clean"] = src.Text.str.strip()
    expected_ctx = []
    for _, grp in src.groupby("Story", sort=False):
        z = grp.text_clean.tolist()
        expected_ctx.extend(" ".join(z[max(0, i - 3) : i + 1]) for i in range(len(z)))
    assert ctx_inputs == expected_ctx, "Context inputs differ from within-story causal w=3"
    assert cur_inputs == src.text_clean.tolist()

    # Load surprisal archive
    with zipfile.ZipFile(surp_zip) as zs:
        src_s = pd.read_csv(io.BytesIO(zs.read("source.tsv")), sep="\t")
        cs = pd.read_csv(io.BytesIO(zs.read("sohum_surprisal/clause_surprisal.csv")))
        ts = pd.read_csv(io.BytesIO(zs.read("sohum_surprisal/text_scores.csv")))

    assert src_s.Clause.tolist() == src.Clause.tolist(), "surprisal source.tsv order mismatch"
    # Strict 1-to-1 clause ID join
    assert cs.clause.is_unique and len(cs) == 757
    merged = src.merge(
        cs,
        left_on=["Story", "Clause"],
        right_on=["story", "clause"],
        how="inner",
        validate="one_to_one",
    )
    assert len(merged) == 757, f"Expected 757 joined rows, got {len(merged)}"
    assert merged.Clause.tolist() == src.Clause.tolist()

    # Verify token-count alignment for contextual vs no-context GPT-2 scoring
    ref_192 = ts[(ts.arm == "ref") & (ts.context_limit == 192)].set_index("clause").loc[src.Clause]
    ref_0 = ts[(ts.arm == "ref") & (ts.context_limit == 0)].set_index("clause").loc[src.Clause]
    punct_192 = ts[(ts.arm == "ref_punctuated") & (ts.context_limit == 192)].set_index("clause").loc[src.Clause]
    punct_0 = ts[(ts.arm == "ref_punctuated") & (ts.context_limit == 0)].set_index("clause").loc[src.Clause]

    token_aligned_ref = bool((ref_192["tokens"].to_numpy() == ref_0["tokens"].to_numpy()).all())
    token_aligned_punct = bool((punct_192["tokens"].to_numpy() == punct_0["tokens"].to_numpy()).all())
    story_initial_mask = src.groupby("Story").cumcount().eq(0).to_numpy()
    bos_only_ref = (ref_192["prefix_tokens"].to_numpy() == 1)
    assert np.array_equal(bos_only_ref, story_initial_mask), "Non-initial clause had BOS-only prefix"
    init_gain_max_abs = float(np.max(np.abs(merged.loc[story_initial_mask, "reference_context_gain"].to_numpy())))
    assert init_gain_max_abs < 1e-4, f"Story-initial context gain too large: {init_gain_max_abs}"

    # Load transition features from zacks_transition_and_acoustic_surprise.zip
    with zipfile.ZipFile(trans_zip) as zt:
        with np.load(io.BytesIO(zt.read("features.npz")), allow_pickle=False) as tfz:
            assert tfz["clause_ids"].astype(str).tolist() == src.Clause.tolist()
            text_delta = tfz["text_change"].astype(np.float64) if "text_change" in tfz else tfz["text_delta"].astype(np.float64)
            text_delta_key = "text_change" if "text_change" in tfz else "text_delta"
            tfz_keys = list(tfz.keys())

    # Structural features (exact match to evaluate.py)
    st = src[["NumSyll", "PuncNBin", "PuncTBin"]].copy()
    st["starts_sentence"] = src.groupby("Story").PuncTBin.shift().fillna(1)
    st["word_count"] = src.Text.str.split().str.len()
    structure = st.to_numpy(dtype=np.float64)

    # Causal surprisal features (strictly past + current clause, reset per story)
    surp_ref = merged["reference_normalized"].to_numpy(dtype=np.float64)
    surp_punct = merged["reference_punctuated"].to_numpy(dtype=np.float64)
    surp_noctx = merged["reference_no_context"].to_numpy(dtype=np.float64)
    surp_gain = merged["reference_context_gain"].to_numpy(dtype=np.float64)  # no_context - context (sequentiality)
    surp_per_tok = ref_192["nats_per_token"].to_numpy(dtype=np.float64)

    # Strictly causal delta from previous clause within same story (0 at story start)
    prev_surp = merged.groupby("Story")["reference_normalized"].shift(1).to_numpy(dtype=np.float64)
    surp_delta_prev = np.where(np.isnan(prev_surp), 0.0, surp_ref - prev_surp)

    # Strictly causal rolling-3 residual within same story (current - mean of up to 3 previous clauses)
    roll3 = (
        merged.groupby("Story")["reference_normalized"]
        .transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
        .to_numpy(dtype=np.float64)
    )
    surp_delta_roll3 = np.where(np.isnan(roll3), 0.0, surp_ref - roll3)

    assert all(
        np.isfinite(arr).all()
        for arr in [structure, surp_ref, surp_punct, surp_noctx, surp_gain, surp_per_tok, surp_delta_prev, surp_delta_roll3]
    )
    text_delta_nan_rows = int(np.isnan(text_delta).any(axis=1).sum())
    assert np.isfinite(text_delta[~story_initial_mask]).all(), "Unexpected NaN in non-initial text_delta rows"

    audit.update(
        {
            "n_clauses": int(len(src)),
            "story_counts": EXPECTED_COUNTS,
            "unique_clause_ids_matched": True,
            "finite_all_features": True,
            "gpt2_ref_192_vs_0_token_aligned": token_aligned_ref,
            "gpt2_punct_192_vs_0_token_aligned": token_aligned_punct,
            "gpt2_story_initial_bos_only_exact": True,
            "gpt2_story_initial_context_gain_max_abs": init_gain_max_abs,
            "no_cross_story_context_bleed": True,
            "transition_npz_keys": tfz_keys,
            "transition_key_used": text_delta_key,
            "transition_shape": list(text_delta.shape),
            "transition_nan_rows_story_initial_only": text_delta_nan_rows,
            "label_prevalence": {lab: int(src[lab].sum()) for lab in LABELS},
            "sentence_start_count": int(st["starts_sentence"].sum()),
            "within_sentence_count": int((st["starts_sentence"] == 0).sum()),
        }
    )

    data = {
        "src": merged,
        "y": src[LABELS].to_numpy(dtype=int),
        "starts_sentence": st["starts_sentence"].to_numpy(dtype=int),
        "baseline_oof": baseline_oof,
        "baseline_summary": baseline_summary,
        "blocks": {
            "structure": structure,
            "structure_plus_surp": np.column_stack([structure, surp_ref]),
            "text": text_ctx,
            "text_current": text_cur,
            "wavlm": wavlm,
            "text_delta": text_delta,
            "surp_ref": surp_ref[:, None],
            "surp_punct": surp_punct[:, None],
            "surp_gain": surp_gain[:, None],
            "surp_tok": surp_per_tok[:, None],
            "surp_delta": np.column_stack([surp_delta_prev, surp_delta_roll3]),
            "surp_rich": np.column_stack([surp_ref, surp_punct, surp_gain, surp_delta_prev, surp_delta_roll3]),
        },
    }
    return data, audit


def select_nested_threshold(
    blocks: dict[str, np.ndarray],
    arm_blocks: list[str],
    y_col: np.ndarray,
    stories_arr: np.ndarray,
    train_stories: list[str],
    c_val: float,
) -> float:
    """Zero-leakage inner LOPO threshold tuning using ONLY the 3 training stories."""
    inner_probs = []
    inner_true = []
    for val_s in train_stories:
        inner_te = np.flatnonzero(stories_arr == val_s)
        inner_tr = np.flatnonzero(np.isin(stories_arr, [s for s in train_stories if s != val_s]))
        zz = make_blocks({k: blocks[k] for k in arm_blocks}, inner_tr, inner_te)
        Xtr = np.column_stack([zz[k][0] for k in arm_blocks])
        Xte = np.column_stack([zz[k][1] for k in arm_blocks])
        clf = LogisticRegression(C=c_val, class_weight="balanced", max_iter=2000)
        clf.fit(Xtr, y_col[inner_tr])
        inner_probs.append(clf.predict_proba(Xte)[:, 1])
        inner_true.append(y_col[inner_te])
    p_all = np.concatenate(inner_probs)
    y_all = np.concatenate(inner_true)
    grid = np.linspace(0.20, 0.80, 61)
    best_t, best_f1 = 0.5, -1.0
    for t in grid:
        f1 = f1_score(y_all, p_all >= t, zero_division=0)
        if f1 > best_f1 + 1e-12:
            best_f1 = f1
            best_t = float(t)
    return best_t


def run_linear_ablations(data: dict, audit: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run all LOPO Logistic Regression arms across C in {0.3, 1.0, 3.0}."""
    src = data["src"]
    y = data["y"]
    blocks = data["blocks"]
    stories_arr = src["Story"].to_numpy()

    ARMS: dict[str, list[str]] = {
        "structure": ["structure"],
        "structure_surp": ["structure", "surp_ref"],
        "structure_surp_rich": ["structure", "surp_rich"],
        "text": ["structure", "text", "text_current"],
        "text_surp": ["structure", "text", "text_current", "surp_ref"],
        "text_surp_pooled": ["structure_plus_surp", "text", "text_current"],
        "text_surp_punct": ["structure", "text", "text_current", "surp_punct"],
        "text_surp_gain": ["structure", "text", "text_current", "surp_gain"],
        "text_surp_tok": ["structure", "text", "text_current", "surp_tok"],
        "text_surp_rich": ["structure", "text", "text_current", "surp_rich"],
        "text_wavlm": ["structure", "text", "text_current", "wavlm"],
        "text_wavlm_surp": ["structure", "text", "text_current", "wavlm", "surp_ref"],
        "text_delta": ["structure", "text", "text_current", "text_delta"],
        "text_delta_surp": ["structure", "text", "text_current", "text_delta", "surp_ref"],
    }

    fold_rows = []
    oof_rows = []
    coef_rows = []
    coverage = np.zeros(len(src), dtype=int)

    for story in STORIES:
        te = np.flatnonzero(stories_arr == story)
        tr = np.flatnonzero(stories_arr != story)
        train_stories = [s for s in STORIES if s != story]
        assert len(te) == EXPECTED_COUNTS[story] and len(set(tr) & set(te)) == 0
        coverage[te] += 1

        zz = make_blocks(blocks, tr, te)
        for c_val in CS:
            for arm, bnames in ARMS.items():
                Xtr = np.column_stack([zz[k][0] for k in bnames])
                Xte = np.column_stack([zz[k][1] for k in bnames])
                for j, label in enumerate(LABELS):
                    clf = LogisticRegression(C=c_val, class_weight="balanced", max_iter=2000)
                    clf.fit(Xtr, y[tr, j])
                    probs = clf.predict_proba(Xte)[:, 1]

                    ap_sk = float(average_precision_score(y[te, j], probs))
                    ap_ind = independent_ap(y[te, j], probs)
                    assert abs(ap_sk - ap_ind) < 1e-10, f"AP mismatch {ap_sk} vs {ap_ind}"
                    auc = float(roc_auc_score(y[te, j], probs))
                    f1_05 = float(f1_score(y[te, j], probs >= 0.5, zero_division=0))

                    # Nested threshold tuning at primary C=1.0 for key arms (fast & zero-leakage)
                    nested_thr = np.nan
                    f1_nested = np.nan
                    if c_val == 1.0 and arm in {"structure", "structure_surp", "text", "text_surp", "text_surp_pooled", "text_surp_rich", "text_wavlm", "text_wavlm_surp"}:
                        nested_thr = select_nested_threshold(blocks, bnames, y[:, j], stories_arr, train_stories, c_val)
                        f1_nested = float(f1_score(y[te, j], probs >= nested_thr, zero_division=0))

                    fold_rows.append(
                        {
                            "C": c_val,
                            "arm": arm,
                            "test_story": story,
                            "label": label,
                            "n_test": int(len(te)),
                            "positives": int(y[te, j].sum()),
                            "ap": ap_sk,
                            "roc_auc": auc,
                            "f1_05": f1_05,
                            "nested_thr": nested_thr,
                            "f1_nested": f1_nested,
                        }
                    )
                    if c_val == 1.0 or arm in {"structure", "text", "text_wavlm"}:
                        for idx, score in zip(te, probs):
                            oof_rows.append(
                                {
                                    "C": c_val,
                                    "arm": arm,
                                    "test_story": story,
                                    "label": label,
                                    "clause": src["Clause"].iloc[idx],
                                    "actual": int(y[idx, j]),
                                    "score": float(score),
                                    "nested_thr": nested_thr,
                                }
                            )
                    # Record standardized coefficient on surprisal in text_surp and structure_surp (C=1.0)
                    if c_val == 1.0 and arm in {"structure_surp", "text_surp", "text_surp_gain", "text_surp_punct"}:
                        coef_rows.append(
                            {
                                "arm": arm,
                                "test_story": story,
                                "label": label,
                                "surprisal_coef": float(clf.coef_[0, -1]),
                                "intercept": float(clf.intercept_[0]),
                            }
                        )

    assert (coverage == 1).all()
    fold_df = pd.DataFrame(fold_rows)
    oof_df = pd.DataFrame(oof_rows)
    coef_df = pd.DataFrame(coef_rows)

    # Exact reproduction verification against zacks_cross_story_classification.zip/result/oof.csv
    base_oof = data["baseline_oof"]
    repro_diffs = {}
    for arm in ["structure", "text", "text_wavlm"]:
        b_sub = base_oof[base_oof["arm"] == arm].sort_values(["C", "clause", "label"]).reset_index(drop=True)
        n_sub = oof_df[oof_df["arm"] == arm].sort_values(["C", "clause", "label"]).reset_index(drop=True)
        assert b_sub[["C", "clause", "label", "actual"]].equals(n_sub[["C", "clause", "label", "actual"]])
        max_abs_diff = float(np.max(np.abs(b_sub["score"].to_numpy() - n_sub["score"].to_numpy())))
        repro_diffs[arm] = max_abs_diff
        assert max_abs_diff < 5e-4, f"Reproduction drift for {arm}: {max_abs_diff}"
    # Also assert headline AP/F1 exact reproduction against baseline result/summary.csv
    base_sum = data["baseline_summary"].set_index(["C", "arm"])
    repro_ap_diffs = {}
    for arm in ["structure", "text", "text_wavlm"]:
        for c_val in CS:
            ap_new = float(fold_df[(fold_df["C"] == c_val) & (fold_df["arm"] == arm)].groupby("test_story")["ap"].mean().mean())
            ap_old = float(base_sum.loc[(c_val, arm), "mean_story_macro_AP"])
            repro_ap_diffs[f"{arm}_C{c_val}"] = abs(ap_new - ap_old)
            assert abs(ap_new - ap_old) < 1e-6, f"Summary AP drift {arm} C={c_val}: {ap_new} vs {ap_old}"
    audit["baseline_summary_ap_max_diff"] = max(repro_ap_diffs.values())
    audit["baseline_oof_max_abs_diff"] = repro_diffs
    audit["baseline_exact_reproduction_passed"] = True

    # Aggregate per-story and summary tables
    by_story = fold_df.groupby(["C", "arm", "test_story"], as_index=False)[["ap", "roc_auc", "f1_05", "f1_nested"]].mean()
    summary_story = (
        by_story.groupby(["C", "arm"], as_index=False)
        .agg(
            mean_story_macro_AP=("ap", "mean"),
            sd_story_macro_AP=("ap", "std"),
            min_story_macro_AP=("ap", "min"),
            max_story_macro_AP=("ap", "max"),
            mean_story_macro_AUC=("roc_auc", "mean"),
            mean_story_macro_F1_05=("f1_05", "mean"),
            sd_story_macro_F1_05=("f1_05", "std"),
            mean_story_macro_F1_nested=("f1_nested", "mean"),
        )
    )

    # Compute pooled metrics across 757 clauses (secondary) for C=1.0 and baseline arms
    pooled_rows = []
    for (c_val, arm, lab), g in oof_df.groupby(["C", "arm", "label"]):
        pooled_rows.append(
            {
                "C": c_val,
                "arm": arm,
                "label": lab,
                "pooled_AP": float(average_precision_score(g["actual"], g["score"])),
                "pooled_F1_05": float(f1_score(g["actual"], g["score"] >= 0.5, zero_division=0)),
            }
        )
    pooled_df = pd.DataFrame(pooled_rows).groupby(["C", "arm"], as_index=False)[["pooled_AP", "pooled_F1_05"]].mean()
    summary = summary_story.merge(pooled_df, on=["C", "arm"], how="left")

    # Add delta vs text baseline and story-level sign consistency at each C
    text_by_story = by_story[by_story["arm"] == "text"].set_index(["C", "test_story"])[["ap", "f1_05"]]
    delta_stats = []
    for (c_val, arm), g in by_story.groupby(["C", "arm"]):
        g_idx = g.set_index("test_story")
        d_ap = [float(g_idx.loc[s, "ap"] - text_by_story.loc[(c_val, s), "ap"]) for s in STORIES]
        d_f1 = [float(g_idx.loc[s, "f1_05"] - text_by_story.loc[(c_val, s), "f1_05"]) for s in STORIES]
        delta_stats.append(
            {
                "C": c_val,
                "arm": arm,
                "delta_AP_vs_text": float(np.mean(d_ap)),
                "delta_F1_05_vs_text": float(np.mean(d_f1)),
                "stories_AP_improved": int(sum(x > 0 for x in d_ap)),
                "delta_AP_A": d_ap[0],
                "delta_AP_B": d_ap[1],
                "delta_AP_C": d_ap[2],
                "delta_AP_D": d_ap[3],
            }
        )
    summary = summary.merge(pd.DataFrame(delta_stats), on=["C", "arm"], how="left")
    return summary, by_story, fold_df, oof_df, coef_df


def run_controlled_tree_models(data: dict, out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Complexity-capped tree & shallow GBDT models on identical 4-story LOPO folds."""
    src = data["src"]
    y = data["y"]
    blocks = data["blocks"]
    stories_arr = src["Story"].to_numpy()

    interp_feature_names = [
        "NumSyll",
        "PuncNBin",
        "PuncTBin",
        "starts_sentence",
        "word_count",
        "surp_ref",
        "surp_punct",
        "surp_gain",
        "surp_delta_prev",
        "surp_delta_roll3",
    ] + [f"text_delta_{i}" for i in range(blocks["text_delta"].shape[1])]

    fold_rows = []
    tree_rules_log = []

    for story in STORIES:
        te = np.flatnonzero(stories_arr == story)
        tr = np.flatnonzero(stories_arr != story)

        # Strictly train-fit imputation & PCA(16) on dense embeddings
        X_interp_raw = np.column_stack([blocks["structure"], blocks["surp_rich"], blocks["text_delta"]])
        imp = SimpleImputer(strategy="median").fit(X_interp_raw[tr])
        Xtr_interp = imp.transform(X_interp_raw[tr])
        Xte_interp = imp.transform(X_interp_raw[te])

        # PCA(16) on centered & normalized text embeddings (fit ONLY on training stories)
        emb_raw = np.column_stack([blocks["text"], blocks["text_current"]])
        emb_mean = emb_raw[tr].mean(axis=0)
        pca = PCA(n_components=16, random_state=42).fit(emb_raw[tr] - emb_mean)
        Xtr_pca = np.column_stack([Xtr_interp, pca.transform(emb_raw[tr] - emb_mean)])
        Xte_pca = np.column_stack([Xte_interp, pca.transform(emb_raw[te] - emb_mean)])

        # Also structure + surp_ref only tree (ultra-simple interpretable baseline)
        X_st_surp_raw = np.column_stack([blocks["structure"], blocks["surp_ref"]])
        Xtr_st = X_st_surp_raw[tr]
        Xte_st = X_st_surp_raw[te]

        model_specs = [
            ("dt_d3_struct_surp", Xtr_st, Xte_st, lambda: DecisionTreeClassifier(max_depth=3, min_samples_leaf=15, class_weight="balanced", random_state=42), False),
            ("dt_d3_interp", Xtr_interp, Xte_interp, lambda: DecisionTreeClassifier(max_depth=3, min_samples_leaf=15, class_weight="balanced", random_state=42), False),
            ("dt_d3_interp_pca16", Xtr_pca, Xte_pca, lambda: DecisionTreeClassifier(max_depth=3, min_samples_leaf=15, class_weight="balanced", random_state=42), False),
            ("hgb_d2_interp", Xtr_interp, Xte_interp, lambda: HistGradientBoostingClassifier(max_depth=2, max_iter=60, min_samples_leaf=20, l2_regularization=5.0, learning_rate=0.05, random_state=42), True),
            ("hgb_d2_interp_pca16", Xtr_pca, Xte_pca, lambda: HistGradientBoostingClassifier(max_depth=2, max_iter=60, min_samples_leaf=20, l2_regularization=5.0, learning_rate=0.05, random_state=42), True),
        ]

        for mname, Xtr, Xte, ctor, use_sw in model_specs:
            for j, label in enumerate(LABELS):
                clf = ctor()
                if use_sw:
                    sw = compute_sample_weight("balanced", y[tr, j])
                    clf.fit(Xtr, y[tr, j], sample_weight=sw)
                else:
                    clf.fit(Xtr, y[tr, j])
                probs = clf.predict_proba(Xte)[:, 1]
                fold_rows.append(
                    {
                        "model": mname,
                        "test_story": story,
                        "label": label,
                        "ap": float(average_precision_score(y[te, j], probs)),
                        "roc_auc": float(roc_auc_score(y[te, j], probs)),
                        "f1_05": float(f1_score(y[te, j], probs >= 0.5, zero_division=0)),
                    }
                )
                if mname == "dt_d3_interp" and story == "A":
                    rules = export_text(clf, feature_names=interp_feature_names, decimals=2)
                    tree_rules_log.append(f"=== Label: {label} (Trained on B+C+D, tested on A) ===\n{rules}")

    (out_dir / "tree_rules_foldA.txt").write_text("\n".join(tree_rules_log), encoding="utf-8")
    tree_fold = pd.DataFrame(fold_rows)
    tree_by_story = tree_fold.groupby(["model", "test_story"], as_index=False)[["ap", "roc_auc", "f1_05"]].mean()
    tree_summary = (
        tree_by_story.groupby("model", as_index=False)
        .agg(
            mean_story_macro_AP=("ap", "mean"),
            sd_story_macro_AP=("ap", "std"),
            min_story_macro_AP=("ap", "min"),
            max_story_macro_AP=("ap", "max"),
            mean_story_macro_AUC=("roc_auc", "mean"),
            mean_story_macro_F1_05=("f1_05", "mean"),
        )
    )
    return tree_summary, tree_fold


def run_cognitive_stratification(data: dict, oof_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Cognitive stratified analyses on held-out OOF predictions (C=1.0)."""
    src = data["src"].copy()
    src["starts_sentence"] = data["starts_sentence"]
    src["num_changes_bin"] = pd.cut(
        src["NumChanges"], bins=[-1, 0, 1, 2, 10], labels=["0_none", "1_single", "2_double", "3plus_multi"]
    ).astype(str)
    # Within-story predictability tertiles (so passage mean differences don't confound strata)
    src["pred_tertile"] = src.groupby("Story")["MeanPredictability"].transform(
        lambda s: pd.qcut(s, q=3, labels=["T1_low_pred_unexpected", "T2_mid_pred", "T3_high_pred_expected"])
    ).astype(str)

    oof_c1 = oof_df[(oof_df["C"] == 1.0) & (oof_df["arm"].isin(["structure", "structure_surp", "text", "text_surp", "text_surp_rich", "text_wavlm", "text_wavlm_surp"]))].copy()
    meta = src[["Clause", "Story", "starts_sentence", "MeanPredictability", "human_unpredictability", "reference_normalized", "reference_context_gain", "NumChanges", "num_changes_bin", "pred_tertile"]]
    m = oof_c1.merge(meta, left_on=["clause", "test_story"], right_on=["Clause", "Story"], validate="many_to_one")

    # 1. Sentence-start vs within-sentence stratification (per story, per label -> macro average)
    sent_rows = []
    for (arm, ss, story, label), g in m.groupby(["arm", "starts_sentence", "test_story", "label"]):
        pos = int(g["actual"].sum())
        ap_val = float(average_precision_score(g["actual"], g["score"])) if (0 < pos < len(g)) else np.nan
        f1_val = float(f1_score(g["actual"], g["score"] >= 0.5, zero_division=0))
        sent_rows.append(
            {
                "arm": arm,
                "stratum": "sentence_start" if ss == 1 else "within_sentence",
                "test_story": story,
                "label": label,
                "n": int(len(g)),
                "positives": pos,
                "prevalence": pos / len(g),
                "ap": ap_val,
                "f1_05": f1_val,
            }
        )
    sent_detail = pd.DataFrame(sent_rows)
    sent_summary = (
        sent_detail.groupby(["arm", "stratum", "test_story"], as_index=False)[["ap", "f1_05", "prevalence"]]
        .mean()
        .groupby(["arm", "stratum"], as_index=False)[["ap", "f1_05", "prevalence"]]
        .mean()
    )
    sent_by_label = (
        sent_detail.groupby(["arm", "stratum", "label"], as_index=False)[["ap", "f1_05", "prevalence"]]
        .mean()
    )

    # Descriptive stats by sentence_start
    sent_desc = (
        src.groupby("starts_sentence", as_index=False)
        .agg(
            n_clauses=("Clause", "count"),
            mean_num_changes=("NumChanges", "mean"),
            pct_any_change=("NumChanges", lambda s: float((s > 0).mean())),
            mean_human_unpred=("human_unpredictability", "mean"),
            mean_gpt2_surp=("reference_normalized", "mean"),
            mean_gpt2_gain=("reference_context_gain", "mean"),
        )
    )
    sent_desc["stratum"] = sent_desc["starts_sentence"].map({1: "sentence_start", 0: "within_sentence"})

    # 2. MeanPredictability tertile stratification
    pred_rows = []
    for (arm, pt, story, label), g in m.groupby(["arm", "pred_tertile", "test_story", "label"]):
        pos = int(g["actual"].sum())
        ap_val = float(average_precision_score(g["actual"], g["score"])) if (0 < pos < len(g)) else np.nan
        f1_val = float(f1_score(g["actual"], g["score"] >= 0.5, zero_division=0))
        pred_rows.append(
            {
                "arm": arm,
                "pred_tertile": pt,
                "test_story": story,
                "label": label,
                "n": int(len(g)),
                "positives": pos,
                "prevalence": pos / len(g),
                "ap": ap_val,
                "f1_05": f1_val,
            }
        )
    pred_summary = (
        pd.DataFrame(pred_rows)
        .groupby(["arm", "pred_tertile", "test_story"], as_index=False)[["ap", "f1_05", "prevalence"]]
        .mean()
        .groupby(["arm", "pred_tertile"], as_index=False)[["ap", "f1_05", "prevalence"]]
        .mean()
    )

    # 3. Event-Indexing Multi-Change Load (NumChanges = 0, 1, 2, >=3)
    piv_text = oof_c1[oof_c1["arm"] == "text"].pivot(index="clause", columns="label", values="score").loc[src["Clause"]]
    piv_surp = oof_c1[oof_c1["arm"] == "text_surp"].pivot(index="clause", columns="label", values="score").loc[src["Clause"]]
    src["pred_sum_text"] = piv_text.sum(axis=1).to_numpy()
    src["pred_sum_text_surp"] = piv_surp.sum(axis=1).to_numpy()

    nc_summary = (
        src.groupby("num_changes_bin", as_index=False)
        .agg(
            n_clauses=("Clause", "count"),
            mean_human_unpred=("human_unpredictability", "mean"),
            sd_human_unpred=("human_unpredictability", "std"),
            mean_gpt2_surp=("reference_normalized", "mean"),
            mean_gpt2_gain=("reference_context_gain", "mean"),
            mean_pred_sum_text=("pred_sum_text", "mean"),
            mean_pred_sum_text_surp=("pred_sum_text_surp", "mean"),
            pct_sentence_start=("starts_sentence", "mean"),
        )
    )

    # 4. Out-of-fold classifier probability correlation with human unpredictability (per story -> equal mean)
    corr_rows = []
    for arm in ["structure", "text", "text_surp", "text_surp_rich", "text_wavlm"]:
        piv = oof_c1[oof_c1["arm"] == arm].pivot(index="clause", columns="label", values="score").loc[src["Clause"]]
        for story in STORIES:
            ix = src["Story"].eq(story).to_numpy()
            hu = src.loc[ix, "human_unpredictability"].to_numpy()
            for lab in LABELS:
                r = float(spearmanr(piv.loc[src.loc[ix, "Clause"], lab].to_numpy(), hu).statistic)
                corr_rows.append({"arm": arm, "story": story, "signal": lab, "spearman_rho_unpred": r})
            r_sum = float(spearmanr(piv.loc[src.loc[ix, "Clause"]].sum(axis=1).to_numpy(), hu).statistic)
            corr_rows.append({"arm": arm, "story": story, "signal": "sum_6_probs", "spearman_rho_unpred": r_sum})
    # Also ground-truth NumChanges and GPT-2 signals
    for story in STORIES:
        ix = src["Story"].eq(story).to_numpy()
        hu = src.loc[ix, "human_unpredictability"].to_numpy()
        for col in ["NumChanges", "reference_normalized", "reference_punctuated", "reference_context_gain"]:
            r = float(spearmanr(src.loc[ix, col].to_numpy(), hu).statistic)
            corr_rows.append({"arm": "direct_signal", "story": story, "signal": col, "spearman_rho_unpred": r})

    corr_df = (
        pd.DataFrame(corr_rows)
        .groupby(["arm", "signal"], as_index=False)
        .agg(
            mean_spearman_rho=("spearman_rho_unpred", "mean"),
            min_rho=("spearman_rho_unpred", "min"),
            max_rho=("spearman_rho_unpred", "max"),
            stories_positive=("spearman_rho_unpred", lambda s: int((s > 0).sum())),
        )
    )

    return {
        "sentence_start_summary": sent_summary,
        "sentence_start_by_label": sent_by_label,
        "sentence_start_descriptive": sent_desc,
        "predictability_tertile_summary": pred_summary,
        "num_changes_load": nc_summary,
        "oof_human_unpredictability_corr": corr_df,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cls-zip", type=Path, default=Path(r"C:\Users\W_YI\Downloads\zacks_cross_story_classification.zip"))
    parser.add_argument("--surp-zip", type=Path, default=Path(r"C:\Users\W_YI\Downloads\zacks_text_asr_surprisal.zip"))
    parser.add_argument("--trans-zip", type=Path, default=Path(r"C:\Users\W_YI\Downloads\zacks_transition_and_acoustic_surprise.zip"))
    parser.add_argument("--out-dir", type=Path, default=Path(r"F:\Learn\CS 7651\experiments\local_ablation"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    data, audit = load_all_inputs(args.cls_zip, args.surp_zip, args.trans_zip)

    summary, by_story, fold_df, oof_df, coef_df = run_linear_ablations(data, audit)
    summary.to_csv(args.out_dir / "summary_ablation.csv", index=False)
    by_story.to_csv(args.out_dir / "per_story_ablation.csv", index=False)
    fold_df.to_csv(args.out_dir / "per_story_label_ablation.csv", index=False)
    oof_df.to_csv(args.out_dir / "oof_ablation.csv", index=False)
    coef_df.to_csv(args.out_dir / "surprisal_coefficients.csv", index=False)

    # Per-label comparison table at C=1.0
    per_label_c1 = (
        fold_df[fold_df["C"] == 1.0]
        .groupby(["arm", "label"], as_index=False)
        .agg(
            mean_AP=("ap", "mean"),
            sd_AP=("ap", "std"),
            mean_F1_05=("f1_05", "mean"),
            mean_F1_nested=("f1_nested", "mean"),
            mean_AUC=("roc_auc", "mean"),
        )
    )
    text_lab = per_label_c1[per_label_c1["arm"] == "text"].set_index("label")[["mean_AP", "mean_F1_05"]]
    per_label_c1["delta_AP_vs_text"] = per_label_c1.apply(lambda r: r["mean_AP"] - text_lab.loc[r["label"], "mean_AP"], axis=1)
    per_label_c1["delta_F1_05_vs_text"] = per_label_c1.apply(lambda r: r["mean_F1_05"] - text_lab.loc[r["label"], "mean_F1_05"], axis=1)
    per_label_c1.to_csv(args.out_dir / "per_label_c1.csv", index=False)

    tree_summary, tree_fold = run_controlled_tree_models(data, args.out_dir)
    tree_summary.to_csv(args.out_dir / "tree_summary.csv", index=False)
    tree_fold.to_csv(args.out_dir / "tree_per_story_label.csv", index=False)

    cog = run_cognitive_stratification(data, oof_df)
    for name, df in cog.items():
        df.to_csv(args.out_dir / f"cog_{name}.csv", index=False)

    (args.out_dir / "leakage_and_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    # Console printout of key results
    print("=== AUDIT PASSED ===")
    print(json.dumps(audit, indent=2))
    print("\n=== PRIMARY ABLATION SUMMARY (C=1.0) ===")
    cols = ["arm", "mean_story_macro_AP", "sd_story_macro_AP", "mean_story_macro_F1_05", "mean_story_macro_F1_nested", "delta_AP_vs_text", "stories_AP_improved", "delta_AP_A", "delta_AP_B", "delta_AP_C", "delta_AP_D"]
    print(summary[summary["C"] == 1.0][cols].round(4).to_string(index=False))

    print("\n=== PER-LABEL DELTA: text_surp vs text (C=1.0) ===")
    p_sub = per_label_c1[per_label_c1["arm"].isin(["text", "text_surp", "text_surp_pooled", "text_surp_gain", "text_surp_rich", "text_wavlm"])]
    print(p_sub.pivot(index="label", columns="arm", values="mean_AP").round(4).to_string())

    print("\n=== CONTROLLED TREE MODELS (LOPO) ===")
    print(tree_summary.round(4).to_string(index=False))

    print("\n=== SENTENCE-START STRATIFICATION (C=1.0) ===")
    print(cog["sentence_start_descriptive"].round(4).to_string(index=False))
    print(cog["sentence_start_summary"].round(4).to_string(index=False))

    print("\n=== EVENT-INDEXING MULTI-CHANGE LOAD (NumChanges) ===")
    print(cog["num_changes_load"].round(4).to_string(index=False))

    print("\n=== SURPRISAL STANDARDIZED COEFFICIENTS (C=1.0, mean across 4 folds) ===")
    print(coef_df.groupby(["arm", "label"])["surprisal_coef"].agg(["mean", "min", "max"]).round(4).to_string())


if __name__ == "__main__":
    main()

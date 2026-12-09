"""
CS7651 GT-Compliant Deep Analysis Suite (Meta-Llama-3.1-8B):
Evaluates on the EXACT same 4-passage Leave-One-Passage-Out (LOPO) protocol as Track A,
reporting unified Macro F1 (@0.5), Macro ROC-AUC, and Macro AP (per team meeting agreement):
  1. Layer-wise Causal Hidden-State Probing across 11 depths [0,3,6,9,12,16,20,24,28,30,32]
     paired with a STRICTLY PER-PASSAGE PREVALENCE-MATCHED lexical-onset control task
     (evaluated on h_mean, mean_plus_delta, AND h_end — exact 1-to-1 variant & prevalence match!).
  2. Controlled-Context Zero-Shot Llama-3.1-8B-Instruct (w=0 vs w=3 vs full causal passage)
     + Hybrid Probe+Zero-Shot fusion + Nested Inner-LOPO Layer Selection.
  3. Matched DistilRoBERTa encoder (re-fit on exact same folds for complete F1 + ROC-AUC + AP).
  4. Zacks Exp. 4 Human Predictability LOPO Ridge + 10-clause circular block-bootstrap adjusted OLS
     (with strictly prior-only un-truncated fixed-length semantic continuation surprise).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, f1_score, mean_absolute_error, roc_auc_score
from sklearn.preprocessing import StandardScaler, normalize

LABELS = ["Time", "SpaceNew", "ObjectNew", "CharacterNew", "Cause", "Goal"]
STORIES = ["A", "B", "C", "D"]


def make_blocks(blocks: dict[str, np.ndarray], tr: np.ndarray, te: np.ndarray, embed_keys: set[str]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    ans = {}
    for name, x in blocks.items():
        x64 = x.astype(np.float64, copy=False)
        if name in embed_keys:
            mean = x64[tr].mean(axis=0)
            ans[name] = (normalize(x64[tr] - mean), normalize(x64[te] - mean))
        else:
            im = SimpleImputer(strategy="median", keep_empty_features=True).fit(x64[tr])
            xtr = im.transform(x64[tr])
            xte = im.transform(x64[te])
            sc = StandardScaler().fit(xtr)
            scale = np.sqrt(x64.shape[1])
            ans[name] = (
                np.clip(sc.transform(xtr), -5.0, 5.0) / scale,
                np.clip(sc.transform(xte), -5.0, 5.0) / scale,
            )
    return ans


def evaluate_lopo_blocks(
    blocks: dict[str, np.ndarray],
    arm_keys: list[str],
    embed_keys: set[str],
    y: np.ndarray,
    stories_arr: np.ndarray,
    clauses: list[str],
    arm_name: str,
    c_val: float = 1.0,
) -> pd.DataFrame:
    fold_rows = []
    for story in STORIES:
        te = np.flatnonzero(stories_arr == story)
        tr = np.flatnonzero(stories_arr != story)
        zz = make_blocks({k: blocks[k] for k in arm_keys}, tr, te, embed_keys)
        Xtr = np.column_stack([zz[k][0] for k in arm_keys])
        Xte = np.column_stack([zz[k][1] for k in arm_keys])
        for j, lab in enumerate(LABELS):
            clf = LogisticRegression(C=c_val, class_weight="balanced", max_iter=2000)
            clf.fit(Xtr, y[tr, j])
            p = clf.predict_proba(Xte)[:, 1]
            fold_rows.append(
                {
                    "arm": arm_name,
                    "C": c_val,
                    "test_story": story,
                    "label": lab,
                    "ap": float(average_precision_score(y[te, j], p)),
                    "roc_auc": float(roc_auc_score(y[te, j], p)),
                    "f1_05": float(f1_score(y[te, j], p >= 0.5, zero_division=0)),
                }
            )
    return pd.DataFrame(fold_rows)


def build_prevalence_matched_control(src: pd.DataFrame, y: np.ndarray, seed: int = 42) -> np.ndarray:
    """Strictly per-passage prevalence-matched lexical-onset control task:
    Assigns every clause a deterministic word-type hash score from its first alphabetic token
    (with tiny deterministic tie-breaker for exact top-k count), then within EACH story s and
    label j marks the exact top k_{s,j} = sum(y[s,j]) clauses as positive.
    Guarantees 100% identical positive count & prevalence in every training fold and test passage!
    """
    first_words = [
        re.sub(r"[^a-z]+", "", str(t).strip().lower().split()[0]) if str(t).strip().split() else "empty"
        for t in src["Text"].tolist()
    ]
    stories_arr = src["Story"].to_numpy()
    y_ctrl = np.zeros_like(y)
    for j, lab in enumerate(LABELS):
        # Word-level primary score + tiny clause-level tie-break so exact k positives are selected cleanly
        scores = np.array(
            [
                int(hashlib.sha256(f"{seed}:{lab}:word:{w}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
                + 1e-6 * (int(hashlib.sha256(f"{seed}:{lab}:row:{i}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF)
                for i, w in enumerate(first_words)
            ]
        )
        for s in STORIES:
            ix = np.flatnonzero(stories_arr == s)
            k_pos = int(y[ix, j].sum())
            top_local = np.argsort(-scores[ix])[:k_pos]
            y_ctrl[ix[top_local], j] = 1
            assert int(y_ctrl[ix, j].sum()) == k_pos
    return y_ctrl


def run_adjusted_ols_bootstrap(
    src: pd.DataFrame, outcomes: dict[str, np.ndarray], n_boot: int = 2000, block_len: int = 10, seed: int = 42
) -> pd.DataFrame:
    starts = src.groupby("Story")["PuncTBin"].shift(1).fillna(1).to_numpy(dtype=float)
    words = src["Text"].str.strip().str.split().str.len().to_numpy(dtype=float)
    rel_pos = src.groupby("Story").cumcount().to_numpy(dtype=float) / np.maximum(
        src.groupby("Story")["Clause"].transform("count").to_numpy(dtype=float) - 1, 1.0
    )
    story_dummies = np.column_stack([src["Story"].eq(s).to_numpy(dtype=float) for s in STORIES])
    y_labels = src[LABELS].to_numpy(dtype=float)
    controls = np.column_stack([np.log(words), src["PuncNBin"].to_numpy(dtype=float), src["PuncTBin"].to_numpy(dtype=float), starts, rel_pos])
    X_full = np.column_stack([story_dummies, y_labels, controls])
    label_cols = list(range(4, 10))

    rng = np.random.default_rng(seed)
    story_idx = {s: np.flatnonzero(src["Story"].eq(s).to_numpy()) for s in STORIES}
    boot_indices = []
    for _ in range(n_boot):
        idx_all = []
        for s in STORIES:
            ix = story_idx[s]
            ns = len(ix)
            n_blocks = int(np.ceil(ns / block_len))
            starts_b = rng.integers(0, ns, size=n_blocks)
            seq = np.concatenate([(st + np.arange(block_len)) % ns for st in starts_b])[:ns]
            idx_all.append(ix[seq])
        boot_indices.append(np.concatenate(idx_all))

    rows = []
    for out_name, y_raw in outcomes.items():
        valid = np.isfinite(y_raw)
        y_std = np.full_like(y_raw, np.nan, dtype=float)
        y_std[valid] = (y_raw[valid] - np.mean(y_raw[valid])) / np.std(y_raw[valid])
        for scale_name, y_vec in [("raw", y_raw), ("zscore", y_std)]:
            beta, *_ = np.linalg.lstsq(X_full[valid], y_vec[valid], rcond=None)
            boot_betas = np.empty((n_boot, len(LABELS)), dtype=float)
            for bi, b_idx in enumerate(boot_indices):
                m = valid[b_idx]
                bb, *_ = np.linalg.lstsq(X_full[b_idx[m]], y_vec[b_idx[m]], rcond=None)
                boot_betas[bi] = bb[label_cols]
            story_betas = {}
            for s in STORIES:
                ix = story_idx[s]
                m = valid[ix]
                Xs = np.column_stack([np.ones(m.sum()), y_labels[ix[m]], controls[ix[m]]])
                bs, *_ = np.linalg.lstsq(Xs, y_vec[ix[m]], rcond=None)
                story_betas[s] = bs[1:7]
            for j, lab in enumerate(LABELS):
                lo, hi = np.percentile(boot_betas[:, j], [2.5, 97.5])
                s_vals = [float(story_betas[s][j]) for s in STORIES]
                rows.append(
                    {
                        "outcome": out_name,
                        "scale": scale_name,
                        "label": lab,
                        "n_valid": int(valid.sum()),
                        "coef": float(beta[label_cols[j]]),
                        "ci_lo": float(lo),
                        "ci_hi": float(hi),
                        "stories_positive": int(sum(v > 0 for v in s_vals)),
                        "stories_negative": int(sum(v < 0 for v in s_vals)),
                    }
                )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pace-dir", type=Path, default=Path(r"F:\Learn\CS 7651\experiments\pace_llama_out"))
    parser.add_argument("--cls-zip", type=Path, default=Path(r"C:\Users\W_YI\Downloads\zacks_cross_story_classification.zip"))
    parser.add_argument("--surp-zip", type=Path, default=Path(r"C:\Users\W_YI\Downloads\zacks_text_asr_surprisal.zip"))
    parser.add_argument("--hml-zip", type=Path, default=Path(r"F:\OneDrive\Learn\GeorgiaTech\26Fall\CS7651\HML text data.zip"))
    parser.add_argument("--out-dir", type=Path, default=Path(r"F:\Learn\CS 7651\experiments\llama31_analysis"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(args.cls_zip) as zc:
        src = pd.read_csv(io.BytesIO(zc.read("source.tsv")), sep="\t")
        with np.load(io.BytesIO(zc.read("text_features.npz")), allow_pickle=False) as tf:
            text_ctx, text_cur = tf["context"], tf["current"]
        with np.load(io.BytesIO(zc.read("feature_index.npz")), allow_pickle=False) as fi:
            wavlm = fi["embeddings"]
    src = pd.concat([src[src["Story"] == s] for s in STORIES], ignore_index=True)

    with zipfile.ZipFile(args.surp_zip) as zs:
        gpt2 = pd.read_csv(io.BytesIO(zs.read("sohum_surprisal/clause_surprisal.csv")))
    assert gpt2["clause"].tolist() == src["Clause"].tolist()

    # Load DistilRoBERTa w=0 and w=3 embeddings from Sohum's HML text data.zip (exact match to research/compare_encoders.py)
    with zipfile.ZipFile(args.hml_zip) as zh:
        with np.load(io.BytesIO(zh.read("HML text data/contextaware_outputs/embeddings/distilroberta_w0_correct_orig.npz")), allow_pickle=False) as d0:
            dr_w0_ids = d0["clause_ids"].astype(str).tolist()
            dr_w0_raw = d0["cur"]
        with np.load(io.BytesIO(zh.read("HML text data/contextaware_outputs/embeddings/distilroberta_w3_correct_orig.npz")), allow_pickle=False) as d3:
            dr_w3_ids = d3["clause_ids"].astype(str).tolist()
            dr_w3_raw = d3["full"]
    assert dr_w0_ids == dr_w3_ids
    order_map = {cl: idx for idx, cl in enumerate(dr_w0_ids)}
    perm = [order_map[cl] for cl in src["Clause"].astype(str).tolist()]
    dr_w0 = dr_w0_raw[perm]
    dr_w3 = dr_w3_raw[perm]

    # Load PACE Llama-3.1-8B outputs
    l_sig = pd.read_csv(args.pace_dir / "llama31_8b_clause_signals.csv")
    assert l_sig["clause"].tolist() == src["Clause"].tolist()
    with np.load(args.pace_dir / "llama31_8b_hidden_and_shifts.npz", allow_pickle=False) as lz:
        assert lz["clause_ids"].astype(str).tolist() == src["Clause"].tolist()
        probe_layers = lz["probe_layers"].tolist()
        h_end = lz["h_end"].astype(np.float32)
        h_mean = lz["h_mean"].astype(np.float32)
        shift_cos_end = lz["shift_cos_end"].astype(np.float32)
        shift_l2_end = lz["shift_l2_end"].astype(np.float32)
        shift_cos_mean = lz["shift_cos_mean"].astype(np.float32)
        shift_l2_mean = lz["shift_l2_mean"].astype(np.float32)

    y = src[LABELS].to_numpy(dtype=int)
    stories_arr = src["Story"].to_numpy()
    clauses = src["Clause"].tolist()
    human_unpred = 7.0 - src["MeanPredictability"].to_numpy(dtype=float)

    st = src[["NumSyll", "PuncNBin", "PuncTBin"]].copy()
    st["starts_sentence"] = src.groupby("Story").PuncTBin.shift().fillna(1)
    st["word_count"] = src.Text.str.split().str.len()
    structure = st.to_numpy(dtype=np.float64)

    delta_h_end = np.zeros_like(h_end)
    delta_h_mean = np.zeros_like(h_mean)
    for s in STORIES:
        ix = np.flatnonzero(stories_arr == s)
        delta_h_end[ix[1:]] = h_end[ix[1:]] - h_end[ix[:-1]]
        delta_h_mean[ix[1:]] = h_mean[ix[1:]] - h_mean[ix[:-1]]

    # 1. Layer-wise Probing + Strictly Per-Passage Prevalence-Matched Control on ALL 3 variants
    print("Running 11-layer Llama-3.1-8B probing + per-passage prevalence-matched control...", flush=True)
    y_ctrl = build_prevalence_matched_control(src, y, seed=42)
    layer_rows = []
    layer_label_rows = []
    for pi, lay in enumerate(probe_layers):
        b_lay = {
            "structure": structure,
            "h_end": h_end[:, pi, :],
            "h_mean": h_mean[:, pi, :],
            "delta_h_end": delta_h_end[:, pi, :],
            "delta_h_mean": delta_h_mean[:, pi, :],
        }
        emb_k = {"h_end", "h_mean", "delta_h_end", "delta_h_mean"}
        for variant, keys in [
            ("h_end", ["h_end"]),
            ("h_mean", ["h_mean"]),
            ("mean_plus_delta", ["structure", "h_mean", "delta_h_mean"]),
            ("state_plus_delta", ["structure", "h_end", "delta_h_end"]),
        ]:
            f_real = evaluate_lopo_blocks(b_lay, keys, emb_k, y, stories_arr, clauses, f"llama_L{lay:02d}_{variant}")
            f_ctrl = evaluate_lopo_blocks(b_lay, keys, emb_k, y_ctrl, stories_arr, clauses, f"ctrl_L{lay:02d}_{variant}")
            r_m = f_real.groupby("test_story")[["ap", "roc_auc", "f1_05"]].mean().mean()
            c_m = f_ctrl.groupby("test_story")[["ap", "roc_auc", "f1_05"]].mean().mean()
            for lab, g_lab in f_real.groupby("label"):
                layer_label_rows.append(
                    {
                        "layer": lay,
                        "variant": variant,
                        "label": lab,
                        "ap": float(g_lab["ap"].mean()),
                        "roc_auc": float(g_lab["roc_auc"].mean()),
                        "f1_05": float(g_lab["f1_05"].mean()),
                    }
                )
            layer_rows.append(
                {
                    "layer": lay,
                    "variant": variant,
                    "mean_story_macro_AP": float(r_m["ap"]),
                    "mean_story_macro_AUC": float(r_m["roc_auc"]),
                    "mean_story_macro_F1_05": float(r_m["f1_05"]),
                    "ctrl_AP": float(c_m["ap"]),
                    "ctrl_AUC": float(c_m["roc_auc"]),
                    "ctrl_F1_05": float(c_m["f1_05"]),
                    "selectivity_AP": float(r_m["ap"] - c_m["ap"]),
                    "selectivity_AUC": float(r_m["roc_auc"] - c_m["roc_auc"]),
                    "selectivity_F1_05": float(r_m["f1_05"] - c_m["f1_05"]),
                }
            )
    layer_df = pd.DataFrame(layer_rows)
    layer_df.to_csv(args.out_dir / "llama31_layer_probing.csv", index=False)
    pd.DataFrame(layer_label_rows).to_csv(args.out_dir / "llama31_layer_per_label.csv", index=False)

    # 2. Unified Leaderboard (Structure, MiniLM, WavLM, GPT-2, DistilRoBERTa, Llama ZS, Llama Probes, Hybrid)
    print("Running unified leaderboard + nested layer selection...", flush=True)
    llama_info = np.column_stack(
        [
            l_sig["llama_ctx_nats_per_word"].to_numpy(dtype=float),
            l_sig["llama_ctx_nats_per_token"].to_numpy(dtype=float),
            l_sig["llama_ctx_first_tok_surp"].to_numpy(dtype=float),
            l_sig["llama_ctx_max_tok_surp"].to_numpy(dtype=float),
            l_sig["llama_ctx_entropy_mean"].to_numpy(dtype=float),
            l_sig["llama_ctx_entropy_first"].to_numpy(dtype=float),
            l_sig["llama_context_gain"].to_numpy(dtype=float),
            l_sig["llama_entropy_reduction"].to_numpy(dtype=float),
        ]
    )
    sem_cont = np.column_stack(
        [
            l_sig["sem_cont_dist_mean"].to_numpy(dtype=float),
            l_sig["sem_cont_dist_min"].to_numpy(dtype=float),
            l_sig["sem_cont_centroid_dist"].to_numpy(dtype=float),
            l_sig["sem_cont_dispersion"].to_numpy(dtype=float),
        ]
    )
    shift_feats = np.column_stack(
        [
            shift_cos_end[:, [6, 16, 24, 32]],
            shift_cos_mean[:, [6, 16, 24, 32]],
            shift_l2_end[:, [6, 16, 24, 32]],
        ]
    )

    def li(target_l: int) -> int:
        return probe_layers.index(target_l)

    big_blocks = {
        "structure": structure,
        "text": text_ctx,
        "text_current": text_cur,
        "dr_w0": dr_w0,
        "dr_w3": dr_w3,
        "wavlm": wavlm,
        "gpt2_surp": gpt2["reference_normalized"].to_numpy(dtype=float)[:, None],
        "llama_surp_1d": l_sig["llama_ctx_nats_per_word"].to_numpy(dtype=float)[:, None],
        "llama_info": llama_info,
        "sem_cont": sem_cont,
        "shift_feats": shift_feats,
        "h_mean_12": h_mean[:, li(12), :],
        "h_mean_16": h_mean[:, li(16), :],
        "h_mean_20": h_mean[:, li(20), :],
        "h_mean_24": h_mean[:, li(24), :],
        "h_end_16": h_end[:, li(16), :],
        "h_end_20": h_end[:, li(20), :],
        "h_end_24": h_end[:, li(24), :],
        "delta_mean_12": delta_h_mean[:, li(12), :],
        "delta_mean_16": delta_h_mean[:, li(16), :],
        "delta_mean_20": delta_h_mean[:, li(20), :],
        "delta_mean_24": delta_h_mean[:, li(24), :],
        "delta_end_16": delta_h_end[:, li(16), :],
        "delta_end_20": delta_h_end[:, li(20), :],
    }
    big_emb = {
        "text", "text_current", "dr_w0", "dr_w3", "wavlm",
        "h_mean_12", "h_mean_16", "h_mean_20", "h_mean_24",
        "h_end_16", "h_end_20", "h_end_24",
        "delta_mean_12", "delta_mean_16", "delta_mean_20", "delta_mean_24",
        "delta_end_16", "delta_end_20",
    }

    zs_path = args.pace_dir / "llama31_8b_instruct_zeroshot.csv"
    has_zs = zs_path.exists()
    zs_folds = []
    if has_zs:
        zs_df = pd.read_csv(zs_path)
        for mode in ["w0", "w3", "full"]:
            sub = zs_df[zs_df["ctx_mode"] == mode]
            rows = []
            for (s, lab), g in sub.groupby(["story", "label"]):
                rows.append(
                    {
                        "arm": f"zeroshot_llama31_{mode}",
                        "C": np.nan,
                        "test_story": s,
                        "label": lab,
                        "ap": float(average_precision_score(g["actual"], g["p_yes"])),
                        "roc_auc": float(roc_auc_score(g["actual"], g["p_yes"])),
                        "f1_05": float(f1_score(g["actual"], g["p_yes"] >= 0.5, zero_division=0)),
                    }
                )
            zs_folds.append(pd.DataFrame(rows))
        zs_full = zs_df[zs_df["ctx_mode"] == "full"].pivot(index="clause", columns="label", values="log_odds").loc[clauses][LABELS].to_numpy(dtype=float)
        zs_w3 = zs_df[zs_df["ctx_mode"] == "w3"].pivot(index="clause", columns="label", values="log_odds").loc[clauses][LABELS].to_numpy(dtype=float)
        big_blocks["zs_both_logodds"] = np.column_stack([zs_w3, zs_full])

    compare_arms = {
        "structure_only": ["structure"],
        "minilm_text_baseline": ["structure", "text", "text_current"],
        "minilm_plus_gpt2_surp": ["structure", "text", "text_current", "gpt2_surp"],
        "minilm_plus_wavlm": ["structure", "text", "text_current", "wavlm"],
        "minilm_plus_llama_surp": ["structure", "text", "text_current", "llama_surp_1d"],
        "distilroberta_matched": ["structure", "dr_w0", "dr_w3"],
        "llama_probe_multilayer_mean": ["structure", "h_mean_12", "h_mean_16", "h_mean_20", "delta_mean_12", "delta_mean_16", "delta_mean_20"],
        "llama_probe_multilayer_both": ["structure", "h_end_16", "h_mean_16", "delta_end_16", "delta_mean_16", "h_end_20", "h_mean_20", "llama_info"],
    }
    if has_zs:
        compare_arms["hybrid_llama_probe_plus_zeroshot"] = [
            "structure", "h_end_16", "h_mean_16", "delta_end_16", "delta_mean_16", "h_end_20", "h_mean_20", "llama_info", "zs_both_logodds"
        ]
        compare_arms["minilm_plus_llama_zeroshot"] = ["structure", "text", "text_current", "zs_both_logodds"]

    comp_folds = [evaluate_lopo_blocks(big_blocks, keys, big_emb, y, stories_arr, clauses, name, c_val=1.0) for name, keys in compare_arms.items()]

    # Nested Inner-LOPO Layer Selection on h_mean + delta_h_mean
    nested_rows, nested_chosen = [], []
    for story in STORIES:
        te = np.flatnonzero(stories_arr == story)
        tr = np.flatnonzero(stories_arr != story)
        train_stories = [s for s in STORIES if s != story]
        for j, lab in enumerate(LABELS):
            best_pi, best_inner_ap = 0, -1.0
            for pi, lay in enumerate(probe_layers):
                inner_aps = []
                for val_s in train_stories:
                    ite = np.flatnonzero(stories_arr == val_s)
                    itr = np.flatnonzero(np.isin(stories_arr, [s for s in train_stories if s != val_s]))
                    zz = make_blocks({"structure": structure, "h_mean": h_mean[:, pi, :], "delta_h_mean": delta_h_mean[:, pi, :]}, itr, ite, {"h_mean", "delta_h_mean"})
                    clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit(
                        np.column_stack([zz["structure"][0], zz["h_mean"][0], zz["delta_h_mean"][0]]), y[itr, j]
                    )
                    inner_aps.append(average_precision_score(y[ite, j], clf.predict_proba(np.column_stack([zz["structure"][1], zz["h_mean"][1], zz["delta_h_mean"][1]]))[:, 1]))
                if float(np.mean(inner_aps)) > best_inner_ap:
                    best_inner_ap = float(np.mean(inner_aps))
                    best_pi = pi
            zz = make_blocks({"structure": structure, "h_mean": h_mean[:, best_pi, :], "delta_h_mean": delta_h_mean[:, best_pi, :]}, tr, te, {"h_mean", "delta_h_mean"})
            clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit(
                np.column_stack([zz["structure"][0], zz["h_mean"][0], zz["delta_h_mean"][0]]), y[tr, j]
            )
            p = clf.predict_proba(np.column_stack([zz["structure"][1], zz["h_mean"][1], zz["delta_h_mean"][1]]))[:, 1]
            nested_rows.append(
                {
                    "arm": "llama_probe_nested_layer",
                    "C": 1.0,
                    "test_story": story,
                    "label": lab,
                    "ap": float(average_precision_score(y[te, j], p)),
                    "roc_auc": float(roc_auc_score(y[te, j], p)),
                    "f1_05": float(f1_score(y[te, j], p >= 0.5, zero_division=0)),
                }
            )
            nested_chosen.append({"test_story": story, "label": lab, "chosen_layer": probe_layers[best_pi], "inner_ap": best_inner_ap})

    comp_folds.append(pd.DataFrame(nested_rows))
    comp_folds.extend(zs_folds)

    all_comp = pd.concat(comp_folds, ignore_index=True)
    all_comp.to_csv(args.out_dir / "llama31_unified_per_story_label.csv", index=False)
    pd.DataFrame(nested_chosen).to_csv(args.out_dir / "llama31_nested_layer_choices.csv", index=False)

    by_story = all_comp.groupby(["arm", "test_story"], as_index=False)[["ap", "roc_auc", "f1_05"]].mean()
    base_s = by_story[by_story["arm"] == "minilm_text_baseline"].set_index("test_story")[["ap", "f1_05"]]
    sum_rows = []
    for arm, g in by_story.groupby("arm"):
        g_idx = g.set_index("test_story")
        d_ap = [float(g_idx.loc[s, "ap"] - base_s.loc[s, "ap"]) for s in STORIES]
        d_f1 = [float(g_idx.loc[s, "f1_05"] - base_s.loc[s, "f1_05"]) for s in STORIES]
        sum_rows.append(
            {
                "arm": arm,
                "mean_story_macro_AP": float(g["ap"].mean()),
                "mean_story_macro_F1_05": float(g["f1_05"].mean()),
                "mean_story_macro_AUC": float(g["roc_auc"].mean()),
                "delta_AP_vs_minilm": float(np.mean(d_ap)),
                "delta_F1_vs_minilm": float(np.mean(d_f1)),
                "stories_AP_improved": int(sum(x > 0 for x in d_ap)),
                "AP_A": float(g_idx.loc["A", "ap"]),
                "AP_B": float(g_idx.loc["B", "ap"]),
                "AP_C": float(g_idx.loc["C", "ap"]),
                "AP_D": float(g_idx.loc["D", "ap"]),
                "F1_A": float(g_idx.loc["A", "f1_05"]),
                "F1_B": float(g_idx.loc["B", "f1_05"]),
                "F1_C": float(g_idx.loc["C", "f1_05"]),
                "F1_D": float(g_idx.loc["D", "f1_05"]),
            }
        )
    unified = pd.DataFrame(sum_rows).sort_values("mean_story_macro_AP", ascending=False)
    unified.to_csv(args.out_dir / "llama31_unified_leaderboard.csv", index=False)

    all_comp.groupby(["arm", "label"], as_index=False)["ap"].mean().pivot(index="label", columns="arm", values="ap").to_csv(args.out_dir / "llama31_per_label_ap.csv")
    all_comp.groupby(["arm", "label"], as_index=False)["f1_05"].mean().pivot(index="label", columns="arm", values="f1_05").to_csv(args.out_dir / "llama31_per_label_f1.csv")
    all_comp.groupby(["arm", "label"], as_index=False)["roc_auc"].mean().pivot(index="label", columns="arm", values="roc_auc").to_csv(args.out_dir / "llama31_per_label_auc.csv")

    # 3. Exp. 4 Human Predictability (Direct Spearman + Held-out LOPO Ridge + Adjusted OLS)
    print("Running Exp. 4 human predictability & block-bootstrap OLS...", flush=True)
    ridge_blocks = {
        "structure": structure,
        "six_labels": y.astype(float),
        "gpt2_surp": gpt2["reference_normalized"].to_numpy(dtype=float)[:, None],
        "llama_surp": l_sig["llama_ctx_nats_per_word"].to_numpy(dtype=float)[:, None],
        "llama_info": llama_info,
        "sem_cont": sem_cont,
        "shift_feats": shift_feats,
        "text": text_ctx,
        "text_current": text_cur,
        "h_mean_16": h_mean[:, li(16), :],
        "h_mean_20": h_mean[:, li(20), :],
        "h_end_16": h_end[:, li(16), :],
        "h_end_20": h_end[:, li(20), :],
    }
    ridge_emb = {"text", "text_current", "h_mean_16", "h_mean_20", "h_end_16", "h_end_20"}
    ridge_specs = {
        "structure_only": ["structure"],
        "minilm_text": ["structure", "text", "text_current"],
        "structure_plus_six_labels_cog": ["structure", "six_labels"],
        "structure_plus_gpt2_surp": ["structure", "gpt2_surp"],
        "structure_plus_llama_surp": ["structure", "llama_surp"],
        "structure_plus_sem_cont_prior_only": ["structure", "sem_cont"],
        "structure_plus_llama_info_sem_shift": ["structure", "llama_info", "sem_cont", "shift_feats"],
        "llama_hidden_L16_L20": ["structure", "h_mean_16", "h_mean_20", "h_end_16", "h_end_20"],
        "llama_hidden_plus_info_sem": ["structure", "h_mean_16", "h_mean_20", "h_end_16", "h_end_20", "llama_info", "sem_cont"],
    }
    r_rows = []
    for name, keys in ridge_specs.items():
        rhos, maes = [], []
        for s in STORIES:
            te = np.flatnonzero(stories_arr == s)
            tr = np.flatnonzero(stories_arr != s)
            zz = make_blocks({k: ridge_blocks[k] for k in keys}, tr, te, ridge_emb)
            pred = Ridge(alpha=10.0).fit(np.column_stack([zz[k][0] for k in keys]), human_unpred[tr]).predict(np.column_stack([zz[k][1] for k in keys]))
            rhos.append(float(spearmanr(pred, human_unpred[te]).statistic))
            maes.append(float(mean_absolute_error(human_unpred[te], pred)))
        r_rows.append({"model": name, "mean_spearman_rho": float(np.mean(rhos)), "mean_MAE": float(np.mean(maes)), "rho_A": rhos[0], "rho_B": rhos[1], "rho_C": rhos[2], "rho_D": rhos[3]})
    ridge_df = pd.DataFrame(r_rows).sort_values("mean_spearman_rho", ascending=False)
    ridge_df.to_csv(args.out_dir / "llama31_human_unpred_lopo_ridge.csv", index=False)

    dissoc = run_adjusted_ols_bootstrap(
        src,
        {
            "reader_unpredictability": human_unpred,
            "gpt2_ctx_surprisal": gpt2["reference_normalized"].to_numpy(dtype=float),
            "llama31_ctx_surprisal": l_sig["llama_ctx_nats_per_word"].to_numpy(dtype=float),
            "llama31_context_gain": l_sig["llama_context_gain"].to_numpy(dtype=float),
            "sem_cont_dist_mean_prior": l_sig["sem_cont_dist_mean"].to_numpy(dtype=float),
            "sem_cont_dispersion_prior": l_sig["sem_cont_dispersion"].to_numpy(dtype=float),
        },
        n_boot=2000,
        block_len=10,
        seed=42,
    )
    dissoc.to_csv(args.out_dir / "llama31_cognitive_dissociation_ols.csv", index=False)

    print("\n=== LLAMA-3.1-8B UNIFIED LEADERBOARD (AP / F1 / AUC) ===")
    print(unified[["arm", "mean_story_macro_AP", "mean_story_macro_F1_05", "mean_story_macro_AUC", "delta_AP_vs_minilm", "delta_F1_vs_minilm", "stories_AP_improved"]].round(4).to_string(index=False))
    print("\n=== LLAMA-3.1-8B LAYER PROBING + STRICT PREVALENCE-MATCHED CONTROL (h_mean & mean_plus_delta) ===")
    print(layer_df[layer_df["variant"].isin(["h_mean", "mean_plus_delta"])].round(4).to_string(index=False))
    print("\n=== EXP. 4 HUMAN PREDICTABILITY LOPO RIDGE ===")
    print(ridge_df.round(4).to_string(index=False))
    print("\n=== CAUSE vs CHARACTERNEW ADJUSTED OLS (Z-SCORED, 95% BLOCK CI) ===")
    print(dissoc[(dissoc["scale"] == "zscore") & (dissoc["label"].isin(["Cause", "CharacterNew"]))].round(4).to_string(index=False))


if __name__ == "__main__":
    main()

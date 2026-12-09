"""Scoring suite and head-to-head comparison for Test 1 vs. Test 2."""

from __future__ import annotations

import numpy as np
from scipy.stats import binomtest, pearsonr, spearmanr
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    hamming_loss,
    matthews_corrcoef,
    precision_score,
    recall_score,
)

from src.data import DIMENSIONS


def _safe_corr(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    if np.std(x) == 0 or np.std(y) == 0:
        return {"pearson_r": 0.0, "spearman_rho": 0.0}
    pr, _ = pearsonr(x, y)
    sr, _ = spearmanr(x, y)
    return {"pearson_r": float(pr), "spearman_rho": float(sr)}


def score_predictions(records: list[dict], pred_key: str = "pred") -> dict:
    """Compute per-dimension, overall multi-label, and cognitive alignment metrics."""
    y_true = np.array([[r["gold"][d] for d in DIMENSIONS] for r in records], dtype=int)
    y_pred = np.array([[r[pred_key][d] for d in DIMENSIONS] for r in records], dtype=int)

    per_dim: dict[str, dict[str, float]] = {}
    for i, dim in enumerate(DIMENSIONS):
        yt, yp = y_true[:, i], y_pred[:, i]
        per_dim[dim] = {
            "f1": float(f1_score(yt, yp, zero_division=0)),
            "precision": float(precision_score(yt, yp, zero_division=0)),
            "recall": float(recall_score(yt, yp, zero_division=0)),
            "mcc": float(matthews_corrcoef(yt, yp)) if len(np.unique(yp)) > 1 else 0.0,
            "balanced_acc": float(balanced_accuracy_score(yt, yp)),
            "gold_rate": float(yt.mean()),
            "pred_rate": float(yp.mean()),
        }

    macro_f1 = float(np.mean([per_dim[d]["f1"] for d in DIMENSIONS]))
    macro_mcc = float(np.mean([per_dim[d]["mcc"] for d in DIMENSIONS]))
    micro_f1 = float(f1_score(y_true.ravel(), y_pred.ravel(), zero_division=0))
    exact_match = float(np.all(y_true == y_pred, axis=1).mean())
    h_loss = float(hamming_loss(y_true, y_pred))

    # Event-boundary & predictability alignment (Zacks et al., 2009)
    pred_sum = y_pred.sum(axis=1)
    pred_capped = np.minimum(pred_sum, 3)
    gold_num_changes = np.array([r["num_changes"] for r in records], dtype=float)
    mean_pred = np.array([r["mean_predictability"] for r in records], dtype=float)

    num_changes_corr = _safe_corr(pred_capped, gold_num_changes)
    num_changes_mae = float(np.mean(np.abs(pred_capped - gold_num_changes)))
    predictability_corr = _safe_corr(pred_capped, mean_pred)

    return {
        "n_clauses": len(records),
        "per_dimension": per_dim,
        "overall": {
            "macro_f1": macro_f1,
            "macro_mcc": macro_mcc,
            "micro_f1": micro_f1,
            "exact_match": exact_match,
            "hamming_loss": h_loss,
        },
        "cognitive_alignment": {
            "num_changes_pearson_r": num_changes_corr["pearson_r"],
            "num_changes_spearman_rho": num_changes_corr["spearman_rho"],
            "num_changes_mae": num_changes_mae,
            "predictability_pearson_r": predictability_corr["pearson_r"],
            "predictability_spearman_rho": predictability_corr["spearman_rho"],
        },
    }


def compare_tests(
    test1_records: list[dict],
    test2_records: list[dict],
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict:
    """Compare Test 2 vs. Test 1 with McNemar's exact test per dimension and paired bootstrap CI."""
    assert [r["clause_id"] for r in test1_records] == [r["clause_id"] for r in test2_records]

    y_true = np.array([[r["gold"][d] for d in DIMENSIONS] for r in test1_records], dtype=int)
    p1 = np.array([[r["pred"][d] for d in DIMENSIONS] for r in test1_records], dtype=int)
    p2 = np.array([[r["pred"][d] for d in DIMENSIONS] for r in test2_records], dtype=int)

    mcnemar: dict[str, dict[str, float | int]] = {}
    for i, dim in enumerate(DIMENSIONS):
        c1 = p1[:, i] == y_true[:, i]
        c2 = p2[:, i] == y_true[:, i]
        t1_only = int(np.sum(c1 & ~c2))
        t2_only = int(np.sum(~c1 & c2))
        n_disc = t1_only + t2_only
        pval = float(binomtest(t2_only, n_disc, 0.5).pvalue) if n_disc > 0 else 1.0
        mcnemar[dim] = {
            "test1_only_correct": t1_only,
            "test2_only_correct": t2_only,
            "p_value": pval,
        }

    # Paired bootstrap on Macro-F1 difference (Test 2 - Test 1)
    rng = np.random.default_rng(seed)
    n = len(test1_records)
    deltas = np.empty(n_bootstrap, dtype=float)
    for b in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        f1_1 = np.mean([f1_score(y_true[idx, i], p1[idx, i], zero_division=0) for i in range(len(DIMENSIONS))])
        f1_2 = np.mean([f1_score(y_true[idx, i], p2[idx, i], zero_division=0) for i in range(len(DIMENSIONS))])
        deltas[b] = f1_2 - f1_1

    return {
        "mcnemar_per_dimension": mcnemar,
        "macro_f1_delta_mean": float(deltas.mean()),
        "macro_f1_delta_ci95": [float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))],
    }


def format_comparison_report(
    s1: dict,
    s2: dict,
    comp: dict,
    usage1: dict,
    usage2: dict,
) -> str:
    """Return a clean plain-text comparison table."""
    lines: list[str] = []
    lines.append("=" * 88)
    lines.append(f"HEAD-TO-HEAD RESULTS (N = {s1['n_clauses']} clauses)")
    lines.append("=" * 88)
    lines.append(
        f"{'Dimension':<14} | {'T1 F1':>6} {'T2 F1':>6} {'dF1':>7} | "
        f"{'T1 MCC':>6} {'T2 MCC':>6} | {'McNemar p':>9}"
    )
    lines.append("-" * 88)
    for dim in DIMENSIONS:
        d1 = s1["per_dimension"][dim]
        d2 = s2["per_dimension"][dim]
        df1 = d2["f1"] - d1["f1"]
        pval = comp["mcnemar_per_dimension"][dim]["p_value"]
        lines.append(
            f"{dim:<14} | {d1['f1']:>6.3f} {d2['f1']:>6.3f} {df1:>+7.3f} | "
            f"{d1['mcc']:>6.3f} {d2['mcc']:>6.3f} | {pval:>9.4f}"
        )
    lines.append("-" * 88)

    o1, o2 = s1["overall"], s2["overall"]
    ci_lo, ci_hi = comp["macro_f1_delta_ci95"]
    lines.append(
        f"{'Macro-F1':<14} | {o1['macro_f1']:>6.3f} {o2['macro_f1']:>6.3f} "
        f"{o2['macro_f1'] - o1['macro_f1']:>+7.3f}   (95% bootstrap CI: [{ci_lo:+.3f}, {ci_hi:+.3f}])"
    )
    lines.append(f"{'Macro-MCC':<14} | {o1['macro_mcc']:>6.3f} {o2['macro_mcc']:>6.3f} {o2['macro_mcc'] - o1['macro_mcc']:>+7.3f}")
    lines.append(f"{'Micro-F1':<14} | {o1['micro_f1']:>6.3f} {o2['micro_f1']:>6.3f} {o2['micro_f1'] - o1['micro_f1']:>+7.3f}")
    lines.append(f"{'Exact Match':<14} | {o1['exact_match']:>6.3f} {o2['exact_match']:>6.3f} {o2['exact_match'] - o1['exact_match']:>+7.3f}")
    lines.append(f"{'Hamming Loss':<14} | {o1['hamming_loss']:>6.3f} {o2['hamming_loss']:>6.3f} {o2['hamming_loss'] - o1['hamming_loss']:>+7.3f}")

    c1, c2 = s1["cognitive_alignment"], s2["cognitive_alignment"]
    lines.append("-" * 88)
    lines.append(
        f"NumChanges Pearson r       | T1: {c1['num_changes_pearson_r']:+.3f}   T2: {c2['num_changes_pearson_r']:+.3f}   "
        f"(MAE: {c1['num_changes_mae']:.3f} vs {c2['num_changes_mae']:.3f})"
    )
    lines.append(
        f"Predictability Pearson r   | T1: {c1['predictability_pearson_r']:+.3f}   T2: {c2['predictability_pearson_r']:+.3f}   "
        "(negative expected)"
    )
    lines.append("-" * 88)
    lines.append(
        f"Efficiency | T1: {usage1['api_calls']} calls, {usage1['prompt_tokens']+usage1['completion_tokens']:,} tok, "
        f"${usage1['estimated_cost_usd']:.4f}"
    )
    lines.append(
        f"           | T2: {usage2['api_calls']} calls ({usage2['tool_calls']} tool calls), "
        f"{usage2['prompt_tokens']+usage2['completion_tokens']:,} tok, ${usage2['estimated_cost_usd']:.4f}"
    )
    lines.append("=" * 88)
    return "\n".join(lines)

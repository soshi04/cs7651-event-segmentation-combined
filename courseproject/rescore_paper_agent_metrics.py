"""Rescore saved GPT agent predictions with paper-wide aggregation conventions.

No API calls are made. The primary paper metric is mean-story macro F1:
  1. compute F1 separately for every story x situation dimension;
  2. average the six dimensions within each story;
  3. average the four stories with equal weight.

For transparency, the script also reports pooled macro F1, which concatenates all
757 clauses before computing the six label-wise F1 scores. The two quantities are
not identical because F1 is nonlinear and the stories differ in size/prevalence.

Run from ``courseproject/``:

    python rescore_paper_agent_metrics.py
"""

from __future__ import annotations

import csv
import json
import math
import random
from pathlib import Path


LABELS = ["Time", "SpaceNew", "ObjectNew", "CharacterNew", "Cause", "Goal"]
STORIES = ["A", "B", "C", "D"]


def binary_counts(records: list[dict], prediction_key: str, label: str) -> tuple[int, int, int]:
    tp = fp = fn = 0
    for record in records:
        truth = int(record["gold"][label])
        prediction = int(record[prediction_key][label])
        tp += int(truth == 1 and prediction == 1)
        fp += int(truth == 0 and prediction == 1)
        fn += int(truth == 1 and prediction == 0)
    return tp, fp, fn


def f1_from_counts(tp: int, fp: int, fn: int) -> float:
    denominator = 2 * tp + fp + fn
    return 2 * tp / denominator if denominator else 0.0


def rescore(name: str, records: list[dict], prediction_key: str) -> tuple[list[dict], dict]:
    detail: list[dict] = []
    story_macros: dict[str, float] = {}
    for story in STORIES:
        story_records = [record for record in records if record["story"] == story]
        label_scores = []
        for label in LABELS:
            tp, fp, fn = binary_counts(story_records, prediction_key, label)
            score = f1_from_counts(tp, fp, fn)
            label_scores.append(score)
            detail.append({
                "system": name,
                "story": story,
                "label": label,
                "n_clauses": len(story_records),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "f1": score,
            })
        story_macros[story] = sum(label_scores) / len(label_scores)

    pooled_label_f1 = []
    for label in LABELS:
        tp, fp, fn = binary_counts(records, prediction_key, label)
        pooled_label_f1.append(f1_from_counts(tp, fp, fn))

    summary = {
        "system": name,
        "n_clauses": len(records),
        "mean_story_macro_f1": sum(story_macros.values()) / len(story_macros),
        "pooled_macro_f1": sum(pooled_label_f1) / len(pooled_label_f1),
        **{f"macro_f1_{story}": story_macros[story] for story in STORIES},
    }
    return detail, summary


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def percentile(values: list[float], probability: float) -> float:
    """Linear-interpolated percentile without a numerical dependency."""
    ordered = sorted(values)
    position = probability * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def mean_story_macro(records: list[dict], prediction_key: str) -> float:
    story_scores = []
    for story in STORIES:
        subset = [record for record in records if record["story"] == story]
        story_scores.append(sum(
            f1_from_counts(*binary_counts(subset, prediction_key, label))
            for label in LABELS
        ) / len(LABELS))
    return sum(story_scores) / len(story_scores)


def paired_story_block_bootstrap(
    simple: list[dict],
    multi: list[dict],
    n_bootstrap: int = 2000,
    block_length: int = 10,
    seed: int = 42,
) -> dict:
    """CI for the story-balanced F1 gain, preserving local narrative dependence."""
    if [row["clause_id"] for row in simple] != [row["clause_id"] for row in multi]:
        raise ValueError("Simple and multi-agent records are not clause-aligned")
    rng = random.Random(seed)
    deltas = []
    for _ in range(n_bootstrap):
        sampled_simple: list[dict] = []
        sampled_multi: list[dict] = []
        for story in STORIES:
            story_simple = [row for row in simple if row["story"] == story]
            story_multi = [row for row in multi if row["story"] == story]
            n = len(story_simple)
            indices = []
            for _ in range(math.ceil(n / block_length)):
                start = rng.randrange(n)
                indices.extend((start + offset) % n for offset in range(block_length))
            indices = indices[:n]
            sampled_simple.extend(story_simple[index] for index in indices)
            sampled_multi.extend(story_multi[index] for index in indices)
        deltas.append(
            mean_story_macro(sampled_multi, "pred")
            - mean_story_macro(sampled_simple, "pred")
        )
    point = mean_story_macro(multi, "pred") - mean_story_macro(simple, "pred")
    return {
        "comparison": "GPT-4o-mini Multi-Agent minus Simple",
        "metric": "equal-weight mean-story macro F1",
        "delta": point,
        "ci_low": percentile(deltas, 0.025),
        "ci_high": percentile(deltas, 0.975),
        "bootstrap": "paired circular block bootstrap within story",
        "n_bootstrap": n_bootstrap,
        "block_length_clauses": block_length,
        "seed": seed,
    }


def main() -> None:
    root = Path(__file__).resolve().parent
    results = root / "results"
    test1 = json.loads((results / "test1_gpt-4o-mini_ABCD.json").read_text(encoding="utf-8"))
    test2 = json.loads((results / "test2_gpt-4o-mini_ABCD.json").read_text(encoding="utf-8"))

    specifications = [
        ("GPT-4o-mini Simple", test1, "pred"),
        ("GPT-4o-mini Multi-Agent", test2, "pred"),
        ("GPT-4o-mini Multi-Agent, pre-coordinator", test2, "wave12_pred"),
    ]
    all_detail: list[dict] = []
    summaries: list[dict] = []
    for name, records, prediction_key in specifications:
        detail, summary = rescore(name, records, prediction_key)
        all_detail.extend(detail)
        summaries.append(summary)

    write_csv(results / "paper_agent_per_story_label.csv", all_detail)
    write_csv(results / "paper_agent_summary.csv", summaries)
    comparison = paired_story_block_bootstrap(test1, test2)
    write_csv(results / "paper_agent_comparison.csv", [comparison])

    print("Primary paper metric: equal-weight mean of story-level macro F1")
    for row in summaries:
        print(
            f"{row['system']:<43} "
            f"mean-story={row['mean_story_macro_f1']:.3f}  "
            f"pooled={row['pooled_macro_f1']:.3f}  "
            + "  ".join(f"{story}={row[f'macro_f1_{story}']:.3f}" for story in STORIES)
        )
    print(
        f"Multi-Agent gain: {comparison['delta']:+.3f} "
        f"(95% block-bootstrap CI "
        f"[{comparison['ci_low']:+.3f}, {comparison['ci_high']:+.3f}])"
    )


if __name__ == "__main__":
    main()

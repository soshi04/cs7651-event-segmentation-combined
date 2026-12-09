"""Load and organize the Zacks et al. (2009) narrative event segmentation dataset."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

DIMENSIONS = ["Time", "SpaceNew", "ObjectNew", "CharacterNew", "Cause", "Goal"]


@dataclass
class Clause:
    clause_id: str
    story: str
    index: int  # 0-based index within the story
    text: str
    labels: dict[str, int]
    num_changes: int
    mean_predictability: float


def load_stories(data_path: str | Path = "data/Zacks2009-JEP-G-data.txt") -> dict[str, list[Clause]]:
    """Return a dict mapping story ID ('A', 'B', 'C', 'D') to ordered Clause objects."""
    stories: dict[str, list[Clause]] = {}
    with open(data_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            story = row["Story"].strip()
            stories.setdefault(story, [])
            idx = len(stories[story])
            labels = {dim: int(row[dim]) for dim in DIMENSIONS}
            clause = Clause(
                clause_id=row["Clause"].strip(),
                story=story,
                index=idx,
                text=row["Text"].strip(),
                labels=labels,
                num_changes=int(row["NumChanges"]),
                mean_predictability=float(row["MeanPredictability"]),
            )
            stories[story].append(clause)
    return stories

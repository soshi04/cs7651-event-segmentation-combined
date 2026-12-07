"""Hold the classifier fixed and change its cached text representation."""
import argparse
import csv
import io
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score
from sklearn.preprocessing import StandardScaler, normalize
from threadpoolctl import threadpool_limits


LABELS = ["Time", "SpaceNew", "ObjectNew", "CharacterNew", "Cause", "Goal"]


def read_cache(archive, name):
    with np.load(io.BytesIO(archive.read(name)), allow_pickle=False) as cache:
        return {k: cache[k] for k in cache.files}


def run(shared, archived, destination):
    with ZipFile(archived) as archive:
        with archive.open("source.tsv") as source, io.TextIOWrapper(source, encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream, delimiter="\t"))
        mini = read_cache(archive, "text_features.npz")
    ids = [r["Clause"] for r in rows]
    passages = np.array([r["Story"] for r in rows])
    y = np.array([[int(r[k]) for k in LABELS] for r in rows])
    assert len(set(ids)) == len(ids) == 757 and mini["ids"].tolist() == ids
    prefix = "HML text data/contextaware_outputs/embeddings/distilroberta_w"
    with ZipFile(shared) as archive:
        zero, three = [read_cache(archive, f"{prefix}{w}_correct_orig.npz") for w in (0, 3)]
    for cache in (zero, three):
        assert cache["clause_ids"].tolist() == ids and int(cache["n_truncated"]) == 0
    controls = []
    for i, r in enumerate(rows):
        start = 1 if i == 0 or passages[i] != passages[i - 1] else int(rows[i - 1]["PuncTBin"])
        controls.append([float(r[k]) for k in ("NumSyll", "PuncNBin", "PuncTBin")] +
                        [start, len(r["Text"].split())])
    controls = np.array(controls)
    arms = {
        "MiniLM": (mini["current"], mini["context"]),
        "DistilRoBERTa": (zero["cur"], three["full"]),
    }
    output = []
    with threadpool_limits(limits=1):
        for name, embeddings in arms.items():
            for passage in "ABCD":
                train, test = passages != passage, passages == passage
                scaler = StandardScaler().fit(controls[train])
                design = [np.clip(scaler.transform(controls), -5, 5) / np.sqrt(controls.shape[1])]
                design.extend(normalize(block - block[train].mean(axis=0)) for block in embeddings)
                X = np.column_stack(design)
                assert np.isfinite(X).all()
                for j, label in enumerate(LABELS):
                    model = LogisticRegression(C=1, class_weight="balanced", max_iter=2000)
                    model.fit(X[train], y[train, j])
                    p = model.predict_proba(X[test])[:, 1]
                    output.append([name, passage, label, average_precision_score(y[test, j], p),
                                   f1_score(y[test, j], p >= .5)])
    with destination.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["encoder", "held_out", "label", "AP", "F1"])
        writer.writerows(output)
    for name in arms:
        scores = [np.mean([r[3:5] for r in output if r[0:2] == [name, p]], axis=0) for p in "ABCD"]
        print(name, np.round(scores, 5).tolist(), "mean", np.round(np.mean(scores, axis=0), 5))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared", type=Path, default=Path("F:/OneDrive/Learn/GeorgiaTech/26Fall/CS7651/HML text data.zip"))
    parser.add_argument("--archive", type=Path, default=Path.home() / "Downloads/zacks_cross_story_classification.zip")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("matched_encoders.csv"))
    args = parser.parse_args()
    run(args.shared, args.archive, args.output)

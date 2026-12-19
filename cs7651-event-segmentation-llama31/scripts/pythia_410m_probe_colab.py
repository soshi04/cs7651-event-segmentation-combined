"""Fast Google Colab experiment: probe Pythia-410M across layers/checkpoints.

Paste this whole file into one Colab cell, or upload it and run:

    %run pythia_410m_probe_colab.py

The script mirrors the core Llama probing protocol in this repository:
  * concatenate each story and run the causal LM once per story;
  * mean-pool causal token states within each clause;
  * center on the training stories and L2-normalize each clause vector;
  * fit one class-balanced logistic probe per dimension;
  * evaluate with leave-one-story-out (LOPO) cross-validation;
  * report macro AP, ROC-AUC, and F1 at 0.5.

The configured checkpoints densely sample early training and then double in
spacing through the final checkpoint. Intermediate Pythia checkpoints are
Hugging Face revisions such as ``step16000``.
"""

from __future__ import annotations

import bisect
import gc
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
import time
from pathlib import Path


# ---------------------------------------------------------------------------
# 1. Colab configuration
# ---------------------------------------------------------------------------

MODEL_NAME = "EleutherAI/pythia-410m-deduped"

# Pythia provides step0, log-spaced early checkpoints through step512, and then
# a checkpoint every 1000 steps. This selection resolves rapid early learning
# while covering the complete training trajectory with only 13 model loads.
CHECKPOINTS = [
    0, 128, 256, 512, 1000, 2000, 4000, 8000,
    16000, 32000, 64000, 128000, 143000,
]
REVISIONS = [f"step{step}" for step in CHECKPOINTS]

N_LAYER_SAMPLES = 7       # embedding output + six transformer depths
RUN_CONTROL_TASK = True   # prevalence-matched lexical control from our Llama analysis
RANDOM_SEED = 42
OUTPUT_DIR = Path("pythia_410m_probe_results")

# If this path does not exist in Colab, an upload dialog will appear.
DATA_PATH = Path("Zacks2009-JEP-G-data.txt")

STORIES = ["A", "B", "C", "D"]
LABELS = ["Time", "SpaceNew", "ObjectNew", "CharacterNew", "Cause", "Goal"]
EXPECTED_COUNTS = {"A": 178, "B": 192, "C": 172, "D": 215}


# Install only when needed, so the file also works in an existing environment.
required = {
    "transformers": "transformers>=4.46,<5",
    "accelerate": "accelerate>=1.0",
    "pandas": "pandas>=2.0",
    "sklearn": "scikit-learn>=1.3",
    "matplotlib": "matplotlib>=3.7",
    "seaborn": "seaborn>=0.13",
}
missing = [package for module, package in required.items() if importlib.util.find_spec(module) is None]
if missing:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.preprocessing import normalize
from transformers import AutoModelForCausalLM, AutoTokenizer


def maybe_upload_data(path: Path) -> Path:
    """Open Colab's upload dialog when the dataset is not already present."""
    if path.exists():
        return path
    try:
        from google.colab import files
    except ImportError as exc:
        raise FileNotFoundError(
            f"Dataset not found at {path}. Set DATA_PATH to the tab-separated Zacks file."
        ) from exc
    print("Upload Zacks2009-JEP-G-data.txt (or an equivalent source.tsv).")
    uploaded = files.upload()
    if not uploaded:
        raise RuntimeError("No dataset uploaded.")
    candidate = Path(next(iter(uploaded)))
    print(f"Using {candidate}")
    return candidate


def load_source(path: Path) -> pd.DataFrame:
    src = pd.read_csv(path, sep="\t")
    required_cols = {"Story", "Clause", "Text", *LABELS}
    absent = sorted(required_cols - set(src.columns))
    if absent:
        raise ValueError(f"Dataset is missing columns: {absent}")
    src = pd.concat([src[src["Story"] == story] for story in STORIES], ignore_index=True)
    if len(src) != 757:
        raise ValueError(f"Expected 757 clauses, found {len(src)}")
    counts = src["Story"].value_counts().to_dict()
    if counts != EXPECTED_COUNTS:
        raise ValueError(f"Unexpected story counts: {counts}")
    return src


def align_story_clauses(clauses: list[str], tokenizer) -> tuple[list[int], list[tuple[int, int]]]:
    """Map clauses to exact token spans after tokenizing the full story once."""
    cleaned = [re.sub(r"\s+", " ", str(clause)).strip() for clause in clauses]
    pieces: list[str] = []
    char_spans: list[tuple[int, int]] = []
    cursor = 0
    for text in cleaned:
        if pieces:
            cursor += 1  # the joining space
        start = cursor
        pieces.append(text)
        cursor += len(text)
        char_spans.append((start, cursor))

    encoded = tokenizer(
        " ".join(pieces),
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    input_ids = encoded["input_ids"]
    offsets = encoded["offset_mapping"]
    token_ends = [end for _, end in offsets]

    spans: list[tuple[int, int]] = []
    previous_right = 0
    for char_left, char_right in char_spans:
        # GPT-NeoX BPE tokens may include the space immediately before a word.
        # bisect gives a candidate, then the loops enforce true character overlap.
        left = max(previous_right, bisect.bisect_right(token_ends, char_left))
        while left > previous_right and offsets[left - 1][1] > char_left:
            left -= 1
        right = left
        while right < len(offsets) and offsets[right][0] < char_right:
            right += 1
        if left >= right:
            raise ValueError(f"Empty token span for characters [{char_left}, {char_right})")
        spans.append((left, right))
        previous_right = right

    if spans[-1][1] != len(input_ids):
        raise ValueError(f"Token alignment ended at {spans[-1][1]} of {len(input_ids)} tokens")
    return input_ids, spans


@torch.inference_mode()
def extract_clause_means(
    model,
    tokenizer,
    src: pd.DataFrame,
    sampled_layers: list[int],
    device: str,
) -> np.ndarray:
    """Return [clause, sampled_layer, hidden] causal mean-pooled states."""
    n = len(src)
    hidden_size = int(model.config.hidden_size)
    states = np.empty((n, len(sampled_layers), hidden_size), dtype=np.float32)
    bos_id = tokenizer.bos_token_id
    if bos_id is None:
        bos_id = tokenizer.eos_token_id
    if bos_id is None:
        raise ValueError("Tokenizer has neither BOS nor EOS token")

    row = 0
    for story in STORIES:
        sub = src[src["Story"] == story].reset_index(drop=True)
        ids, spans = align_story_clauses(sub["Text"].astype(str).tolist(), tokenizer)
        sequence = torch.tensor([[bos_id] + ids], dtype=torch.long, device=device)
        max_positions = int(getattr(model.config, "max_position_embeddings", sequence.shape[1]))
        if sequence.shape[1] > max_positions:
            raise ValueError(
                f"Story {story} has {sequence.shape[1]} tokens, exceeding the model limit "
                f"of {max_positions}. A sliding causal extractor is needed."
            )

        output = model(input_ids=sequence, output_hidden_states=True, use_cache=False)
        # Drop the manually prepended BOS. Token k in this tensor sees only tokens <= k.
        hidden = [output.hidden_states[layer][0, 1:].float().cpu() for layer in sampled_layers]
        for left, right in spans:
            for layer_index, layer_states in enumerate(hidden):
                states[row, layer_index] = layer_states[left:right].mean(dim=0).numpy()
            row += 1
        print(f"  extracted story {story}: {len(sub)} clauses, {len(ids)} tokens")
        del output, hidden, sequence
        if device == "cuda":
            torch.cuda.empty_cache()

    if row != n:
        raise AssertionError(f"Extracted {row} of {n} clauses")
    return states


def build_prevalence_matched_control(src: pd.DataFrame, y: np.ndarray, seed: int = 42) -> np.ndarray:
    """Reproduce the Llama analysis's per-story lexical-onset control task."""
    first_words = []
    for text in src["Text"].astype(str):
        words = text.strip().lower().split()
        first_words.append(re.sub(r"[^a-z]+", "", words[0]) if words else "empty")

    stories = src["Story"].to_numpy()
    control = np.zeros_like(y)
    for label_index, label in enumerate(LABELS):
        scores = np.array([
            int(hashlib.sha256(f"{seed}:{label}:word:{word}".encode()).hexdigest()[:8], 16)
            / 0xFFFFFFFF
            + 1e-6
            * int(hashlib.sha256(f"{seed}:{label}:row:{i}".encode()).hexdigest()[:8], 16)
            / 0xFFFFFFFF
            for i, word in enumerate(first_words)
        ])
        for story in STORIES:
            indices = np.flatnonzero(stories == story)
            positive_count = int(y[indices, label_index].sum())
            chosen = indices[np.argsort(-scores[indices])[:positive_count]]
            control[chosen, label_index] = 1
    return control


def evaluate_layer_lopo(
    X: np.ndarray,
    y: np.ndarray,
    stories: np.ndarray,
    revision: str,
    layer: int,
    target_type: str,
) -> list[dict]:
    """Four held-out-story folds x six labels for one representation layer."""
    rows: list[dict] = []
    for held_out in STORIES:
        train = stories != held_out
        test = stories == held_out

        # This exactly matches the embedding preprocessing in make_blocks() from
        # run_llama31_analysis.py: training-mean centering, then row L2 normalization.
        train_mean = X[train].mean(axis=0)
        X_train = normalize(X[train] - train_mean)
        X_test = normalize(X[test] - train_mean)

        for label_index, label in enumerate(LABELS):
            probe = LogisticRegression(
                C=1.0,
                class_weight="balanced",
                max_iter=2000,
                random_state=RANDOM_SEED,
            )
            probe.fit(X_train, y[train, label_index])
            probability = probe.predict_proba(X_test)[:, 1]
            truth = y[test, label_index]
            rows.append({
                "model": MODEL_NAME,
                "revision": revision,
                "training_step": int(revision.replace("step", "")),
                "layer": layer,
                "target_type": target_type,
                "test_story": held_out,
                "label": label,
                "ap": float(average_precision_score(truth, probability)),
                "roc_auc": float(roc_auc_score(truth, probability)),
                "f1_05": float(f1_score(truth, probability >= 0.5, zero_division=0)),
            })
    return rows


def summarize_folds(folds: pd.DataFrame) -> pd.DataFrame:
    # Equal weight for every label within each story, then equal weight for stories.
    story_macro = (
        folds.groupby(["revision", "training_step", "layer", "target_type", "test_story"], as_index=False)
        [["ap", "roc_auc", "f1_05"]]
        .mean()
    )
    summary = (
        story_macro.groupby(["revision", "training_step", "layer", "target_type"], as_index=False)
        [["ap", "roc_auc", "f1_05"]]
        .mean()
        .rename(columns={
            "ap": "mean_story_macro_AP",
            "roc_auc": "mean_story_macro_AUC",
            "f1_05": "mean_story_macro_F1_05",
        })
    )
    return summary


def make_plots(summary: pd.DataFrame, output_dir: Path) -> None:
    real = summary[summary["target_type"] == "event_labels"].copy()
    sns.set_theme(style="whitegrid", context="talk")
    fig, ax = plt.subplots(figsize=(9, 5.5))
    sns.lineplot(
        data=real,
        x="layer",
        y="mean_story_macro_AP",
        hue="revision",
        marker="o",
        ax=ax,
    )
    ax.set(title="Pythia-410M event information across depth", ylabel="LOPO macro AP")
    fig.tight_layout()
    fig.savefig(output_dir / "pythia_410m_layer_ap.png", dpi=180)
    plt.show()

    if real["revision"].nunique() > 1:
        best = real.loc[real.groupby("revision")["mean_story_macro_AP"].idxmax()].sort_values("training_step")
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(best["training_step"], best["mean_story_macro_AP"], marker="o")
        ax.set(
            title="Best-layer event information over Pythia training",
            xlabel="Training step",
            ylabel="Best-layer LOPO macro AP",
        )
        ax.set_xscale("log")
        fig.tight_layout()
        fig.savefig(output_dir / "pythia_410m_training_ap.png", dpi=180)
        plt.show()


def main() -> None:
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    output_dir = OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    source_path = maybe_upload_data(DATA_PATH)
    src = load_source(source_path)
    y = src[LABELS].to_numpy(dtype=int)
    y_control = build_prevalence_matched_control(src, y, seed=RANDOM_SEED)
    stories = src["Story"].to_numpy()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    print(f"Device: {device}; revisions: {REVISIONS}")

    all_fold_rows: list[dict] = []
    metadata: list[dict] = []
    start_time = time.time()

    for revision in REVISIONS:
        checkpoint_start = time.time()
        print(f"\nLoading {MODEL_NAME} @ {revision}")
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, revision=revision, use_fast=True)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            revision=revision,
            torch_dtype=dtype,
        ).to(device).eval()

        final_layer = int(model.config.num_hidden_layers)
        sampled_layers = sorted(set(np.linspace(0, final_layer, N_LAYER_SAMPLES).round().astype(int).tolist()))
        print(f"Sampling hidden-state layers {sampled_layers} (0 is the embedding output)")
        states = extract_clause_means(model, tokenizer, src, sampled_layers, device)

        for layer_index, layer in enumerate(sampled_layers):
            X = states[:, layer_index]
            all_fold_rows.extend(evaluate_layer_lopo(
                X, y, stories, revision, layer, "event_labels"
            ))
            if RUN_CONTROL_TASK:
                all_fold_rows.extend(evaluate_layer_lopo(
                    X, y_control, stories, revision, layer, "lexical_control"
                ))
            print(f"  probed layer {layer}")

        metadata.append({
            "model": MODEL_NAME,
            "revision": revision,
            "num_transformer_layers": final_layer,
            "hidden_size": int(model.config.hidden_size),
            "sampled_layers": sampled_layers,
            "n_clauses": len(src),
            "elapsed_seconds": round(time.time() - checkpoint_start, 1),
        })
        del states, model, tokenizer
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    folds = pd.DataFrame(all_fold_rows)
    summary = summarize_folds(folds)

    if RUN_CONTROL_TASK:
        real = summary[summary["target_type"] == "event_labels"].drop(columns="target_type")
        ctrl = summary[summary["target_type"] == "lexical_control"].drop(columns="target_type")
        key = ["revision", "training_step", "layer"]
        comparison = real.merge(ctrl, on=key, suffixes=("", "_control"), validate="one_to_one")
        comparison["selectivity_AP"] = (
            comparison["mean_story_macro_AP"] - comparison["mean_story_macro_AP_control"]
        )
        comparison["selectivity_AUC"] = (
            comparison["mean_story_macro_AUC"] - comparison["mean_story_macro_AUC_control"]
        )
        comparison["selectivity_F1_05"] = (
            comparison["mean_story_macro_F1_05"] - comparison["mean_story_macro_F1_05_control"]
        )
        comparison.to_csv(output_dir / "pythia_410m_probe_comparison.csv", index=False)

    per_label = (
        folds.groupby(["revision", "training_step", "layer", "target_type", "label"], as_index=False)
        [["ap", "roc_auc", "f1_05"]]
        .mean()
    )
    folds.to_csv(output_dir / "pythia_410m_probe_folds.csv", index=False)
    summary.to_csv(output_dir / "pythia_410m_probe_summary.csv", index=False)
    per_label.to_csv(output_dir / "pythia_410m_probe_per_label.csv", index=False)
    (output_dir / "pythia_410m_probe_meta.json").write_text(
        json.dumps({
            "settings": {
                "model": MODEL_NAME,
                "revisions": REVISIONS,
                "checkpoints": CHECKPOINTS,
                "n_layer_samples": N_LAYER_SAMPLES,
                "run_control_task": RUN_CONTROL_TASK,
                "seed": RANDOM_SEED,
            },
            "checkpoints": metadata,
            "total_elapsed_seconds": round(time.time() - start_time, 1),
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    make_plots(summary, output_dir)

    real_summary = summary[summary["target_type"] == "event_labels"]
    best = real_summary.loc[
        real_summary.groupby("revision")["mean_story_macro_AP"].idxmax()
    ].sort_values("training_step")
    print("\nBest layer at each checkpoint:")
    print(best[[
        "revision", "layer", "mean_story_macro_AP",
        "mean_story_macro_AUC", "mean_story_macro_F1_05",
    ]].round(4).to_string(index=False))
    print(f"\nSaved results to {output_dir.resolve()}")

    # One-click download in Colab.
    try:
        from google.colab import files
        import shutil
        archive = shutil.make_archive("pythia_410m_probe_results", "zip", output_dir)
        files.download(archive)
    except ImportError:
        pass


if __name__ == "__main__":
    main()

"""Google Colab: low-level narrative information in Pythia-410M embeddings.

Upload this file to Colab and run:

    %run pythia_410m_lowlevel_colab.py

The only required input is Zacks2009-JEP-G-data.txt.  The script evaluates the
same 13 Pythia checkpoints used by the event-probing experiment and asks four
deliberately low-level questions at seven evenly spaced network depths:

  A. Can a linear probe recover Pythia's own clause surprisal?  (LOPO Spearman)
  B. Can a linear probe recover normalized narrative position? (LOPO Spearman)
  C. Can the change in state detect sentence boundaries?       (LOPO ROC-AUC)
  D. Does embedding distance track narrative distance after controlling for
     TF-IDF distance and clause-length difference?              (partial RSA)

All predictive analyses use leave-one-story-out (LOPO) evaluation.  Ridge
regularization is selected using only the three training stories.  The output
contains tidy CSV files, metadata, and a 2x2 Figure 3 draft in PDF and PNG.
"""

from __future__ import annotations

import bisect
import gc
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path


# ---------------------------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------------------------

MODEL_NAME = "EleutherAI/pythia-410m-deduped"
CHECKPOINTS = [
    0, 128, 256, 512, 1000, 2000, 4000, 8000,
    16000, 32000, 64000, 128000, 143000,
]
REVISIONS = [f"step{step}" for step in CHECKPOINTS]

N_LAYER_SAMPLES = 7  # embedding output + six evenly spaced transformer depths
RIDGE_ALPHAS = [0.1, 1.0, 10.0, 100.0, 1000.0]
RANDOM_SEED = 42
DATA_PATH = Path("Zacks2009-JEP-G-data.txt")
OUTPUT_DIR = Path("pythia_410m_lowlevel_results")

STORIES = ["A", "B", "C", "D"]
EXPECTED_COUNTS = {"A": 178, "B": 192, "C": 172, "D": 215}


# Install only missing packages so the file works both in Colab and locally.
required_packages = {
    "transformers": "transformers>=4.46,<5",
    "accelerate": "accelerate>=1.0",
    "pandas": "pandas>=2.0",
    "sklearn": "scikit-learn>=1.3",
    "scipy": "scipy>=1.10",
    "matplotlib": "matplotlib>=3.7",
    "seaborn": "seaborn>=0.13",
}
missing = [pkg for module, pkg in required_packages.items() if importlib.util.find_spec(module) is None]
if missing:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn.functional as F
from scipy.stats import rankdata, spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, roc_auc_score
from sklearn.metrics.pairwise import cosine_distances
from sklearn.preprocessing import normalize
from transformers import AutoModelForCausalLM, AutoTokenizer


# ---------------------------------------------------------------------------
# 2. Data and token alignment
# ---------------------------------------------------------------------------

def maybe_upload_data(path: Path) -> Path:
    if path.exists():
        return path
    try:
        from google.colab import files
    except ImportError as exc:
        raise FileNotFoundError(
            f"Dataset not found at {path}. Set DATA_PATH to Zacks2009-JEP-G-data.txt."
        ) from exc
    print("Upload Zacks2009-JEP-G-data.txt")
    uploaded = files.upload()
    if not uploaded:
        raise RuntimeError("No dataset uploaded")
    candidate = Path(next(iter(uploaded)))
    print(f"Using {candidate}")
    return candidate


def load_source(path: Path) -> pd.DataFrame:
    src = pd.read_csv(path, sep="\t")
    needed = {"Story", "Clause", "Text", "NumSyll", "PuncNBin", "PuncTBin"}
    absent = sorted(needed - set(src.columns))
    if absent:
        raise ValueError(f"Dataset is missing columns: {absent}")
    src = pd.concat([src[src["Story"] == story] for story in STORIES], ignore_index=True)
    if len(src) != 757:
        raise ValueError(f"Expected 757 clauses, found {len(src)}")
    counts = src["Story"].value_counts().to_dict()
    if counts != EXPECTED_COUNTS:
        raise ValueError(f"Unexpected story counts: {counts}")

    src["word_count"] = src["Text"].astype(str).str.split().str.len().astype(float)
    src["story_index"] = src.groupby("Story").cumcount().astype(int)
    story_n = src.groupby("Story")["Clause"].transform("count").astype(float)
    src["relative_position"] = src["story_index"] / np.maximum(story_n - 1.0, 1.0)
    # A clause starts a sentence when the preceding clause ended one.  The first
    # clause in each story is marked as a start but excluded from delta analyses.
    src["starts_sentence"] = (
        src.groupby("Story")["PuncTBin"].shift(1).fillna(1).astype(int)
    )
    return src


def align_story_clauses(clauses: list[str], tokenizer) -> tuple[list[int], list[tuple[int, int]]]:
    """Map clauses to exact token spans after tokenizing a complete story once."""
    cleaned = [re.sub(r"\s+", " ", str(clause)).strip() for clause in clauses]
    pieces: list[str] = []
    char_spans: list[tuple[int, int]] = []
    cursor = 0
    for text in cleaned:
        if pieces:
            cursor += 1
        start = cursor
        pieces.append(text)
        cursor += len(text)
        char_spans.append((start, cursor))

    encoded = tokenizer(
        " ".join(pieces), add_special_tokens=False, return_offsets_mapping=True
    )
    input_ids = encoded["input_ids"]
    offsets = encoded["offset_mapping"]
    token_ends = [end for _, end in offsets]

    spans: list[tuple[int, int]] = []
    previous_right = 0
    for char_left, char_right in char_spans:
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
        raise ValueError(f"Alignment ended at token {spans[-1][1]} of {len(input_ids)}")
    return input_ids, spans


@torch.inference_mode()
def extract_states_and_surprisal(
    model,
    tokenizer,
    src: pd.DataFrame,
    sampled_layers: list[int],
    device: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Return clause-mean hidden states and mean token NLL for every clause."""
    n = len(src)
    hidden_size = int(model.config.hidden_size)
    states = np.empty((n, len(sampled_layers), hidden_size), dtype=np.float32)
    surprisal = np.empty(n, dtype=np.float32)
    bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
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
                f"Story {story} has {sequence.shape[1]} tokens but the model limit is {max_positions}"
            )

        output = model(input_ids=sequence, output_hidden_states=True, use_cache=False)
        # losses[k] is the NLL assigned to story token k, including token 0
        # predicted from the manually prepended BOS state.
        losses = F.cross_entropy(
            output.logits[0, :-1].float(), sequence[0, 1:], reduction="none"
        ).cpu()
        hidden = [output.hidden_states[layer][0, 1:].float().cpu() for layer in sampled_layers]

        for left, right in spans:
            for layer_index, layer_states in enumerate(hidden):
                states[row, layer_index] = layer_states[left:right].mean(dim=0).numpy()
            surprisal[row] = float(losses[left:right].mean())
            row += 1

        print(f"  extracted {story}: {len(sub)} clauses, {len(ids)} tokens")
        del output, hidden, losses, sequence
        if device == "cuda":
            torch.cuda.empty_cache()

    if row != n:
        raise AssertionError(f"Extracted {row} of {n} clauses")
    return states, surprisal


# ---------------------------------------------------------------------------
# 3. LOPO prediction and representational similarity
# ---------------------------------------------------------------------------

def center_and_normalize(X_train: np.ndarray, X_test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    train_mean = X_train.mean(axis=0)
    return normalize(X_train - train_mean), normalize(X_test - train_mean)


def nested_ridge_lopo(
    X: np.ndarray,
    y: np.ndarray,
    stories: np.ndarray,
    target: str,
) -> list[dict]:
    """Predict a continuous target; choose ridge alpha inside each outer fold."""
    rows: list[dict] = []
    for held_out in STORIES:
        train_idx = np.flatnonzero(stories != held_out)
        test_idx = np.flatnonzero(stories == held_out)
        X_train, X_test = center_and_normalize(X[train_idx], X[test_idx])

        y_train = y[train_idx].astype(float)
        y_test = y[test_idx].astype(float)
        y_mean = float(y_train.mean())
        y_sd = float(y_train.std()) or 1.0
        y_train_z = (y_train - y_mean) / y_sd

        train_groups = stories[train_idx]
        inner_splits = []
        for validation_story in sorted(set(train_groups)):
            inner_train = np.flatnonzero(train_groups != validation_story)
            inner_valid = np.flatnonzero(train_groups == validation_story)
            inner_splits.append((inner_train, inner_valid))

        model = RidgeCV(alphas=RIDGE_ALPHAS, cv=inner_splits, scoring="neg_mean_squared_error")
        model.fit(X_train, y_train_z)
        prediction = model.predict(X_test) * y_sd + y_mean
        rho = float(spearmanr(y_test, prediction).statistic)
        rows.append({
            "target": target,
            "metric": "spearman_rho",
            "test_story": held_out,
            "value": rho,
            "mae": float(mean_absolute_error(y_test, prediction)),
            "ridge_alpha": float(model.alpha_),
        })
    return rows


def boundary_lopo(
    X: np.ndarray,
    src: pd.DataFrame,
    stories: np.ndarray,
) -> list[dict]:
    """Predict sentence starts from the change between consecutive clause states."""
    delta = np.zeros_like(X)
    valid = np.ones(len(src), dtype=bool)
    for story in STORIES:
        idx = np.flatnonzero(stories == story)
        valid[idx[0]] = False
        delta[idx[1:]] = X[idx[1:]] - X[idx[:-1]]

    y = src["starts_sentence"].to_numpy(dtype=int)
    rows: list[dict] = []
    for held_out in STORIES:
        train_idx = np.flatnonzero((stories != held_out) & valid)
        test_idx = np.flatnonzero((stories == held_out) & valid)
        X_train, X_test = center_and_normalize(delta[train_idx], delta[test_idx])
        probe = LogisticRegression(
            C=1.0, class_weight="balanced", max_iter=2000, random_state=RANDOM_SEED
        )
        probe.fit(X_train, y[train_idx])
        probability = probe.predict_proba(X_test)[:, 1]
        rows.append({
            "target": "sentence_boundary_from_delta",
            "metric": "roc_auc",
            "test_story": held_out,
            "value": float(roc_auc_score(y[test_idx], probability)),
            "mae": np.nan,
            "ridge_alpha": np.nan,
        })
    return rows


def partial_spearman(x: np.ndarray, y: np.ndarray, controls: np.ndarray) -> float:
    """Spearman correlation after linearly residualizing ranked controls."""
    rx = rankdata(x).astype(float)
    ry = rankdata(y).astype(float)
    rc = np.column_stack([rankdata(controls[:, j]) for j in range(controls.shape[1])])
    design = np.column_stack([np.ones(len(x)), rc])
    resid_x = rx - design @ np.linalg.lstsq(design, rx, rcond=None)[0]
    resid_y = ry - design @ np.linalg.lstsq(design, ry, rcond=None)[0]
    return float(np.corrcoef(resid_x, resid_y)[0, 1])


def continuity_rsa(
    X: np.ndarray,
    src: pd.DataFrame,
    stories: np.ndarray,
    lexical_distance: np.ndarray,
) -> list[dict]:
    """Relate embedding distance to narrative distance within each story."""
    rows: list[dict] = []
    positions = src["relative_position"].to_numpy(dtype=float)
    lengths = src["word_count"].to_numpy(dtype=float)

    for story in STORIES:
        idx = np.flatnonzero(stories == story)
        # Story centering removes the uninteresting between-story offset.
        X_story = normalize(X[idx] - X[idx].mean(axis=0))
        embedding_rdm = cosine_distances(X_story)
        order_rdm = np.abs(positions[idx, None] - positions[None, idx])
        length_rdm = np.abs(lengths[idx, None] - lengths[None, idx])
        lexical_rdm = lexical_distance[np.ix_(idx, idx)]
        upper = np.triu_indices(len(idx), k=1)

        emb = embedding_rdm[upper]
        order = order_rdm[upper]
        controls = np.column_stack([lexical_rdm[upper], length_rdm[upper]])
        raw_rho = float(spearmanr(emb, order).statistic)
        adjusted_rho = partial_spearman(emb, order, controls)
        rows.append({
            "target": "narrative_distance_partial_rsa",
            "metric": "partial_spearman_rho",
            "test_story": story,
            "value": adjusted_rho,
            "raw_rsa_rho": raw_rho,
            "mae": np.nan,
            "ridge_alpha": np.nan,
        })
    return rows


# ---------------------------------------------------------------------------
# 4. Output and plotting
# ---------------------------------------------------------------------------

def summarize(raw: pd.DataFrame) -> pd.DataFrame:
    """Equal-weight mean over the four stories, retaining story-level SD."""
    return (
        raw.groupby(["revision", "training_step", "layer", "depth_fraction", "target", "metric"], as_index=False)
        .agg(mean_value=("value", "mean"), story_sd=("value", "std"), n_stories=("value", "count"))
    )


def make_figure(summary: pd.DataFrame, output_dir: Path) -> None:
    sns.set_theme(style="whitegrid", context="paper")
    panels = [
        ("pythia_clause_surprisal", "A  Own-surprisal decodability", "LOPO Spearman $\\rho$"),
        ("relative_narrative_position", "B  Narrative-position decodability", "LOPO Spearman $\\rho$"),
        ("sentence_boundary_from_delta", "C  Sentence-boundary sensitivity", "LOPO ROC-AUC"),
        ("narrative_distance_partial_rsa", "D  Local continuity beyond lexical overlap", "Partial RSA $\\rho$"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.2), sharex=True)
    palette = sns.color_palette("viridis", n_colors=N_LAYER_SAMPLES)
    all_layers = sorted(summary["layer"].unique())
    layer_colors = {layer: palette[i] for i, layer in enumerate(all_layers)}

    for ax, (target, title, ylabel) in zip(axes.flat, panels):
        sub = summary[summary["target"] == target].sort_values(["layer", "training_step"])
        for layer, group in sub.groupby("layer"):
            ax.plot(
                group["training_step"], group["mean_value"], marker="o", markersize=2.8,
                linewidth=1.15, color=layer_colors[layer], label=f"L{int(layer)}",
            )
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.set_xscale("symlog", linthresh=128, linscale=0.7)
        ax.axhline(0.5 if target == "sentence_boundary_from_delta" else 0.0,
                   color="#7B8794", linewidth=0.7, linestyle="--", zorder=0)
        ax.grid(True, color="#E6EBF0", linewidth=0.6)

    ticks = [0, 128, 512, 1000, 4000, 16000, 64000, 143000]
    tick_labels = ["0", "128", "512", "1k", "4k", "16k", "64k", "143k"]
    for ax in axes[-1]:
        ax.set_xlabel("Pythia pretraining checkpoint (steps)")
    for ax in axes.flat:
        ax.set_xticks(ticks, tick_labels, rotation=0)
        ax.tick_params(axis="both", labelsize=7)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, title="Hidden-state layer", ncol=len(labels),
               loc="upper center", bbox_to_anchor=(0.5, 1.01), frameon=False,
               fontsize=7, title_fontsize=7)
    fig.suptitle("Low-level narrative information in Pythia-410M", y=1.055,
                 fontsize=11, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(output_dir / "figure3_pythia_lowlevel.pdf", bbox_inches="tight")
    fig.savefig(output_dir / "figure3_pythia_lowlevel.png", dpi=300, bbox_inches="tight")
    plt.show()


def main() -> None:
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    source_path = maybe_upload_data(DATA_PATH)
    src = load_source(source_path)
    stories = src["Story"].to_numpy()

    # Fixed lexical geometry used only as a nuisance variable in partial RSA.
    tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=5000)
    lexical_features = tfidf.fit_transform(src["Text"].astype(str))
    lexical_distance = cosine_distances(lexical_features)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    print(f"Device: {device}")
    if device != "cuda":
        print("Warning: enable a GPU runtime in Colab; CPU execution will be slow.")

    raw_rows: list[dict] = []
    surprisal_rows: list[dict] = []
    metadata: list[dict] = []
    experiment_start = time.time()

    for revision, step in zip(REVISIONS, CHECKPOINTS):
        checkpoint_start = time.time()
        print(f"\nLoading {MODEL_NAME} @ {revision}")
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, revision=revision, use_fast=True)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME, revision=revision, torch_dtype=dtype, low_cpu_mem_usage=True
        ).to(device).eval()

        final_layer = int(model.config.num_hidden_layers)
        sampled_layers = sorted(set(
            np.linspace(0, final_layer, N_LAYER_SAMPLES).round().astype(int).tolist()
        ))
        print(f"Sampling layers {sampled_layers}; 0 is the embedding output")
        states, clause_surprisal = extract_states_and_surprisal(
            model, tokenizer, src, sampled_layers, device
        )

        for i, row in src.iterrows():
            surprisal_rows.append({
                "revision": revision, "training_step": step,
                "story": row["Story"], "clause": row["Clause"],
                "pythia_mean_token_nll": float(clause_surprisal[i]),
            })

        for layer_index, layer in enumerate(sampled_layers):
            X = states[:, layer_index]
            layer_rows: list[dict] = []
            layer_rows.extend(nested_ridge_lopo(
                X, clause_surprisal, stories, "pythia_clause_surprisal"
            ))
            layer_rows.extend(nested_ridge_lopo(
                X, src["relative_position"].to_numpy(dtype=float), stories,
                "relative_narrative_position",
            ))
            layer_rows.extend(boundary_lopo(X, src, stories))
            layer_rows.extend(continuity_rsa(X, src, stories, lexical_distance))

            for result in layer_rows:
                result.update({
                    "model": MODEL_NAME,
                    "revision": revision,
                    "training_step": step,
                    "layer": layer,
                    "depth_fraction": layer / final_layer,
                })
                raw_rows.append(result)
            print(f"  analyzed layer {layer}")

        metadata.append({
            "revision": revision,
            "training_step": step,
            "num_transformer_layers": final_layer,
            "hidden_size": int(model.config.hidden_size),
            "sampled_layers": sampled_layers,
            "elapsed_seconds": round(time.time() - checkpoint_start, 1),
        })
        del states, clause_surprisal, model, tokenizer
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    raw = pd.DataFrame(raw_rows)
    summary = summarize(raw)
    raw.to_csv(OUTPUT_DIR / "pythia_lowlevel_story_results.csv", index=False)
    summary.to_csv(OUTPUT_DIR / "pythia_lowlevel_summary.csv", index=False)
    pd.DataFrame(surprisal_rows).to_csv(
        OUTPUT_DIR / "pythia_clause_surprisal_by_checkpoint.csv", index=False
    )
    (OUTPUT_DIR / "pythia_lowlevel_meta.json").write_text(
        json.dumps({
            "model": MODEL_NAME,
            "checkpoints": CHECKPOINTS,
            "n_layer_samples": N_LAYER_SAMPLES,
            "ridge_alphas": RIDGE_ALPHAS,
            "seed": RANDOM_SEED,
            "analyses": {
                "surprisal": "Nested-ridge LOPO prediction of same-checkpoint Pythia mean token NLL",
                "position": "Nested-ridge LOPO prediction of normalized within-story clause position",
                "boundary": "LOPO logistic prediction of sentence start from consecutive-state delta",
                "continuity": "Within-story partial RSA controlling TF-IDF and word-count distance",
            },
            "runs": metadata,
            "total_elapsed_seconds": round(time.time() - experiment_start, 1),
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    make_figure(summary, OUTPUT_DIR)

    final = summary[summary["training_step"] == max(CHECKPOINTS)]
    best = final.loc[final.groupby("target")["mean_value"].idxmax()]
    print("\nBest final-checkpoint layer for each analysis:")
    print(best[["target", "layer", "metric", "mean_value", "story_sd"]].round(4).to_string(index=False))
    print(f"\nSaved outputs to {OUTPUT_DIR.resolve()}")

    try:
        from google.colab import files
        archive = shutil.make_archive("pythia_410m_lowlevel_results", "zip", OUTPUT_DIR)
        files.download(archive)
    except ImportError:
        pass


if __name__ == "__main__":
    main()

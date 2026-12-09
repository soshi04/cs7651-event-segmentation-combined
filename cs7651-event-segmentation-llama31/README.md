# CS 7651 — Event Segmentation Baselines, Meta-Llama-3.1-8B Probing & Human Predictability

Georgia Tech **CS 7651: Human & Machine Learning (Fall 2026)** — reproducible code, verified 4-passage Leave-One-Passage-Out (LOPO) results, and 300-DPI figures for our narrative situation-change analyses on Zacks et al. (2009) (757 clauses across Passages A–D).

> **Note on large cached activations**: The 112 MB float16 hidden-state archive (`llama31_8b_hidden_and_shifts.npz`) exceeds GitHub's 100 MB file limit and is shared via the team Google Drive. It can also be regenerated directly on PACE H100 GPUs with `scripts/pace_llama31_extract.py`.

## Key Results (4-Passage LOPO, 757 Clauses)

Macro metrics are computed per label on each held-out passage (A, B, C, D), averaged equally across all 6 dimensions (`Time`, `SpaceNew`, `ObjectNew`, `CharacterNew`, `Cause`, `Goal`), then averaged equally across the 4 passages.

| Model | Macro F1 (@0.5) | Macro AP | Macro ROC-AUC |
|---|---:|---:|---:|
| Structure only (5 surface cues) | 0.370 | 0.315 | 0.655 |
| Llama-3.1-8B-Instruct Zero-Shot (`full`) | 0.477 | 0.507 | 0.759 |
| Llama-3.1-8B-Instruct Zero-Shot (`w=3`) | 0.528 | 0.547 | 0.801 |
| MiniLM + Structure (baseline) | 0.556 | 0.602 | 0.849 |
| MiniLM + GPT-2 Surprisal | 0.557 | 0.604 | 0.850 |
| MiniLM + WavLM Synthetic Audio | 0.570 | 0.608 | 0.856 |
| DistilRoBERTa + Structure (matched, 4/4 stories) | 0.599 | 0.656 | 0.871 |
| MiniLM + Llama-3.1 Zero-Shot | 0.622 | 0.682 | 0.881 |
| Llama-3.1-8B Nested-Layer Probe | 0.683 | 0.753 | 0.914 |
| Llama-3.1-8B Single-Layer Probe (`h_mean`, L12) | **0.702** | 0.763 | 0.911 |
| Llama-3.1-8B Multi-Layer Probe (`L16/L20`) | 0.682 | 0.769 | 0.915 |
| **Hybrid: Llama-3.1 Probe + Zero-Shot** | 0.688 | **0.777** | **0.918** |

### Highlights
- **Inverted-U Layer Depth & Matched Selectivity**: Linear probes on `NousResearch/Meta-Llama-3.1-8B` peak mid-network at **Layer 12** (`0.702` F1 / `0.763` AP / `0.911` AUC), outperforming a strictly per-passage prevalence-matched lexical-onset control by **`+0.312` AP** (`+0.299` F1), then drop **`−7.7 pp` AP** at the final layer (L32).
- **Controlled-Context Zero-Shot (`13,626` prompts)**: Providing full causal story history hurts `Meta-Llama-3.1-8B-Instruct` zero-shot prompting across all 3 metrics relative to `w=3` local context (`F1 0.528 -> 0.477`, `AP 0.547 -> 0.507`, `AUC 0.801 -> 0.759`).
- **Zacks Exp. 4 Human Predictability (`n=32`)**: Held-out LOPO Ridge improves from Structure (`ρ = 0.322`) and GPT-2 surprisal (`ρ = 0.416`) to **`ρ = 0.637` (MAE `0.553`)** using Llama-3.1 hidden states + surprisal + strictly prior-only semantic continuation surprise (`0/753` truncated prefixes, fixed 12-word cap).

## Repository Structure
- `scripts/`: PACE H100 extraction & SLURM scripts (`pace_llama31_extract.py`, `pace_llama31_zeroshot.py`), unified LOPO analysis (`run_llama31_analysis.py`), local baseline ablations (`run_surprisal_ablation.py`, `compare_encoders.py`), and figure generator (`generate_llama31_figures.py`).
- `results/llama31_analysis/`: All unified leaderboard, layer-probing selectivity, per-label F1/AP/AUC, nested layer choice, Exp. 4 LOPO Ridge, and 2000-block-bootstrap OLS CSVs.
- `results/pace_llama_out/`: Per-clause causal surprisal/continuation signals, 13,626 zero-shot log-odds, and run metadata JSONs.
- `results/local_ablation/`: Lightweight baseline, GPT-2 surprisal, sentence-start stratification, and `NumChanges` breakdown CSVs.
- `figures/`: Publication-grade 300-DPI PNGs.

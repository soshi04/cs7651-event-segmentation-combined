# CS 7651 final project — combined repositories

Code and results for the team project **Do We Need LLMs to Segment Events?
Multi-Dimensional Shift Detection, Lightweight Baselines, and Interpretability**
(abstract: `courseproject/data/HML_Abstract.pdf`).

## Overview

All three projects work on the same task. The dataset is Zacks et al. (2009): four
short narratives (passages A–D) split into 757 clauses. Each clause has six yes/no
labels marking whether the situation shifts in **Time**, **SpaceNew**, **ObjectNew**,
**CharacterNew**, **Cause** or **Goal**. Finding event boundaries becomes predicting
those six labels for every clause. Between them, the projects cover the abstract's
three parts: LLM agents, lightweight baselines, and interpretability.

| Folder | Question | Approach |
|---|---|---|
| `courseproject/` | Can LLM agents keep track of a situation along all six dimensions? | GPT-4o-mini: one prompt vs. a team of specialist agents |
| `cs7651-event-segmentation-llama31/` | What does a large open model encode, and how close do cheaper models get? | Probes on Llama-3.1-8B hidden states, zero-shot prompting, lightweight baselines |
| `event-segmentation-analyses/` | Which shifts come from shallow cues, and what do encoders miss? | Structural features, unsupervised segmentation, and geometry of encoder activations |

### `courseproject/`: LLM agents

Labels every clause with `gpt-4o-mini` (OpenAI API, structured JSON output), two ways:

- **Test 1, single pass** (`src/test1_simple.py`): one prompt per clause showing the
  previous five clauses, asking for all six labels at once. No memory, no tools.
- **Test 2, multi-agent** (`src/test2_multiagent.py`): one specialist agent per
  dimension, each carrying its own running state (focal character, current scene,
  active goals, …) from clause to clause. Character, Space, Object and Time go first;
  Cause and Goal then read their proposals from a shared blackboard; a coordinator
  makes the final call. Specialists also get spaCy grammar cues (`src/grammar.py`)
  and can call tools to search earlier parts of the story (`src/memory.py`).

`python run_experiments.py --stories A B C D` runs both; outputs are in `results/`.

On all 757 clauses, Test 2 raises macro F1 from 0.537 to 0.645 (+0.109, 95% CI
0.084–0.133), with the clearest gains on Time, SpaceNew, ObjectNew and CharacterNew.
Cause and Goal stay hardest for both (F1 under 0.5), and on those two Test 1 is right
on more individual clauses (McNemar test) even though Test 2's F1 is higher. The
coordinator adds almost nothing (0.644 without it).

### `cs7651-event-segmentation-llama31/`: probing Llama-3.1-8B vs. lightweight baselines

Every model is scored with leave-one-passage-out cross-validation: train on three
passages, test on the fourth.

- `scripts/pace_llama31_extract.py`, run on Georgia Tech's PACE GPU cluster through
  the `.sbatch` files, pulls per-layer hidden states and surprisal from Llama-3.1-8B.
- `scripts/pace_llama31_zeroshot.py` asks Llama-3.1-8B-Instruct for each label
  zero-shot (13,626 prompts) with different amounts of story context.
- `scripts/run_llama31_analysis.py` trains a linear probe on each layer and builds the
  leaderboard. `run_surprisal_ablation.py` and `compare_encoders.py` cover the
  baselines: five surface cues ("structure"), MiniLM sentence embeddings, GPT-2
  surprisal, WavLM on synthetic speech, and DistilRoBERTa.
- It also predicts the human predictability ratings from Zacks Experiment 4.

Results, averaged over the six labels and four held-out passages:

- A probe on layer 12 gets the best F1 (0.702; AP 0.763, AUC 0.911). Probe
  performance peaks mid-network and loses 7.7 points of AP by the last layer.
- Combining the probe with the zero-shot answers gives the best AP (0.777) and
  AUC (0.918).
- Cheaper models get part of the way: MiniLM + structure reaches AP 0.602, and the
  five surface cues alone 0.315.
- Zero-shot prompting does worse given the whole story than given the last three
  clauses (AP 0.507 vs. 0.547).
- Llama features predict human predictability ratings at ρ = 0.637, against 0.416
  for GPT-2 surprisal and 0.322 for surface cues.

The full leaderboard is in that folder's README; figures are in `figures/`.

### `event-segmentation-analyses/`: structural cues and encoder activations

Follow-up analyses built on the team's context-aware DistilRoBERTa and MiniLM models.
Those models were trained in a notebook (`contextaware.ipynb`) that isn't in any of
these repos; their out-of-fold predictions and saved activations are this project's
inputs. `./run_all.sh /path/to/data` runs every script.

- Re-scores every model on mean per-story average precision, with bootstrap
  intervals (`rescore.py`).
- Adds structural features about each clause's grammatical subject: does the clause
  start a sentence, is the subject a name, a pronoun or missing, and did that change
  from the previous clause (`structural.py`, `notebook_cells.py`). `probe.py` checks
  how much of this the encoder already represents.
- Splits each passage's activations into contiguous events with a left-to-right HMM
  that never sees the labels, then checks the boundaries against the human-labeled
  shifts, shuffled orderings, and sentence-start and clause-length controls
  (`segment*.py`). `cobweb.py` tries COBWEB/CLASSIT concept formation instead.
- Finds the direction each label takes in activation space and how added context
  changes it (`geometry.py`).
- Regresses human predictability on the shift labels, with block-bootstrap
  intervals (`predictability.py`).

Results:

- Structural features lift the joint context model's macro AP from 0.679 to 0.691.
  The overall interval includes zero, but the gains on Time, CharacterNew and Goal
  are above zero and show up in all four passages.
- The encoder represents the current clause's structure well (probe AUC 0.77–0.97),
  but most features describing the change from the previous clause sit near chance
  (0.48–0.65). That is the gap the structural features fill.
- Cause shifts track lower human predictability most strongly (ρ = −0.30), more than
  the total number of shifts in a clause (ρ = −0.14).

## Where each folder came from

Three team repositories, one top-level folder each, imported with their full
Git history (unsquashed subtree merges; every original commit ID is kept).

| Folder | Upstream | Imported commit | Upstream branch kept here as |
|---|---|---|---|
| `courseproject/` | https://github.com/TahaBinhuraib/courseproject | `e6941233` | `courseproject/main` |
| `cs7651-event-segmentation-llama31/` | https://github.com/WYI1223/cs7651-event-segmentation-llama31 | `c59dd268` | `cs7651-event-segmentation-llama31/main` |
| `event-segmentation-analyses/` | https://github.com/yterlas/event-segmentation-analyses | `c747d9b9` | `event-segmentation-analyses/master` |

Each folder's contents were verified identical (path, mode, blob hash) to the
listed upstream commit, which was also the upstream branch tip on 2026-12-09.
None of the upstreams had tags, other branches, Git LFS files, or submodules.
Upstream tags, if any appear later, go under `refs/tags/<folder>/`.

## Working with the history

Each project's original history is on its own branch, named as in the table above
(in a fresh clone, prefix it with `origin/`):

```bash
git log origin/courseproject/main          # a project's original history
git log -- courseproject/                  # changes made here, after the import
```

To bring in later commits from a project's upstream repo:

```bash
git subtree pull --prefix=courseproject https://github.com/TahaBinhuraib/courseproject.git main
```

## Not in this repository

These were never committed upstream (each project's `.gitignore` excludes them)
and must be supplied separately:

- `courseproject/.env` with `OPENAI_API_KEY`; the `results/cache/` API cache.
- `cs7651-event-segmentation-llama31`: `llama31_8b_hidden_and_shifts.npz`
  (112 MB; team Google Drive, or regenerate with `scripts/pace_llama31_extract.py`).
- `event-segmentation-analyses`: the input data directory, holding the dataset as
  `zacks_data.txt` plus `oof_predictions.csv` and the encoder activations (`.npz`
  files) from `contextaware.ipynb`.

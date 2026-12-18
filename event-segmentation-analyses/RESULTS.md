# Findings

Zacks et al. (2009), four narratives, 757 clauses, six binary situation dimensions.
Every model result is leave-one-story-out; every segmentation result is compared against a
null that preserves segment lengths and reshuffles their order. No boundary is chosen
using the labels it is then scored against.

## Score per story, not pooled

Pooling raw scores from four separately fitted fold models mixes four score scales.
Rescoring as the mean of per-story AP changes which conclusions hold.

| model | macro AP, per story | pooled |
|---|---|---|
| TF-IDF | 0.510 | 0.491 |
| MiniLM, clause only | 0.618 | 0.566 |
| DistilRoBERTa (w=0) | 0.677 | 0.641 |
| DistilRoBERTa (w=3) + structural | 0.691 | 0.646 |
| fine-tuned (w=3) | 0.728 | 0.708 |

The encoders beat TF-IDF on all six dimensions, Goal included: +0.081 for DistilRoBERTa
at w=0, CI [0.025, 0.140], improving in 4 of 4 stories, and +0.100 fine-tuned. Goal is
not the exception it appears to be under pooled scoring.

`per_story_ap_macro.csv`, `per_story_ap_all_models.csv`

## Context does not improve per-clause accuracy, and sometimes hurts

No context contrast has a confidence interval excluding zero in the positive direction.
Three are significantly negative: Time at −0.028 for nested-window selection, and Time
−0.113 and SpaceNew −0.116 in the per-dimension setup. Adding clauses of history to the
encoder does not help it label the current clause.

`context_contrasts_per_story.csv`

## The reason: the encoder reads the clause, not the transition

Probing the frozen activations for hand-built features, split by what the feature
describes:

| feature kind | AUC, clause only | AUC, with 3 clauses of context |
|---|---|---|
| current clause (6 features) | 0.773 to 0.933 | 0.747 to 0.972 |
| previous clause or transition (8 features) | 0.478 to 0.812 | 0.487 to 0.778 |

Whether the subject changed from the previous clause sits at 0.478 with no context and
0.487 with three clauses of it: chance either way. The information needed for a
transition judgement is not reaching the representation, which is why more context does
not help.

`encoder_redundancy_probe.csv`, `figures/encoder_redundancy_probe.png`

## Structural subject features add a little, consistently

Fourteen features tracking who the subject is and whether it changed, with the character
list built as each story unfolds so held-out text is never used. Gains over the same model
without them, all improving in 4 of 4 stories:

CharacterNew +0.031 [0.012, 0.053], Time +0.024 [0.008, 0.042], Goal +0.014 [0.001, 0.026].

Structural features alone are far worse than TF-IDF on most dimensions, but beat it on
CharacterNew by +0.111, which is expected since that label is close to a subject-change
rule.

`structural_contrasts.csv`, `figures/structural_feature_gains.png`

## Unsupervised segmentation finds real boundaries, and tracks different labels

Dynamic-programming segmentation of the activation trajectory, cosine kernel, 768
dimensions, K=20, no labels used at any stage:

| story | A | B | C | D |
|---|---|---|---|---|
| z | 3.87 | 5.27 | 2.25 | 0.71 |

Three of four stories at p < .05, mean z 3.02. Cosine clearly beats linear (mean 2.28) and
RBF adds nothing. Story D, the music lesson, is highly repetitive and fails under every
variant.

Where the boundaries land is the interesting part. Mean z of label elevation at boundary
clauses: NumChanges 3.01, Cause 2.95, Goal 2.92, CharacterNew 1.78, against SpaceNew 0.27,
Time 0.26, ObjectNew 0.20. That is close to the reverse of what the supervised classifiers
are best at, where SpaceNew and ObjectNew are the strongest dimensions. What the
representation segments on is not what it classifies best.

`kernel_pca.csv`, `segment_controls.csv`, `figures/z_vs_k.png`, `figures/by_label.png`

## COBWEB loses to the segmentation

Incremental concept formation at matched boundary counts reaches a best-per-story mean z
of 1.16 against 3.02, and only with a tuned acuity. It also revisits concepts constantly
(for example 110 switches with 107 revisits in story D), so the data does violate the
left-to-right model's no-return assumption even though that model wins.

`cobweb.csv`

## The six dimensions are not six separate things inside the model

Cosine between the learned concept directions: Goal and CharacterNew 0.77, Goal and Cause
0.60, SpaceNew and Cause 0.46. Time is near-orthogonal to everything (|r| ≤ 0.11). The
human annotations are far less correlated than that, so the model is collapsing
distinctions the annotation scheme keeps apart.

About 20 of 768 dimensions match or beat the full space on every label (SpaceNew 0.959 at
top-20 against 0.948 using all 768).

`geometry_direction_angles.csv`, `geometry_topk_dims.csv`

## Semantic distance predicts reading predictability only at wider context

Reproducing the published regression and then replacing its intervals with a moving-block
bootstrap, which respects the fact that neighbouring clauses are not independent:
semantic distance at one clause of context does not survive, β −0.077, block CI
[−0.120, +0.023]. At three clauses it does, β −0.208, block CI [−0.249, −0.127].
NumChanges and NumSyll survive at both.

`predictability_regression_robust_semdist_w1.csv`, `..._w3.csv`,
`figures/predictability_robust_intervals.png`

## Context makes Llama's situation model hold together

Taking Llama-3.1-8B-Instruct's six per-clause log-odds as a trajectory and asking how
blocky it is against the same clauses shuffled:

| context given | z, by story (A/B/C/D) |
|---|---|
| none | 3.1 / 6.2 / 4.2 / 3.7 |
| 3 clauses | 4.2 / 9.9 / 8.1 / 5.4 |
| whole story | 9.5 / 14.0 / 11.9 / 9.5 |

Monotonic in all four stories. Set against the context result above, this says context
does change something real: not per-clause accuracy, but how long the model's picture of
the situation persists. Those are different properties, and the second is closer to what
event segmentation is about.

`belief_blockiness.csv`, `figures/belief_blockiness.png`

## Boundaries are where context stops helping, not where the model is surprised

Event Segmentation Theory predicts a prediction-error spike at boundaries. Raw surprisal
shows nothing. What moves is how much the preceding context helps predict the clause, and
it moves down:

| measure | boundaries from activations | boundaries from human labels |
|---|---|---|
| contextual information gain | z −3.31, −0.35 SD, FDR p 0.026 | z −3.20, −0.09 SD, FDR p 0.028 |
| entropy reduction from context | z −2.97, −0.31 SD, FDR p 0.042 | z −3.09, −0.09 SD, FDR p 0.034 |
| surprisal per word | z +0.58, FDR p 0.89 | z −1.19, FDR p 0.74 |

Two independent boundary definitions, same direction. A boundary is not a hard clause, it
is a clause where the past stops being useful.

Caveats: 14 of 140 tests in the screen survive FDR < 0.10, and the human-boundary effects
are about 0.09 SD. The case rests on two measures agreeing across two independent boundary
sources, not on any single test. Clause position is ruled out as a confound
(`boundary_position_confound.csv`).

`boundary_surprisal_summary.csv`, `figures/boundary_context_gain.png`

## Time is readable but not used

Three analyses converge:

- A probe reads Time from layer 12 of Llama at 0.68 AUC held out, well above chance.
- Steering along that direction produces no Time-specific change. Its own readout barely
  moves (+0.08 log-odds) while Cause (+0.51) and CharacterNew (+0.46) move instead.
- The unsupervised segmentation ignores Time entirely (z 0.26).

The information is present and linearly decodable without being used in any way these
tests detect.

`results/steer/`, `figures/steer_profiles.png`

## Two models' boundaries agree above chance

Llama's stated boundaries and DistilRoBERTa's internal-activation boundaries match at 0.47
to 0.68, significant in 3 of 4 stories at every context setting, mean z 2.2 to 2.6.
Different models, different representations, partial agreement.

`belief_activation_agreement.csv`

## Weaker, included with caveats

**Belief boundaries track the same labels the activation boundaries do.** Goal 1.74,
CharacterNew 1.63, Cause 1.21, against ObjectNew −0.03 and SpaceNew 0.18 (mean z, w3).
Replicates the activation result in a different model, but at modest z, and the belief
trajectory is partly derived from the labels being tested, so it is not fully independent.
`belief_label_alignment.csv`

**Goal steering is selective, modestly.** The Goal direction is the only one of four whose
largest-moved readout is its own label, at 1.6x its own average effect, monotonic across
four doses with intervals excluding zero. But a shuffled-label direction scoring at chance
(0.52 held out) moves the Goal readout more in absolute terms, and moves all six readouts
near-uniformly. Most of what steering does here is shift the whole situation model at
once. The sign is also backwards from the direction's construction and is so far
unexplained; the likely cause is that directions are fit on activations from continuous
reading and applied while the model answers a question about one isolated clause.
`results/steer/`

## Methods notes

Four things that cost a run each, recorded so nobody repeats them.

**Pool nothing across folds.** Raw scores from separately fitted fold models are not on a
common scale, and pooling them changed which dimension looked like the exception.

**In-sample AUC is meaningless at 4096 dimensions and 757 clauses.** The data is always
linearly separable, so a probe fit on shuffled labels also scores 1.0, at every
regularisation setting tried. Probe directions need held-out scoring or the control cannot
fail.

**Steering doses above roughly 0.4 of the activation norm destroy the model.** At 1.0 and
2.0 every direction including the random control moved P(Yes) by 0.5 or more, and the
effect was not monotonic in dose. `steer_health.csv` tracks the fraction of prompts pinned
at 0 or 1 as the tell.

**Compare the six readouts in log-odds, not probability.** Their unsteered baselines range
from 0.07 (Goal) to 0.44 (Cause), and a sigmoid is steepest near 0.5, so the same internal
nudge shows up as a much larger probability shift on Cause. In probability space the Goal
steering effect looks 2.7x selective; in log-odds it is 1.6x.

**The blockiness measure needs graded outputs.** Run on the binary GPT-4o-mini agent
predictions (`segment_agents.py`) it gives mean z −2.95 for the stateless run and −1.91
for the memory-carrying one, so memory looks like it reduced block structure. But human
gold labels score −1.46, lower than either, so high blockiness is not a marker of a good
situation model on binary data. The memory agent also over-predicts change (rate 0.355
against gold 0.177). Six binary dimensions are too coarse for this measure, and the
comparison says nothing either way about whether agent memory helps.
`agent_blockiness.csv`

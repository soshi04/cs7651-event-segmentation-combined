# Event segmentation analyses

| script | what it does |
|---|---|
| `rescore.py` | re-scores every existing model on mean per-story AP |
| `probe.py` | ridge probe: how much of each structural feature the encoder already carries |
| `structural.py` | fits the three structural-feature model rows |
| `segment.py` | unsupervised segmentation of activations, K sweep, shuffled-order control |
| `segment_controls.py` | sentence-start and clause-length confounds |
| `segment_kernel.py` | PCA and kernel choice for the segmentation |
| `cobweb.py` | COBWEB/CLASSIT as an alternative to the ordered segmentation |
| `geometry.py` | concept directions, per-dimension selectivity, context delta |
| `predictability.py` | predictability regression with block-bootstrap intervals |
| `figures_segment.py` | segmentation figures |
| `figures_structural.py` | structural-feature and predictability figures |
| `notebook_cells.py` | the structural-feature cells, to paste at the end of `contextaware.ipynb` |
| `segment_beliefs.py` | segments Llama's own per-clause log-odds; blockiness, label alignment, agreement with activation boundaries |
| `boundary_surprisal.py` | tests boundaries against Llama's per-clause surprisal and context gain |
| `figures_beliefs.py` | figures for the two scripts above |
| `segment_llama.py` | the activation segmentation run on Llama hidden states at all 11 extracted layers |
| `pace_llama31_steer.py` | activation steering at layer 12, with random and shuffled-label controls (needs a GPU) |
| `wyi-7651-llama31-steer.sbatch` | PACE job for the steering run |
| `steer_analysis.py` | log-odds analysis of a steering run: per-label shifts, selectivity, baselines |
| `figures_steer.py` | figure for the steering run |

Each takes a data directory and an output directory:

```bash
python src/segment.py /path/to/data results/
```

The data directory needs:

```
zacks_data.txt
oof_predictions.csv
distilroberta_w0_correct_orig.npz
distilroberta_w3_correct_orig.npz
minilm_clause_orig.npz
minilm_ctx_w1_correct_orig.npz
minilm_ctx_w3_correct_orig.npz
```

The `.npz` files come from `contextaware_outputs/embeddings/`.

`segment_beliefs.py` and `boundary_surprisal.py` also need two files from
`cs7651-event-segmentation-llama31/results/pace_llama_out/`:

```
llama31_8b_instruct_zeroshot.csv
llama31_8b_clause_signals.csv
```

Run `segment_beliefs.py` first; it writes the boundary positions that
`boundary_surprisal.py` reads.

`segment_llama.py` needs `llama31_8b_hidden_and_shifts.npz` from the same place.
`pace_llama31_steer.py` needs only `source.tsv` and a GPU; it extracts its own
activations rather than using that cache, because the cache is from base
Llama-3.1-8B while the zero-shot scoring uses the Instruct model.

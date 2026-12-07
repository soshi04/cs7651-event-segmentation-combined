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

Each takes a data directory and an output directory:

```bash
python src/segment.py /path/to/data results/
```

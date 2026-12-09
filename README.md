# CS 7651 final project — combined repositories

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

```bash
git log courseproject/main                 # a project's original history
git log -- courseproject/                  # changes made here, after the import
```

Each project has a fetch-only remote, `<folder>-upstream` (push is disabled).
To bring in later upstream commits:

```bash
git fetch courseproject-upstream
git subtree pull --prefix=courseproject courseproject-upstream main
```

## Not in this repository

These were never committed upstream (each project's `.gitignore` excludes them)
and must be supplied separately:

- `courseproject/.env` with `OPENAI_API_KEY`; the `results/cache/` API cache.
- `cs7651-event-segmentation-llama31`: `llama31_8b_hidden_and_shifts.npz`
  (112 MB; team Google Drive, or regenerate with `scripts/pace_llama31_extract.py`).
- `event-segmentation-analyses`: the input `data/` directory the scripts read.

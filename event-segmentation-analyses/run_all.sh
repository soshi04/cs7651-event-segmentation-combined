#!/usr/bin/env bash
# Usage: ./run_all.sh /path/to/data [outdir]
set -euo pipefail
DATA="${1:?pass the data directory}"
OUT="${2:-results}"
FIG="${3:-figures}"
mkdir -p "$OUT" "$FIG"
cd "$(dirname "$0")/src"
DATA="$(cd "$DATA" && pwd)"; OUT="$(cd ../ && pwd)/$OUT"; FIG="$(cd ../ && pwd)/$FIG"

python3 structural.py        "$DATA" "$OUT"
python3 probe.py             "$DATA" "$OUT" "$FIG"
python3 segment.py           "$DATA" "$OUT"
python3 segment_controls.py  "$DATA" "$OUT"
python3 segment_kernel.py    "$DATA" "$OUT"
python3 cobweb.py            "$DATA" "$OUT"
python3 geometry.py          "$DATA" "$OUT"
python3 predictability.py    "$DATA" "$OUT" semdist_w1
python3 predictability.py    "$DATA" "$OUT" semdist_w3
python3 rescore.py           "$DATA" "$OUT"      # slowest, ~10 min
python3 figures_segment.py   "$DATA" "$FIG" "$OUT"
python3 figures_structural.py "$OUT" "$FIG"

python src/segment_beliefs.py "$DATA" results/
python src/boundary_surprisal.py "$DATA" results/
python src/figures_beliefs.py results/ figures/

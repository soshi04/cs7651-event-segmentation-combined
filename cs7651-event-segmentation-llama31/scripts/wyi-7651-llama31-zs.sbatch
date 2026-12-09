#!/bin/bash
#SBATCH -J wyi-7651-llama31-zs
#SBATCH --account=ece
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:40:00
#SBATCH -o /storage/ice1/5/1/wsun377/wyi-7651/logs/wyi-7651-llama31-zs-%j.out

set -euo pipefail
WORKDIR=/storage/ice1/5/1/wsun377/wyi-7651
mkdir -p "$WORKDIR/logs" "$WORKDIR/out_llama" "$WORKDIR/hf_cache_llama"

export HF_HOME="$WORKDIR/hf_cache_llama"
export HF_HUB_ENABLE_HF_TRANSFER=0
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8

PY=/storage/ice1/5/1/wsun377/envs/llm/bin/python
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

"$PY" "$WORKDIR/pace_llama31_zeroshot.py" \
  --source "$WORKDIR/source.tsv" \
  --model "NousResearch/Meta-Llama-3.1-8B-Instruct" \
  --out-dir "$WORKDIR/out_llama" \
  --batch-size 32

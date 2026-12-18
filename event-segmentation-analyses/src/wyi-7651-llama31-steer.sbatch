#!/bin/bash
#SBATCH -J wyi-7651-llama31-steer
#SBATCH --account=ece
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH -o /storage/ice1/5/1/wsun377/wyi-7651/logs/wyi-7651-llama31-steer-%j.out

set -euo pipefail
WORKDIR=/storage/ice1/5/1/wsun377/wyi-7651
mkdir -p "$WORKDIR/logs" "$WORKDIR/out_steer" "$WORKDIR/hf_cache_llama"

export HF_HOME="$WORKDIR/hf_cache_llama"
export HF_HUB_ENABLE_HF_TRANSFER=0
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8

PY=/storage/ice1/5/1/wsun377/envs/llm/bin/python
# Set LLAMA_MODEL to a local snapshot path to skip the download.
MODEL="${LLAMA_MODEL:-NousResearch/Meta-Llama-3.1-8B-Instruct}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# Alphas are fractions of the mean activation norm at the steered layer. Job 7822312 used
# 1 and 2, which overwrote the activation instead of nudging it. Keep them well below 1.
"$PY" "$WORKDIR/pace_llama31_steer.py" \
  --source "$WORKDIR/source.tsv" \
  --model "$MODEL" \
  --out-dir "$WORKDIR/out_steer" \
  --layer 12 \
  --steer-labels "Goal,Time" \
  --alphas "-0.4,-0.2,-0.1,-0.05,0.05,0.1,0.2,0.4" \
  --positions "last,all" \
  --direction-method diffmeans \
  --max-clauses 0 \
  --batch-size 32

# 66 conditions x 4542 prompts, about 30 minutes at the rate job 7822312 ran at.
# Read steer_health.csv first: frac_saturated above ~0.5 means the dose is still too high.

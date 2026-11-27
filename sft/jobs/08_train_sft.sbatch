#!/bin/bash
# Step 08 | GPU
# Fine-tune MODEL on the step 07 data.
# SQL-only ablation:
#   SFT_ARGS="--learning-rate 1e-5 --train-file sft/data/slm/train_sqlonly.jsonl --eval-file sft/data/slm/tune_sqlonly.jsonl" \
#   CKPT_SUFFIX=_sqlonly sbatch sft/jobs/08_train_sft.sbatch
#
# Submit from the repository root:  sbatch sft/jobs/08_train_sft.sbatch
# Settings (MODEL, TAG, ...) come from sft/config.sh.

#SBATCH --job-name=sft08
#SBATCH --gres=gpu:H200:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=slurm/logs/%x-%j.out
#SBATCH --error=slurm/logs/%x-%j.err

module load anaconda3
source ~/.bashrc
conda activate sql_dev
set -euo pipefail
source sft/config.sh
WORKERS="${SLURM_CPUS_PER_TASK:-8}"

# SFT_ARGS is split into separate arguments on purpose (later flags win).
# shellcheck disable=SC2086
python -u -m train.sft \
  --model "$MODEL" \
  --train-file "$SFT_DATA/train.jsonl" \
  --eval-file "$SFT_DATA/tune.jsonl" \
  --output-dir "${CKPT}${CKPT_SUFFIX:-}" \
  --epochs 2 \
  --batch-size 8 \
  --grad-accum 4 \
  --max-length 4096 \
  $SFT_ARGS

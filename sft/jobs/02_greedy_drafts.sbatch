#!/bin/bash
# Step 02 | GPU
# Greedy first-attempt SQL for every BIRD-train question.
#
# Submit from the repository root:  sbatch sft/jobs/02_greedy_drafts.sbatch
# Settings (MODEL, TAG, ...) come from sft/config.sh.

#SBATCH --job-name=sft02
#SBATCH --gres=gpu:H200:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=slurm/logs/%x-%j.out
#SBATCH --error=slurm/logs/%x-%j.err

module load anaconda3
source ~/.bashrc
conda activate sql_dev
set -euo pipefail
source sft/config.sh
WORKERS="${SLURM_CPUS_PER_TASK:-8}"

python -u -m generate.run_bird \
  --split train \
  --model "$MODEL" \
  --limit 0 \
  --batch-size "$GEN_BATCH" \
  --output "$OUT/train_greedy.jsonl"

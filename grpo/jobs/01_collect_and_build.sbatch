#!/bin/bash
# Step 01 | CPU only (no GPU requested)
# Wrong greedy drafts -> GRPO training and tuning prompts.
#
# Needs SFT steps 01-03 (BIRD-train databases, greedy drafts, their evaluation).
# Unlike sft/jobs/05 it uses the greedy drafts only: at test time the model
# repairs the base model's greedy query.
#
# Submit from the repository root:  sbatch grpo/jobs/01_collect_and_build.sbatch
# Settings come from sft/config.sh and grpo/config.sh.

#SBATCH --job-name=grpo01
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=slurm/logs/%x-%j.out
#SBATCH --error=slurm/logs/%x-%j.err

module load anaconda3
source ~/.bashrc
# sql_dev may live on scratch (grpo/jobs/00_setup_env.sbatch).
if [ -z "${CONDA_ENVS_PATH:-}" ] && [ -d "$(dirname "$PWD")/conda-envs" ]; then
  export CONDA_ENVS_PATH="$(dirname "$PWD")/conda-envs"
fi
conda activate sql_dev
set -euo pipefail
source sft/config.sh
source grpo/config.sh
WORKERS="${SLURM_CPUS_PER_TASK:-8}"

python -m sft.collect_wrong_drafts \
  --db-root "$TRAIN_DB" \
  --workers "$WORKERS" \
  --draft greedy "$OUT/train_greedy.jsonl" "$OUT/train_greedy_eval.json" \
  --output "$GRPO_DATA/wrong_drafts.jsonl"

python -m grpo.build_dataset \
  --drafts "$GRPO_DATA/wrong_drafts.jsonl" \
  --db-root "$TRAIN_DB" \
  --workers "$WORKERS" \
  --output-dir "$GRPO_DATA"

wc -l "$GRPO_DATA"/*.jsonl

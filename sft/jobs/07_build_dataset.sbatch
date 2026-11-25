#!/bin/bash
# Step 07 | CPU only (no GPU requested)
# Verify teacher answers against gold, balance them, write the SFT files.
#
# Submit from the repository root:  sbatch sft/jobs/07_build_dataset.sbatch
# Settings (MODEL, TAG, ...) come from sft/config.sh.

#SBATCH --job-name=sft07
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=slurm/logs/%x-%j.out
#SBATCH --error=slurm/logs/%x-%j.err

module load anaconda3
source ~/.bashrc
conda activate sql_dev
set -euo pipefail
source sft/config.sh
WORKERS="${SLURM_CPUS_PER_TASK:-8}"

python -m sft.filter_and_build \
  --drafts "$SFT_DATA/wrong_drafts.jsonl" \
  --targets "$SFT_DATA/targets_raw.jsonl" \
  --db-root "$TRAIN_DB" \
  --format "$FORMAT" \
  --workers "$WORKERS" \
  --output-dir "$SFT_DATA"
echo "Check $SFT_DATA/build_stats.json: which checks removed the most answers?"

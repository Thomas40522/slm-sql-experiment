#!/bin/bash
# Step 06 | GPU
# The teacher writes "Mistake / Fix / corrected SQL" for each wrong draft.
# Pilot first:  LIMIT=200 sbatch sft/jobs/06_teacher_targets.sbatch
# then run step 07 and read build_stats.json before the full run.
# The job resumes: if it hits the time limit, submit it again.
#
# Submit from the repository root:  sbatch sft/jobs/06_teacher_targets.sbatch
# Settings (MODEL, TAG, ...) come from sft/config.sh.

#SBATCH --job-name=sft06
#SBATCH --gres=gpu:H200:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=slurm/logs/%x-%j.out
#SBATCH --error=slurm/logs/%x-%j.err

module load anaconda3
source ~/.bashrc
conda activate sql_dev
set -euo pipefail
source sft/config.sh
WORKERS="${SLURM_CPUS_PER_TASK:-8}"

python -u -m sft.make_targets \
  --teacher "$TEACHER" \
  --input "$SFT_DATA/wrong_drafts.jsonl" \
  --output "$SFT_DATA/targets_raw.jsonl" \
  --samples 2 \
  --batch-size 8 \
  --max-drafts "$MAX_DRAFTS" \
  --limit "${LIMIT:-0}"

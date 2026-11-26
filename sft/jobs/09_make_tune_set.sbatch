#!/bin/bash
# Step 09 | CPU only (no GPU requested)
# Base-model greedy drafts for the tune questions only, re-scored.
#
# Submit from the repository root:  sbatch sft/jobs/09_make_tune_set.sbatch
# Settings (MODEL, TAG, ...) come from sft/config.sh.

#SBATCH --job-name=sft09
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=slurm/logs/%x-%j.out
#SBATCH --error=slurm/logs/%x-%j.err

module load anaconda3
source ~/.bashrc
conda activate sql_dev
set -euo pipefail
source sft/config.sh
WORKERS="${SLURM_CPUS_PER_TASK:-8}"

python -m sft.make_split subset \
  --predictions "$OUT/train_greedy.jsonl" \
  --evaluation "$OUT/train_greedy_eval.json" \
  --out-predictions "$OUT/tune_greedy.jsonl" \
  --out-evaluation "$OUT/tune_greedy_eval.json"

python utils/evaluate.py \
  --predictions "$OUT/tune_greedy.jsonl" \
  --references "$TRAIN_REFS" \
  --db-root "$TRAIN_DB" \
  --output "$OUT/tune_greedy_eval.json" \
  --max-rows 10000000 > "$OUT/tune_greedy_eval.log"
tail -n 3 "$OUT/tune_greedy_eval.log"

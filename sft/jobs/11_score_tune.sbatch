#!/bin/bash
# Step 11 | CPU only (no GPU requested)
# Score each arm and compare it with the first attempts.
# "Either-correct execution accuracy" is the protocol's final accuracy.
#
# Submit from the repository root:  sbatch sft/jobs/11_score_tune.sbatch
# Settings (MODEL, TAG, ...) come from sft/config.sh.

#SBATCH --job-name=sft11
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=slurm/logs/%x-%j.out
#SBATCH --error=slurm/logs/%x-%j.err

module load anaconda3
source ~/.bashrc
conda activate sql_dev
set -euo pipefail
source sft/config.sh
WORKERS="${SLURM_CPUS_PER_TASK:-8}"

SFT_NAME="${SFT_NAME:-sft}"
arms=(fresh oracle_base "oracle_${SFT_NAME}")

# SKIP_BASELINES=1: score only the fine-tuned arm; fresh and oracle_base keep
# their earlier scores but are still compared below.
to_score=("${arms[@]}")
if [ "${SKIP_BASELINES:-0}" = "1" ]; then to_score=("oracle_${SFT_NAME}"); fi

# evaluate.py uses every core in the job, so the arms go one after another.
for arm in "${to_score[@]}"; do
  python utils/evaluate.py \
    --predictions "$OUT/tune_${arm}.jsonl" \
    --references "$TRAIN_REFS" \
    --db-root "$TRAIN_DB" \
    --output "$OUT/tune_${arm}_eval.json" \
    --max-rows 10000000 > "$OUT/tune_${arm}_eval.log"
done

for arm in "${arms[@]}"; do
  echo "===== $arm ====="
  python utils/compare_repair.py \
    --initial "$OUT/tune_greedy_eval.json" \
    --repaired "$OUT/tune_${arm}_eval.json" \
    --output "$OUT/tune_${arm}_comparison.json"
done

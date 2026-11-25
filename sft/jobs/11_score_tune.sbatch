#!/bin/bash
# Step 11 | CPU only (no GPU requested)
# Score each arm (in parallel) and compare it with the first attempts.
# "Either-correct execution accuracy" is the protocol's final accuracy.
#
# Submit from the repository root:  sbatch sft/jobs/11_score_tune.sbatch
# Settings (MODEL, TAG, ...) come from sft/config.sh.

#SBATCH --job-name=sft11
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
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

pids=()
for arm in "${arms[@]}"; do
  python utils/evaluate.py \
    --predictions "$OUT/tune_${arm}.jsonl" \
    --references "$TRAIN_REFS" \
    --db-root "$TRAIN_DB" \
    --output "$OUT/tune_${arm}_eval.json" \
    --max-rows 10000000 > "$OUT/tune_${arm}_eval.log" &
  pids+=($!)
done
# Wait on each one, so a failed evaluation stops the job.
for pid in "${pids[@]}"; do wait "$pid"; done

for arm in "${arms[@]}"; do
  echo "===== $arm ====="
  python utils/compare_repair.py \
    --initial "$OUT/tune_greedy_eval.json" \
    --repaired "$OUT/tune_${arm}_eval.json" \
    --output "$OUT/tune_${arm}_comparison.json"
done

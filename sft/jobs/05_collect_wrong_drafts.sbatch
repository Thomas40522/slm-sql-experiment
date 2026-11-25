#!/bin/bash
# Step 05 | CPU only (no GPU requested)
# Score the three sampled runs (in parallel), then keep every wrong draft
# with its repair prompt.
#
# Submit from the repository root:  sbatch sft/jobs/05_collect_wrong_drafts.sbatch
# Settings (MODEL, TAG, ...) come from sft/config.sh.

#SBATCH --job-name=sft05
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=10:00:00
#SBATCH --output=slurm/logs/%x-%j.out
#SBATCH --error=slurm/logs/%x-%j.err

module load anaconda3
source ~/.bashrc
conda activate sql_dev
set -euo pipefail
source sft/config.sh
WORKERS="${SLURM_CPUS_PER_TASK:-8}"

# evaluate.py is single-threaded, so the three runs go in parallel.
pids=()
for seed in 1 2 3; do
  python utils/evaluate.py \
    --predictions "$OUT/train_sample${seed}.jsonl" \
    --references "$TRAIN_REFS" \
    --db-root "$TRAIN_DB" \
    --output "$OUT/train_sample${seed}_eval.json" \
    --max-rows 10000000 > "$OUT/train_sample${seed}_eval.log" &
  pids+=($!)
done
# Wait on each one, so a failed evaluation stops the job.
for pid in "${pids[@]}"; do wait "$pid"; done
for seed in 1 2 3; do tail -n 2 "$OUT/train_sample${seed}_eval.log"; done

python -m sft.collect_wrong_drafts \
  --db-root "$TRAIN_DB" \
  --workers "$WORKERS" \
  --draft greedy  "$OUT/train_greedy.jsonl"  "$OUT/train_greedy_eval.json" \
  --draft sample1 "$OUT/train_sample1.jsonl" "$OUT/train_sample1_eval.json" \
  --draft sample2 "$OUT/train_sample2.jsonl" "$OUT/train_sample2_eval.json" \
  --draft sample3 "$OUT/train_sample3.jsonl" "$OUT/train_sample3_eval.json" \
  --output "$SFT_DATA/wrong_drafts.jsonl"

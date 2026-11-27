#!/bin/bash
# Step 03 | CPU only (no GPU requested)
# Score the greedy drafts and print two raw outputs to choose FORMAT.
#
# Submit from the repository root:  sbatch sft/jobs/03_eval_greedy.sbatch
# Settings (MODEL, TAG, ...) come from sft/config.sh.

#SBATCH --job-name=sft03
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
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

python utils/evaluate.py \
  --predictions "$OUT/train_greedy.jsonl" \
  --references "$TRAIN_REFS" \
  --db-root "$TRAIN_DB" \
  --output "$OUT/train_greedy_eval.json" \
  --max-rows 10000000 > "$OUT/train_greedy_eval.log"
tail -n 3 "$OUT/train_greedy_eval.log"

echo
echo "Two raw responses. If they use <think>...</think><answer>...</answer>,"
echo "keep FORMAT=think in sft/config.sh; otherwise set FORMAT=plain."
python - "$OUT/train_greedy.jsonl" <<'PY'
import json, sys
with open(sys.argv[1], encoding="utf-8") as f:
    for line, _ in zip(f, range(2)):
        print("-" * 60)
        print(json.loads(line)["raw_response"][:800])
PY

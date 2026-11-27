#!/bin/bash
# Step 10 | GPU
# Second attempts on the tune set for three arms:
#   fresh        base model, original prompt (midterm Fresh)
#   oracle_base  base model, "your query is incorrect" prompt (before SFT)
#   oracle_sft   fine-tuned model, same prompt (after SFT)
# Correct first attempts pass through, so each output covers every question.
# Another checkpoint:  SFT_MODEL=checkpoints/slm_sft/checkpoint-400 SFT_NAME=ckpt400 sbatch ...
# Only the new model (baselines already done):  add SKIP_BASELINES=1
#
# Submit from the repository root:  sbatch sft/jobs/10_tune_eval.sbatch
# Settings (MODEL, TAG, ...) come from sft/config.sh.

#SBATCH --job-name=sft10
#SBATCH --gres=gpu:H200:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=slurm/logs/%x-%j.out
#SBATCH --error=slurm/logs/%x-%j.err

module load anaconda3
source ~/.bashrc
conda activate sql_dev
set -euo pipefail
source sft/config.sh
WORKERS="${SLURM_CPUS_PER_TASK:-8}"

SFT_MODEL="${SFT_MODEL:-$CKPT/final}"
SFT_NAME="${SFT_NAME:-sft}"
common=(--predictions "$OUT/tune_greedy.jsonl" --evaluation "$OUT/tune_greedy_eval.json"
        --batch-size "$GEN_BATCH")

# SKIP_BASELINES=1: only the fine-tuned arm (fresh and oracle_base are already
# done and do not depend on the fine-tuned model).
if [ "${SKIP_BASELINES:-0}" != "1" ]; then
  python -u -m generate.run_regenerate --mode fresh --model "$MODEL" "${common[@]}" \
    --output "$OUT/tune_fresh.jsonl"
  python -u -m generate.run_regenerate --mode oracle_repair --model "$MODEL" "${common[@]}" \
    --db-root "$TRAIN_DB" --output "$OUT/tune_oracle_base.jsonl"
fi
python -u -m generate.run_regenerate --mode oracle_repair --model "$SFT_MODEL" "${common[@]}" \
  --db-root "$TRAIN_DB" --output "$OUT/tune_oracle_${SFT_NAME}.jsonl"

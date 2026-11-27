#!/bin/bash
# Step 04 | GPU
# Three sampled drafts per question (temperature 1.0) for more, and more
# varied, mistakes than greedy alone. Needs step 03's evaluation file.
#
# Submit from the repository root:  sbatch sft/jobs/04_sampled_drafts.sbatch
# Settings (MODEL, TAG, ...) come from sft/config.sh.

#SBATCH --job-name=sft04
#SBATCH --gres=gpu:H200:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=16:00:00
#SBATCH --output=slurm/logs/%x-%j.out
#SBATCH --error=slurm/logs/%x-%j.err

module load anaconda3
source ~/.bashrc
conda activate sql_dev
set -euo pipefail
source sft/config.sh
WORKERS="${SLURM_CPUS_PER_TASK:-8}"

for seed in 1 2 3; do
  python -u -m generate.run_regenerate \
    --mode fresh \
    --model "$MODEL" \
    --temperature 1.0 \
    --seed "$seed" \
    --batch-size "$GEN_BATCH" \
    --predictions "$OUT/train_greedy.jsonl" \
    --evaluation "$OUT/train_greedy_eval.json" \
    --output "$OUT/train_sample${seed}.jsonl"
done

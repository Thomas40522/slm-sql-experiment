#!/bin/bash
# Step 03 | GPU
# Sample 8 repairs per prompt from the SFT model and score them (no training).
#   - train prompts: keep those whose samples do not all get the same reward
#     (train_mixed.jsonl); the others give GRPO no signal.
#   - tune prompts: the SFT model's fix rate, to compare GRPO checkpoints with.
# If the job is killed, resubmit it: each probe continues where it stopped.
#
# Submit from the repository root:  sbatch grpo/jobs/03_probe.sbatch
# Settings come from sft/config.sh and grpo/config.sh.

#SBATCH --job-name=grpo03
#SBATCH --partition=ice-gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=HX00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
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

hostname
nvidia-smi -L

python -u -m grpo.probe \
  --model "$INIT_ADAPTER" \
  --data "$GRPO_DATA/tune.jsonl" \
  --db-root "$TRAIN_DB" \
  --reward-workers "$WORKERS" \
  --output "$GRPO_OUT/probe_tune_sft.jsonl"

python -u -m grpo.probe \
  --model "$INIT_ADAPTER" \
  --data "$GRPO_DATA/train.jsonl" \
  --db-root "$TRAIN_DB" \
  --reward-workers "$WORKERS" \
  --output "$GRPO_OUT/probe_train.jsonl" \
  --write-mixed "$GRPO_DATA/train_mixed.jsonl"

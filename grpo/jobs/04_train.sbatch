#!/bin/bash
# Step 04 | GPU
# GRPO on the repair turn, starting from the SFT LoRA.
#
# One run per submission. Name it and set its hyperparameters with variables:
#   RUN_NAME=t07 TEMP=0.7 sbatch grpo/jobs/04_train.sbatch
#   RUN_NAME=lr2e5 LR=2e-5 sbatch grpo/jobs/04_train.sbatch
# Variables: RUN_NAME (default), LR (1e-5), BETA (0.04), TEMP (1.0), ALPHA (1),
# LAM (0.1), TRAIN_FILE (train_mixed.jsonl from step 03), GRPO_ARGS (any other
# train/grpo.py arguments, e.g. "--epochs 2 --no-gradient-checkpointing").
# The run is saved to checkpoints/grpo_<RUN_NAME>.
#
# train/grpo.py cannot resume: give the job enough --time (on the command
# line), or shorten the run with GRPO_ARGS="--max-steps N".
#
# Submit from the repository root:  sbatch grpo/jobs/04_train.sbatch
# Settings come from sft/config.sh and grpo/config.sh.

#SBATCH --job-name=grpo04
#SBATCH --partition=ice-gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=HX00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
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

RUN_NAME="${RUN_NAME:-default}"
RUN_DIR="checkpoints/grpo_${RUN_NAME}"
TRAIN_FILE="${TRAIN_FILE:-$GRPO_DATA/train_mixed.jsonl}"

if [ -e "$RUN_DIR" ]; then
  echo "$RUN_DIR already exists and train/grpo.py cannot resume." >&2
  echo "Choose another RUN_NAME, or remove the folder to start over." >&2
  exit 1
fi
if [ ! -f "$TRAIN_FILE" ]; then
  echo "Training file not found: $TRAIN_FILE" >&2
  echo "Run step 03 first, or set TRAIN_FILE=$GRPO_DATA/train.jsonl." >&2
  exit 1
fi

hostname
nvidia-smi -L
echo "RUN_NAME=$RUN_NAME  TRAIN_FILE=$TRAIN_FILE"

python -u -m train.grpo \
  --init-adapter "$INIT_ADAPTER" \
  --train-file "$TRAIN_FILE" \
  --eval-file "$GRPO_DATA/tune.jsonl" \
  --db-root "$TRAIN_DB" \
  --output-dir "$RUN_DIR" \
  --reward-workers "$WORKERS" \
  --learning-rate "${LR:-1e-5}" \
  --beta "${BETA:-0.04}" \
  --temperature "${TEMP:-1.0}" \
  --alpha "${ALPHA:-1}" \
  --lam "${LAM:-0.1}" \
  ${GRPO_ARGS:-}

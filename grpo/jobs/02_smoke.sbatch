#!/bin/bash
# Step 02 | GPU
# Short test before the long jobs: reward tests, one CUDA operation, 6 GRPO
# updates on 16 prompts, and a probe of 32 prompts. Read the time per update,
# the peak GPU memory and the probe time from the log to set --time for
# steps 03 and 04.
#
# Try other memory settings with SMOKE_ARGS, e.g.
#   SMOKE_ARGS="--no-gradient-checkpointing" sbatch grpo/jobs/02_smoke.sbatch
#
# Submit from the repository root:  sbatch grpo/jobs/02_smoke.sbatch
# Settings come from sft/config.sh and grpo/config.sh.

#SBATCH --job-name=grpo02
#SBATCH --partition=ice-gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=HX00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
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
python -m unittest tests.test_grpo_reward
python - <<'PY'
import torch

x = torch.randn(1024, 1024, device="cuda")
print("CUDA check:", torch.cuda.get_device_name(0), float((x @ x).abs().mean()))
PY

# Start clean: train/grpo.py cannot resume, and the probe continues an old file.
SMOKE_DIR="checkpoints/grpo_smoke"
rm -rf "$SMOKE_DIR"
rm -f "$GRPO_OUT/smoke_probe.jsonl" "$GRPO_OUT/smoke_probe.jsonl.summary.json"

echo "===== train.grpo: 6 updates on 16 prompts ====="
python -u -m train.grpo \
  --init-adapter "$INIT_ADAPTER" \
  --train-file "$GRPO_DATA/train.jsonl" \
  --db-root "$TRAIN_DB" \
  --output-dir "$SMOKE_DIR" \
  --reward-workers "$WORKERS" \
  --limit 16 --max-steps 6 --logging-steps 1 \
  ${SMOKE_ARGS:-}

echo "===== grpo.probe: 32 prompts ====="
SECONDS=0
python -u -m grpo.probe \
  --model "$INIT_ADAPTER" \
  --data "$GRPO_DATA/train.jsonl" \
  --db-root "$TRAIN_DB" \
  --reward-workers "$WORKERS" \
  --output "$GRPO_OUT/smoke_probe.jsonl" \
  --limit 32
echo "Probe of 32 prompts took ${SECONDS} s (includes loading the model)."

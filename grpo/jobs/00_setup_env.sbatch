#!/bin/bash
# Step 00 | CPU only (no GPU requested)
# Build the conda environment `sql_dev` on scratch and cache the base model.
#
# Submit from the repository root:  sbatch grpo/jobs/00_setup_env.sbatch
#
# The environment is created at <parent of the repository>/conda-envs/sql_dev.
# The sft/jobs scripts run `conda activate sql_dev`; conda finds an environment
# outside its default folders by name when CONDA_ENVS_PATH lists the parent:
#   CONDA_ENVS_PATH=$(dirname "$PWD")/conda-envs sbatch sft/jobs/02_greedy_drafts.sbatch
# (sbatch passes your shell's environment variables to the job.)

#SBATCH --job-name=grpo00-env
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=slurm/logs/%x-%j.out
#SBATCH --error=slurm/logs/%x-%j.err

module load anaconda3
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"

ENVS_DIR="${ENVS_DIR:-$(dirname "$SLURM_SUBMIT_DIR")/conda-envs}"
ENV="$ENVS_DIR/sql_dev"
MODEL="${MODEL:-cycloneboy/SLM-SQL-0.5B}"
# torch build verified with this code (GRPO smoke test on the local machine).
TORCH="${TORCH:-2.11.0}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}"

# Keep every cache on scratch; home is small.
export CONDA_PKGS_DIRS="$ENVS_DIR/.pkgs"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$HOME/scratch/.cache/pip}"
export HF_HOME="${HF_HOME:-$HOME/scratch/hf_cache}"
# Byte-compiling during install has failed on this file system before.
export PIP_NO_COMPILE=1

mkdir -p "$ENVS_DIR"
if [ ! -x "$ENV/bin/python" ]; then
  conda create -y -p "$ENV" -c conda-forge --override-channels python=3.12 pip
fi
rm -rf "$CONDA_PKGS_DIRS"

"$ENV/bin/python" -m pip install "torch==$TORCH" --index-url "$TORCH_INDEX"
"$ENV/bin/python" -m pip install -r requirements.txt
"$ENV/bin/python" -m pip freeze > "$ENVS_DIR/sql_dev-freeze-$(date +%F).txt"

echo
echo "Caching $MODEL"
"$ENV/bin/python" - "$MODEL" <<'PY'
import sys
from huggingface_hub import snapshot_download

print("Model snapshot:", snapshot_download(sys.argv[1]))
PY

# Activate by name the same way the sft/jobs scripts do.
echo
export CONDA_ENVS_PATH="$ENVS_DIR"
source ~/.bashrc
conda activate sql_dev
echo "python: $(which python)"
python - <<'PY'
import sqlite3
import sys

import peft
import torch
import transformers
import trl

print("python", sys.version.split()[0], "| sqlite", sqlite3.sqlite_version)
print("torch", torch.__version__, "| cuda build", torch.version.cuda)
print("transformers", transformers.__version__, "| trl", trl.__version__,
      "| peft", peft.__version__)
PY

python -m unittest tests.test_grpo_reward
echo "Environment ready: $ENV"

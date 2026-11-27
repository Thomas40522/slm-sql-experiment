#!/bin/bash
# Step 01 | CPU only (no GPU requested)
# Download BIRD-train prompts and databases, then hold out the tune split.
#
# Submit from the repository root:  sbatch sft/jobs/01_prepare_data.sbatch
# Settings (MODEL, TAG, ...) come from sft/config.sh.

#SBATCH --job-name=sft01
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=slurm/logs/%x-%j.out
#SBATCH --error=slurm/logs/%x-%j.err

module load anaconda3
source ~/.bashrc
conda activate sql_dev
set -euo pipefail
source sft/config.sh
WORKERS="${SLURM_CPUS_PER_TASK:-8}"

python utils/download_bird.py --split train

if [ ! -d "$TRAIN_DB" ]; then
  curl -L --fail --retry 3 -C - \
    "https://bird-bench.oss-cn-beijing.aliyuncs.com/train.zip" \
    -o data/bird/train.zip
  unzip -q data/bird/train.zip -d data/bird/
  rm data/bird/train.zip
  # The databases are a second zip inside the first one.
  inner=$(find data/bird -name train_databases.zip | head -n 1)
  unzip -q "$inner" -d data/bird/ -x '__MACOSX/*'
fi
echo "Databases: $(ls "$TRAIN_DB" | wc -l) (expect about 70)"

if [ ! -f data/bird/train_split.json ]; then
  python -m sft.make_split choose
fi

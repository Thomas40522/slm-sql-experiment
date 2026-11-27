#!/bin/bash
# Step 08b | GPU
# LoRA version of step 08: same data, but only small adapter matrices are
# trained and saved. Output: checkpoints/<TAG>_lora (checkpoints/sft_lora for
# TAG=sft). The final adapter is in .../final and loads directly for evaluation:
#   SFT_MODEL=checkpoints/sft_lora/final SFT_NAME=lora SKIP_BASELINES=1 \
#     sbatch sft/jobs/10_tune_eval.sbatch
#   SFT_NAME=lora SKIP_BASELINES=1 sbatch sft/jobs/11_score_tune.sbatch
# Other LoRA settings, e.g.:  LORA_ARGS="--lora-r 32 --learning-rate 2e-4" sbatch ...
#
# Submit from the repository root:  sbatch sft/jobs/08b_train_sft_lora.sbatch
# Settings (MODEL, TAG, ...) come from sft/config.sh.

#SBATCH --job-name=sft08b
#SBATCH --gres=gpu:H200:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=slurm/logs/%x-%j.out
#SBATCH --error=slurm/logs/%x-%j.err

module load anaconda3
source ~/.bashrc
conda activate sql_dev
set -euo pipefail
source sft/config.sh

LORA_CKPT="${LORA_CKPT:-checkpoints/${TAG}_lora}"

# LoRA trains far fewer weights, so it uses a ~10x higher learning rate than
# the full fine-tune (1e-4 vs 1e-5). LORA_ARGS is split into separate
# arguments on purpose (later flags win).
# shellcheck disable=SC2086
python -u -m train.sft \
  --model "$MODEL" \
  --train-file "$SFT_DATA/train.jsonl" \
  --eval-file "$SFT_DATA/tune.jsonl" \
  --output-dir "$LORA_CKPT" \
  --lora \
  --lora-r 16 \
  --learning-rate 1e-4 \
  --epochs 2 \
  --batch-size 8 \
  --grad-accum 4 \
  --max-length 4096 \
  ${LORA_ARGS:-}

du -sh "$LORA_CKPT/final"

#!/bin/bash

#SBATCH --job-name=sft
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

# Set MODEL to the checkpoint you generated the drafts with.
# CodeLlama-7B: add  --lora --learning-rate 1e-4
# SQL-only ablation: add  --train-file sft/data/train_sqlonly.jsonl --eval-file sft/data/tune_sqlonly.jsonl
MODEL="REPLACE_WITH_MODEL_ID_OR_PATH"

python -u -m train.sft \
  --model "$MODEL" \
  --output-dir checkpoints/slm_sft \
  --epochs 2 \
  --learning-rate 1e-5 \
  --batch-size 8 \
  --grad-accum 4 \
  --max-length 4096

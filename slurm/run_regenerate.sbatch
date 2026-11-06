#!/bin/bash

#SBATCH --job-name=slm
#SBATCH --gres=gpu:H100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=slurm/logs/%x-%j.out
#SBATCH --error=slurm/logs/%x-%j.err

module load anaconda3
source ~/.bashrc
conda activate sql_dev

python regenerate.py \
  --mode fresh \
  --predictions outputs/bird_dev_full_reparsed.jsonl \
  --evaluation outputs/evaluation_full_reparsed.json \
  --batch-size 8 \
  --output outputs/bird_dev_full_fresh.jsonl
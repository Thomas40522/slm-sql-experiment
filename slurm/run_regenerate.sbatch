#!/bin/bash

#SBATCH --job-name=codellama
#SBATCH --gres=gpu:H200:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=slurm/logs/%x-%j.out
#SBATCH --error=slurm/logs/%x-%j.err

module load anaconda3
source ~/.bashrc
conda activate sql_dev

python -u -m generate.run_regenerate \
  --mode fresh \
  --predictions outputs/experiment1/bird_dev_full.jsonl \
  --evaluation outputs/experiment1/evaluation_full.json \
  --batch-size 16 \
  --output outputs/experiment1/bird_dev_full_fresh.jsonl

  python -u -m generate.run_regenerate \
  --mode repair \
  --predictions outputs/experiment1/bird_dev_full.jsonl \
  --evaluation outputs/experiment1/evaluation_full.json \
  --batch-size 16 \
  --output outputs/experiment1/bird_dev_full_repair.jsonl
#!/bin/bash

#SBATCH --job-name=slm
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=slurm/logs/%x-%j.out
#SBATCH --error=slurm/logs/%x-%j.err

module load anaconda3
source ~/.bashrc
conda activate sql_dev

python evaluate.py \
  --predictions outputs/bird_dev_full.jsonl \
  --db-root dev_databases \
  --output outputs/evaluation_full.json \
  --max-rows 1000000
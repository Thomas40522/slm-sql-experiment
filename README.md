## Configure Conda Environment

First time setting up the environemnt
```
module load anaconda3
conda create -n sql_dev python=3.12
conda activate sql_dev
pip install -r requirements.txt
```

Later, just load conda
```
module load anaconda3
conda activate sql_dev
```
make sure you also configure the huggingface token in the environment

## Download Data

```
python download_bird.py
```

## Run Experiment
Setting the right output dir in slurm/run_bird.sbatch

Generate the initial sql
```
sbatch slurm/run_bird.sbatch
```
After finishing the sql query, evaluate them on the database. Set the right --prediction and --output at eval.sh
```
sh eval.sh
```
With the evaluated result, set the prediction and evaluation at slurm/run_regenerate.sbatch
```
sbatch slurm/run_regenerate.sbatch
```
Run evaluatino again on these two new generated results
```
sh eval.sh
```
Compare them against the initial generation result
```
sh compare.sh
```
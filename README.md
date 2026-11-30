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
python utils/download_bird.py

curl -L --fail --retry 3 -C - \
  "https://bird-bench.oss-cn-beijing.aliyuncs.com/dev.zip" \
  -o data/bird/dev.zip

unzip -q data/bird/dev.zip -d data/bird/

rm -rf data/bird/dev.zip

unzip data/bird/dev_20240627/dev_databases.zip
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

## GRPO on the repair turn (branch `grpo`)

Reinforcement learning on the second call, starting from the SFT LoRA. It uses
the oracle-repair prompt of the SFT pipeline (`generate/oracle_prompt.py`): the
model sees its wrong first query and that query's execution result, then writes
a diagnosis and a new query. Reward: `r(y2) + alpha * (r(y2) - r(y1)) - lam * copied - no_sql`
(`grpo/reward.py`).

Needs SFT steps 01-05 first (BIRD-train databases, greedy drafts, their
evaluation, `wrong_drafts.jsonl`). Run everything from the repository root.

```
# 1. Training and tuning prompts from the wrong greedy drafts
python -m grpo.build_dataset \
  --drafts sft/data/sft/wrong_drafts.jsonl \
  --db-root train_databases --output-dir grpo/data/sft

# 2. Optional: keep the prompts where 8 samples of the SFT model do not all
#    get the same reward (the others give GRPO no signal)
python -m grpo.probe --model checkpoints/sft_lora/final \
  --data grpo/data/sft/train.jsonl --db-root train_databases \
  --output outputs/grpo/probe_train.jsonl \
  --write-mixed grpo/data/sft/train_mixed.jsonl

# 3. Train
python -m train.grpo --init-adapter checkpoints/sft_lora/final \
  --train-file grpo/data/sft/train_mixed.jsonl \
  --eval-file grpo/data/sft/tune.jsonl \
  --db-root train_databases --output-dir checkpoints/grpo

# 4. Evaluate like the SFT model (sft/jobs/10 and 11)
SFT_MODEL=checkpoints/grpo/final SFT_NAME=grpo SKIP_BASELINES=1 sbatch sft/jobs/10_tune_eval.sbatch
```

`checkpoints/grpo/final` holds only the GRPO adapter; its base is
`checkpoints/grpo/init_merged` (base model + SFT adapter), so keep the two
together. Training writes every sampled query with its reward to
`checkpoints/grpo/completions.jsonl`.

On PACE-ICE, `grpo/jobs/` wraps these steps: `00_setup_env` (conda env,
model cache, reward tests), `01_collect_and_build` (greedy wrong drafts and
step 1), `02_smoke`, `03_probe` (step 2 plus the SFT baseline probe on tune)
and `04_train` (step 3; set `RUN_NAME`, `LR`, `BETA`, `TEMP`, `ALPHA`, `LAM`,
`TRAIN_FILE`, `GRPO_ARGS`). Shared paths are in `grpo/config.sh`.

To compare checkpoints, probe each one on tune (8 samples per prompt, the
same sampling seed for every checkpoint so the comparison is paired):
`python -m grpo.probe --model <adapter> --data grpo/data/sft/tune.jsonl ...`,
once at T=1.0 and once with `--eval-sampling`. `--seed` in `train.grpo`
changes only the training run (default 6604).

The tune probes from the local RTX 5080 runs are in `grpo/results/local_5080/`
(same layout as the run directory): SFT, `default_local`, `t07_local`, `t07`
retrained with seeds 1-5, and a second sampling seed (6605) for SFT and
`t07_local`, with the training and probe logs of the seed runs.
`python grpo/analysis/seeds_all.py grpo/results/local_5080` prints the fix
rate of each seed and its paired difference from SFT; `analyze.py` does the
same for the first six probes. The same directory has the final dev
evaluation (`outputs/sft/dev_*`: greedy `y1`, `fresh`, `oracle_base`,
`oracle_sft`, `oracle_grpo_t07_local`) and the local tune evaluation
(`outputs/sft/tune_*`); the counts are in the `summary` of each
`*_comparison.json`. Checkpoints are not in the repository.

On a 16 GB Windows GPU (tested on an RTX 5080), add `--cuda-memory-fraction 0.8
--generation-chunk 16 --sdpa-repeat-kv` to `train.grpo` and
`--cuda-memory-fraction 0.8 --sdpa-repeat-kv --batch-prompts 2` to
`grpo.probe`. They change memory use only, not the loss: without the cap the
Windows driver spills into system RAM instead of raising out-of-memory, and
without FlashAttention long prompts fall back to the quadratic-memory
attention kernel.

Tests for the reward: `python -m unittest tests.test_grpo_reward -v`

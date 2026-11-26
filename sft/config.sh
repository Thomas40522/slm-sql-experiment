# Settings shared by every SFT step. Each script sources this file.
#
# Edit the defaults here, or override one for a single run, e.g.
#   MODEL=codellama/CodeLlama-7b-Instruct-hf TAG=codellama sbatch sft/jobs/02_greedy_drafts.sbatch
# (sbatch passes your shell's environment variables to the job.)

# The model you fine-tune. Its own mistakes become the training data.
MODEL="${MODEL:-cycloneboy/SLM-SQL-0.5B}"
# Short name used in output folders, so runs for different models never mix.
TAG="${TAG:-sft}"
# Teacher that writes the target diagnoses (only used in step 06).
TEACHER="${TEACHER:-openai/gpt-oss-20b}"
# Train drafts sent to the teacher (balanced subset; 0 = all). This sets the
# teacher's run time. The SFT set is at most 10000 examples (step 07).
MAX_DRAFTS="${MAX_DRAFTS:-10000}"
# Completion format: "think" if the model answers <think>..</think><answer>..</answer>,
# "plain" otherwise (CodeLlama). Step 03 prints raw outputs so you can check.
FORMAT="${FORMAT:-think}"
# Extra arguments for train/sft.py. For CodeLlama-7B use: --lora --learning-rate 1e-4
SFT_ARGS="${SFT_ARGS:---learning-rate 1e-5}"
# Batch size for generation steps.
GEN_BATCH="${GEN_BATCH:-16}"

# Paths (relative to the repository root; run every step from there).
TRAIN_REFS="data/bird/train_sql_generate_omnisql_bird.json"
TRAIN_DB="train_databases"
OUT="outputs/${TAG}"
SFT_DATA="sft/data/${TAG}"
CKPT="checkpoints/${TAG}_sft"

if [ ! -f generate/run_model.py ]; then
  echo "Run this from the repository root (the folder with generate/ and utils/)." >&2
  exit 1
fi
mkdir -p "$OUT" "$SFT_DATA" slurm/logs
echo "MODEL=$MODEL  TAG=$TAG  FORMAT=$FORMAT"

# Settings shared by the GRPO steps. Each grpo/jobs script sources sft/config.sh
# first (MODEL, TAG, OUT, TRAIN_DB, ...) and then this file.

# SFT LoRA adapter that GRPO starts from.
INIT_ADAPTER="${INIT_ADAPTER:-checkpoints/sft_lora/final}"

# Paths (relative to the repository root).
GRPO_DATA="grpo/data/${TAG}"
GRPO_OUT="${OUT}/grpo"

mkdir -p "$GRPO_DATA" "$GRPO_OUT"
echo "INIT_ADAPTER=$INIT_ADAPTER  GRPO_DATA=$GRPO_DATA  GRPO_OUT=$GRPO_OUT"

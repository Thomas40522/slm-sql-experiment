python utils/evaluate.py \
  --predictions outputs/experiment1/bird_dev_full.jsonl \
  --db-root dev_databases \
  --output outputs/experiment1/evaluation_full.json \
  --max-rows 10000000

# python utils/evaluate.py \
#   --predictions outputs/experiment1/bird_dev_full_fresh.jsonl \
#   --db-root dev_databases \
#   --output outputs/experiment1/evaluation_full_fresh.json \
#   --max-rows 10000000

# python utils/evaluate.py \
#   --predictions outputs/experiment1/bird_dev_full_repair.jsonl \
#   --db-root dev_databases \
#   --output outputs/experiment1/evaluation_full_repair.json \
#   --max-rows 10000000
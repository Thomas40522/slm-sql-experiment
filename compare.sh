python utils/compare_repair.py \
  --initial outputs/experiment1/evaluation_full.json \
  --repaired outputs/experiment1/evaluation_full_fresh.json \
  --output outputs/experiment1/fresh_comparison.json

 python utils/compare_repair.py \
  --initial outputs/experiment1/evaluation_full.json \
  --repaired outputs/experiment1/evaluation_full_repair.json \
  --output outputs/experiment1/repair_comparison.json
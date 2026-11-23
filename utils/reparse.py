import json
from pathlib import Path

from generate.run_model import extract_sql

source = Path("outputs/bird_dev_full.jsonl")
destination = Path("outputs/bird_dev_full_reparsed.jsonl")

with source.open(encoding="utf-8") as src, destination.open(
    "x", encoding="utf-8"
) as dst:
    for line in src:
        if not line.strip():
            continue
        record = json.loads(line)
        record["predicted_sql"] = extract_sql(record.get("raw_response", ""))
        dst.write(json.dumps(record, ensure_ascii=False) + "\n")

print(f"Saved reparsed predictions to {destination}")
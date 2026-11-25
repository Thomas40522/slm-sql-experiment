"""Hold out a tuning set of BIRD-train questions, split by database.

Subcommands:
  choose  pick tuning databases and save data/bird/train_split.json
  subset  copy one prediction file + its evaluation, keeping only tune IDs
          (to evaluate fine-tuned models with run_regenerate.py on the tune set)

Splitting by db_id means the tuning score measures repair on unseen schemas,
as the BIRD dev set does.
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TRAIN_PATH = ROOT / "data" / "bird" / "train_sql_generate_omnisql_bird.json"
SPLIT_PATH = ROOT / "data" / "bird" / "train_split.json"


def choose(args):
    examples = json.loads(args.train.read_text(encoding="utf-8"))
    per_db = Counter(example["db_id"] for example in examples)

    rng = random.Random(args.seed)
    db_ids = sorted(per_db)
    rng.shuffle(db_ids)

    # Add whole databases until the tuning set reaches the target size,
    # skipping any database large enough to overshoot it by itself.
    tune_db_ids, tune_count = [], 0
    for db_id in db_ids:
        if tune_count >= args.target:
            break
        if per_db[db_id] > args.target:
            continue
        tune_db_ids.append(db_id)
        tune_count += per_db[db_id]

    split = {
        "seed": args.seed,
        "target_questions": args.target,
        "tune_db_ids": sorted(tune_db_ids),
        "tune_questions": tune_count,
        "train_questions": len(examples) - tune_count,
        "tune_ids": sorted(
            str(example["id"]) for example in examples
            if example["db_id"] in set(tune_db_ids)
        ),
    }
    if args.output.exists() and not args.overwrite:
        raise SystemExit(f"{args.output} exists. Use --overwrite to replace it.")
    args.output.write_text(json.dumps(split, indent=2), encoding="utf-8")
    print(f"Tune: {tune_count} questions in {len(tune_db_ids)} databases")
    print(f"Train: {split['train_questions']} questions")
    print(f"Saved to {args.output}")


def subset(args):
    split = json.loads(args.split.read_text(encoding="utf-8"))
    keep = set(split["tune_ids"])

    with args.predictions.open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in file if line.strip()]
    kept_rows = [row for row in rows if str(row["id"]) in keep]

    evaluation = json.loads(args.evaluation.read_text(encoding="utf-8"))
    evaluation["details"] = [
        row for row in evaluation["details"] if str(row["id"]) in keep
    ]
    evaluation["skipped_references"] = [
        row for row in evaluation.get("skipped_references", [])
        if str(row["id"]) in keep
    ]
    evaluation["summary"] = {"note": "tune subset; rerun evaluate.py for scores"}

    args.out_predictions.parent.mkdir(parents=True, exist_ok=True)
    with args.out_predictions.open("w", encoding="utf-8") as file:
        for row in kept_rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    args.out_evaluation.write_text(
        json.dumps(evaluation, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Kept {len(kept_rows)} predictions and "
          f"{len(evaluation['details'])} evaluation rows")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("choose")
    p.add_argument("--train", type=Path, default=TRAIN_PATH)
    p.add_argument("--output", type=Path, default=SPLIT_PATH)
    p.add_argument("--target", type=int, default=400,
                   help="Approximate number of tuning questions.")
    p.add_argument("--seed", type=int, default=6604)
    p.add_argument("--overwrite", action="store_true")
    p.set_defaults(func=choose)

    p = commands.add_parser("subset")
    p.add_argument("--split", type=Path, default=SPLIT_PATH)
    p.add_argument("--predictions", type=Path, required=True)
    p.add_argument("--evaluation", type=Path, required=True)
    p.add_argument("--out-predictions", type=Path, required=True)
    p.add_argument("--out-evaluation", type=Path, required=True)
    p.set_defaults(func=subset)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

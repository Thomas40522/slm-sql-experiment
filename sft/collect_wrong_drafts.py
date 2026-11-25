"""Collect wrong first-attempt SQL drafts and build their repair prompts.

Input: one or more (label, predictions JSONL, evaluation JSON) triples for the
BIRD train split, e.g. one greedy run and three sampled runs of the SAME model
you will fine-tune, so it learns to fix its own kind of mistake.

Output (one line per wrong draft):
  draft_id, id, db_id, split ("train" or "tune"), draft_source, draft_sql,
  draft_status, execution_text, prompt (the exact oracle-repair prompt used
  at evaluation time), gold_sql (labels only; never shown to the student).

Kept: drafts whose status is sql_error or wrong_result. Dropped: correct
drafts (nothing to repair), timeouts and missing SQL (they mostly teach
formatting, not reasoning), and duplicate drafts of the same question.

Example:
  python -m sft.collect_wrong_drafts \
    --draft greedy  outputs/slm/train_greedy.jsonl  outputs/slm/train_greedy_eval.json \
    --draft sample1 outputs/slm/train_sample1.jsonl outputs/slm/train_sample1_eval.json \
    --db-root data/bird/train_databases \
    --output sft/data/wrong_drafts.jsonl
"""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from generate.oracle_prompt import (
    PROMPT_VERSION,
    format_execution,
    make_oracle_repair_prompt,
    normalize_sql,
    run_preview,
)

ROOT = Path(__file__).resolve().parent.parent
KEEP_STATUSES = {"sql_error", "wrong_result"}


def load_jsonl(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def _preview_job(job):
    db_path, sql, timeout = job
    return run_preview(Path(db_path), sql, timeout)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--draft", nargs=3, action="append", required=True,
                        metavar=("LABEL", "PREDICTIONS", "EVALUATION"),
                        help="Repeat for each draft run. List the greedy run first.")
    parser.add_argument("--db-root", type=Path, required=True)
    parser.add_argument("--split", type=Path,
                        default=ROOT / "data" / "bird" / "train_split.json")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "sft" / "data" / "wrong_drafts.jsonl")
    parser.add_argument("--preview-timeout", type=float, default=30.0)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    tune_ids = set(json.loads(args.split.read_text(encoding="utf-8"))["tune_ids"])

    candidates = []          # in --draft order, so greedy wins dedupe ties
    seen = set()             # (question id, normalized SQL)
    dropped = Counter()

    for label, predictions_path, evaluation_path in args.draft:
        predictions = {str(row["id"]): row for row in load_jsonl(Path(predictions_path))}
        evaluation = json.loads(Path(evaluation_path).read_text(encoding="utf-8"))

        for result in evaluation["details"]:
            example_id = str(result["id"])
            prediction = predictions.get(example_id)
            if prediction is None:
                raise ValueError(f"{label}: ID {example_id} missing from predictions")
            if prediction.get("predicted_sql") != result.get("predicted_sql"):
                raise ValueError(f"{label}: SQL mismatch for ID {example_id}; "
                                 "use matching prediction and evaluation files")

            status = result["status"]
            if status not in KEEP_STATUSES:
                dropped[status] += 1
                continue

            key = (example_id, normalize_sql(result["predicted_sql"]))
            if key in seen:
                dropped["duplicate"] += 1
                continue
            seen.add(key)

            candidates.append({
                "draft_id": f"{example_id}::{label}",
                "id": example_id,
                "db_id": result["db_id"],
                "split": "tune" if example_id in tune_ids else "train",
                "question": result.get("question", ""),
                "draft_source": label,
                "draft_sql": result["predicted_sql"],
                "draft_status": status,
                "saved_error": result.get("error"),
                "original_prompt": prediction["prompt"],
                "gold_sql": result["reference_sql"],
            })

    # Re-run wrong-result drafts to get the columns and rows the model sees.
    jobs = [
        (str(args.db_root / c["db_id"] / f"{c['db_id']}.sqlite"),
         c["draft_sql"], args.preview_timeout)
        for c in candidates if c["draft_status"] == "wrong_result"
    ]
    print(f"Running {len(jobs)} previews with {args.workers} workers...")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        previews = iter(list(pool.map(_preview_job, jobs, chunksize=16)))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    kept = Counter()
    with args.output.open("w", encoding="utf-8") as file:
        for candidate in candidates:
            if candidate["draft_status"] == "wrong_result":
                preview = next(previews)
                if preview["status"] != "ok":
                    # Rare: the query now times out or fails. Drop it rather
                    # than show feedback that disagrees with its label.
                    dropped[f"preview_{preview['status']}"] += 1
                    continue
            else:
                preview = {"status": "sql_error", "error": candidate["saved_error"]}

            execution_text = format_execution(preview)
            record = {
                **{k: v for k, v in candidate.items() if k != "saved_error"},
                "execution_text": execution_text,
                "prompt": make_oracle_repair_prompt(
                    candidate["original_prompt"], candidate["draft_sql"], execution_text
                ),
                "prompt_version": PROMPT_VERSION,
            }
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
            kept[(record["split"], record["draft_status"], record["draft_source"])] += 1

    print(f"\nSaved {sum(kept.values())} wrong drafts to {args.output}")
    for (split, status, source), count in sorted(kept.items()):
        print(f"  {split:5s} {status:12s} {source:10s} {count}")
    print("Dropped:", dict(dropped))


if __name__ == "__main__":
    main()

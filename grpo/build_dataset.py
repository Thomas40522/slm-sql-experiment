"""Build the GRPO training and tuning files from wrong first-attempt drafts.

Input: wrong_drafts.jsonl from sft/collect_wrong_drafts.py (SFT step 05). Each
line already holds the oracle-repair prompt, the wrong draft y1 and the
reference SQL, and is marked "train" or "tune" by database.

Output in --output-dir, one JSON line per prompt:
  prompt      [{"role": "user", "content": <oracle-repair prompt>}]
  id, draft_id, db_id
  gold_sql    reference SQL (used by the reward only, never shown to the model)
  y1_sql      the wrong draft
  y1_correct  0 for every line (the protocol repairs wrong drafts only)
  y1_status   sql_error or wrong_result
  y1_source   which draft run it came from
plus build_stats.json. Files: train.jsonl and tune.jsonl.

Choices:
  - Only greedy drafts by default: at test time the model repairs the base
    model's greedy query. Add sampled drafts with --sources greedy sample1 ...
  - The train split is balanced with sft/balance.py (per question, per
    database, share of sql_error drafts, total size). The tune split is kept
    whole.
  - A prompt is dropped when its reference query does not finish under the
    reward's limits (--timeout, --max-rows): its reward could never be computed.

Example:
  python -m grpo.build_dataset \
    --drafts sft/data/sft/wrong_drafts.jsonl \
    --db-root train_databases \
    --output-dir grpo/data/sft
"""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from sft.balance import balance
from utils.evaluate import execute_sql

ROOT = Path(__file__).resolve().parent.parent


def reference_status(job):
    """Run one reference query under the reward's limits. Runs in a worker."""
    db_path, gold_sql, timeout, max_rows = job
    return execute_sql(Path(db_path), gold_sql, timeout, max_rows)["status"]


def to_record(draft):
    return {
        "id": draft["id"],
        "draft_id": draft["draft_id"],
        "db_id": draft["db_id"],
        "prompt": [{"role": "user", "content": draft["prompt"]}],
        "gold_sql": draft["gold_sql"],
        "y1_sql": draft["draft_sql"],
        "y1_correct": 0,
        "y1_status": draft["draft_status"],
        "y1_source": draft["draft_source"],
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--drafts", type=Path, required=True,
                        help="wrong_drafts.jsonl from sft/collect_wrong_drafts.py.")
    parser.add_argument("--db-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "grpo" / "data")
    parser.add_argument("--sources", nargs="+", default=["greedy"],
                        help="Draft runs to use (default: greedy).")
    parser.add_argument("--per-question", type=int, default=1)
    parser.add_argument("--per-db", type=int, default=250)
    parser.add_argument("--max-sql-error-share", type=float, default=0.4)
    parser.add_argument("--max-train-examples", type=int, default=0,
                        help="Cap on training prompts (0 = no cap).")
    parser.add_argument("--timeout", type=float, default=5.0,
                        help="Reward time limit per query, in seconds.")
    parser.add_argument("--max-rows", type=int, default=100000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=6604)
    args = parser.parse_args()

    with args.drafts.open(encoding="utf-8") as file:
        drafts = [json.loads(line) for line in file if line.strip()]

    dropped = Counter()
    kept = []
    for draft in drafts:
        if draft["draft_source"] not in args.sources:
            dropped["other_source"] += 1
            continue
        kept.append(draft)
    if not kept:
        raise SystemExit(f"No drafts from {args.sources} in {args.drafts}.")

    # Check each distinct reference query once.
    references = {}
    for draft in kept:
        db_path = args.db_root / draft["db_id"] / f"{draft['db_id']}.sqlite"
        if not db_path.is_file():
            raise FileNotFoundError(f"Database not found: {db_path}")
        references[(draft["db_id"], draft["gold_sql"])] = (
            str(db_path), draft["gold_sql"], args.timeout, args.max_rows
        )
    print(f"Checking {len(references)} reference queries "
          f"with {args.workers} workers...")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        statuses = dict(zip(
            references,
            pool.map(reference_status, references.values(), chunksize=16),
        ))

    usable = []
    for draft in kept:
        status = statuses[(draft["db_id"], draft["gold_sql"])]
        if status != "ok":
            dropped[f"reference_{status}"] += 1
            continue
        usable.append(draft)

    splits = {
        "train": balance(
            [d for d in usable if d["split"] == "train"], args.seed,
            per_question=args.per_question, per_db=args.per_db,
            max_sql_error_share=args.max_sql_error_share,
            max_items=args.max_train_examples,
        ),
        "tune": sorted(
            (d for d in usable if d["split"] == "tune"),
            key=lambda d: d["draft_id"],
        ),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "drafts_file": str(args.drafts),
        "sources": args.sources,
        "reward_limits": {"timeout": args.timeout, "max_rows": args.max_rows},
        "dropped": dict(dropped),
    }
    for name, items in splits.items():
        path = args.output_dir / f"{name}.jsonl"
        with path.open("w", encoding="utf-8", newline="\n") as file:
            for draft in items:
                file.write(json.dumps(to_record(draft), ensure_ascii=False) + "\n")
        summary[name] = {
            "prompts": len(items),
            "questions": len({d["id"] for d in items}),
            "databases": len({d["db_id"] for d in items}),
            "by_status": dict(Counter(d["draft_status"] for d in items)),
            "by_source": dict(Counter(d["draft_source"] for d in items)),
        }
    (args.output_dir / "build_stats.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

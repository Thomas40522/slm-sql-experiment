"""Verify teacher answers, balance them, and write TRL SFT files.

A teacher answer is kept only if ALL checks pass:
  1 parse      it has "Mistake:", "Fix:" and an extractable SQL query
  2 length     Mistake + Fix are at most --max-words words (short targets suit a small model)
  3 leak       it never refers to the hidden hint (gold, reference, ground truth...)
  4 changed    the corrected SQL differs from the draft (no copying)
  5 grounded   the Mistake text names a table/column/keyword/value that actually
               differs between the draft and the corrected SQL
  6 correct    the corrected SQL executes and returns the gold result
               (same comparison as utils/evaluate.py)
Checks 1-5 are cheap and run first; check 6 runs only on survivors.

Balancing (train split only): at most --per-question drafts per question
(greedy drafts preferred), at most --per-db examples per database, and
sql_error drafts at most --max-sql-error-share of the data.

Outputs in --output-dir:
  train.jsonl / tune.jsonl                  diagnosis + SQL completions
  train_sqlonly.jsonl / tune_sqlonly.jsonl  SQL-only completions (ablation)
  build_stats.json                          how many answers each check removed

Use --format think for models that answer as <think>...</think><answer>...</answer>
(check a few raw outputs of your model first), else --format plain.
"""

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from generate.oracle_prompt import normalize_sql
from generate.run_model import extract_sql
from utils.evaluate import execute_sql

ROOT = Path(__file__).resolve().parent.parent

LEAK = re.compile(
    r"\b(hint|gold (query|sql|answer|standard)|ground[\s-]?truth"
    r"|reference (query|sql|answer|solution)"
    r"|expected (answer|query|output|result)|i was given|was provided"
    r"|given (correct )?(query|sql|solution))\b",
    re.IGNORECASE,
)
TOKEN = re.compile(r"'[^']*'|\"[^\"]*\"|`[^`]*`|[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?")


def tokens(text):
    return {t.strip("'\"`").lower() for t in TOKEN.findall(text or "") if t.strip("'\"`")}


def parse(response):
    mistake = re.search(r"Mistake:\s*(.+?)(?=\n\s*Fix:)", response, re.DOTALL)
    fix = re.search(r"Fix:\s*(.+?)(?=```|$)", response, re.DOTALL)
    sql = extract_sql(response)
    if not (mistake and fix and sql):
        return None
    return mistake.group(1).strip(), fix.group(1).strip(), sql.strip()


def verify_question(job):
    """Run gold once per question, then each candidate SQL. Returns kept keys."""
    db_path, gold_sql, candidates, timeout, max_rows = job
    db_path = Path(db_path)
    gold = execute_sql(db_path, gold_sql, timeout, max_rows)
    if gold["status"] != "ok":
        return []
    gold_rows = set(gold["rows"])
    kept = []
    for key, sql in candidates:
        try:
            result = execute_sql(db_path, sql, timeout, max_rows)
        except RuntimeError:          # more rows than max_rows
            continue
        if result["status"] == "ok" and set(result["rows"]) == gold_rows:
            kept.append(key)
    return kept


def completion_text(fmt, mistake, fix, sql, sql_only):
    sql_block = f"```sql\n{sql}\n```"
    if fmt == "think":
        answer = f"<answer>\n{sql_block}\n</answer>"
        return answer if sql_only else f"<think>\nMistake: {mistake}\nFix: {fix}\n</think>\n{answer}"
    return sql_block if sql_only else f"Mistake: {mistake}\nFix: {fix}\n{sql_block}"


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--drafts", type=Path,
                        default=ROOT / "sft" / "data" / "wrong_drafts.jsonl")
    parser.add_argument("--targets", type=Path,
                        default=ROOT / "sft" / "data" / "targets_raw.jsonl")
    parser.add_argument("--db-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "sft" / "data")
    parser.add_argument("--format", choices=["plain", "think"], required=True)
    parser.add_argument("--max-words", type=int, default=120)
    parser.add_argument("--per-question", type=int, default=2)
    parser.add_argument("--per-db", type=int, default=40)
    parser.add_argument("--max-sql-error-share", type=float, default=0.4)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--max-rows", type=int, default=100000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=6604)
    args = parser.parse_args()

    rng = random.Random(args.seed)

    with args.drafts.open(encoding="utf-8") as file:
        drafts = {
            d["draft_id"]: d
            for d in (json.loads(line) for line in file if line.strip())
        }
    with args.targets.open(encoding="utf-8") as file:
        answers = [json.loads(line) for line in file if line.strip()]

    stats = Counter()
    survivors = {}            # (draft_id, sample) -> (mistake, fix, sql)
    for answer in answers:
        draft = drafts.get(answer["draft_id"])
        if draft is None:
            stats["unknown_draft"] += 1
            continue
        stats["answers"] += 1
        parsed = None if answer.get("hit_token_limit") else parse(answer["response"])
        if parsed is None:
            stats["fail_1_parse"] += 1
            continue
        mistake, fix, sql = parsed
        if len(f"{mistake} {fix}".split()) > args.max_words:
            stats["fail_2_length"] += 1
            continue
        # Only the prose: SQL literals such as 'Gold' are legitimate.
        if LEAK.search(f"{mistake} {fix}"):
            stats["fail_3_leak"] += 1
            continue
        if normalize_sql(sql) == normalize_sql(draft["draft_sql"]):
            stats["fail_4_unchanged"] += 1
            continue
        changed = tokens(draft["draft_sql"]) ^ tokens(sql)
        if not (tokens(mistake) & changed):
            stats["fail_5_ungrounded"] += 1
            continue
        survivors[(answer["draft_id"], answer["sample"])] = parsed

    # Check 6: execute survivors against gold, one job per question.
    by_question = defaultdict(list)
    for key, (_, _, sql) in survivors.items():
        by_question[drafts[key[0]]["id"]].append((key, sql))
    jobs = []
    for question_id, candidates in by_question.items():
        draft = drafts[candidates[0][0][0]]
        db_path = args.db_root / draft["db_id"] / f"{draft['db_id']}.sqlite"
        jobs.append((str(db_path), draft["gold_sql"], candidates,
                     args.timeout, args.max_rows))
    print(f"Executing {len(survivors)} candidate fixes for {len(jobs)} questions...")
    verified = set()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for kept in pool.map(verify_question, jobs, chunksize=4):
            verified.update(tuple(key) for key in kept)
    stats["fail_6_incorrect"] = len(survivors) - len(verified)
    stats["passed"] = len(verified)

    # One answer per draft (random among its passing samples).
    per_draft = defaultdict(list)
    for key in verified:
        per_draft[key[0]].append(key)
    chosen = {draft_id: rng.choice(sorted(keys)) for draft_id, keys in per_draft.items()}

    def build(split):
        items = [drafts[d] for d in chosen if drafts[d]["split"] == split]
        rng.shuffle(items)
        if split == "train":
            # Greedy drafts first, then cap per question and per database.
            items.sort(key=lambda d: d["draft_source"] != "greedy")
            per_q, per_db, capped = Counter(), Counter(), []
            for d in items:
                if per_q[d["id"]] >= args.per_question or per_db[d["db_id"]] >= args.per_db:
                    continue
                per_q[d["id"]] += 1
                per_db[d["db_id"]] += 1
                capped.append(d)
            errors = [d for d in capped if d["draft_status"] == "sql_error"]
            others = [d for d in capped if d["draft_status"] != "sql_error"]
            max_errors = int(args.max_sql_error_share / (1 - args.max_sql_error_share) * len(others))
            if len(errors) > max_errors:
                errors = rng.sample(errors, max_errors)
            items = errors + others
            rng.shuffle(items)
        return items

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = {"checks": dict(stats), "format": args.format}
    for split in ("train", "tune"):
        items = build(split)
        for sql_only, suffix in ((False, ""), (True, "_sqlonly")):
            path = args.output_dir / f"{split}{suffix}.jsonl"
            with path.open("w", encoding="utf-8") as file:
                for d in items:
                    mistake, fix, sql = survivors[chosen[d["draft_id"]]]
                    file.write(json.dumps({
                        "draft_id": d["draft_id"],
                        "id": d["id"],
                        "db_id": d["db_id"],
                        "draft_status": d["draft_status"],
                        "draft_source": d["draft_source"],
                        "prompt": [{"role": "user", "content": d["prompt"]}],
                        "completion": [{"role": "assistant", "content":
                                        completion_text(args.format, mistake, fix, sql, sql_only)}],
                    }, ensure_ascii=False) + "\n")
        summary[split] = {
            "examples": len(items),
            "by_status": dict(Counter(d["draft_status"] for d in items)),
            "by_source": dict(Counter(d["draft_source"] for d in items)),
            "databases": len({d["db_id"] for d in items}),
        }
    (args.output_dir / "build_stats.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

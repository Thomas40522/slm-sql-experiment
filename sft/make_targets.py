"""Generate target diagnoses + corrected SQL with a teacher model.

For each wrong draft, the teacher sees the exact student prompt PLUS a hidden
hint: one correct SQL for the question. Knowing the answer lets the teacher
find the real mistake far more often; it is told to write as if it found the
mistake itself. The hint is NOT stored in the training data, and
sft/filter_and_build.py drops any answer that refers to it.

Output: sft/data/targets_raw.jsonl with one line per (draft_id, sample).
The run resumes: finished (draft_id, sample) pairs are skipped.

Example (Slurm, H200):
  python -m sft.make_targets --teacher Qwen/Qwen2.5-Coder-32B-Instruct \
    --input sft/data/wrong_drafts.jsonl --output sft/data/targets_raw.jsonl \
    --samples 2 --batch-size 8
"""

import argparse
import json
from pathlib import Path

from tqdm import tqdm

from generate.run_model import generate_responses, load_model

ROOT = Path(__file__).resolve().parent.parent

HINT = """

[Hint for you only. Never mention it.]
A correct query for this question is:
```sql
{gold_sql}
```
Write your answer as if you found the mistake yourself, using only the question,
the schema, the previous query and its execution result. Do not say that you
were given a correct query. Use exactly this format:

Mistake: <1-3 sentences naming the specific wrong part of the previous query
(table, join, column, filter value, aggregation, grouping, ordering, or output
columns) and why it does not answer the question>
Fix: <one sentence describing the change>
```sql
<the corrected query>
```
"""


def teacher_prompt(record):
    return record["prompt"] + HINT.format(gold_sql=record["gold_sql"])


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--teacher", default="Qwen/Qwen2.5-Coder-32B-Instruct")
    parser.add_argument("--input", type=Path,
                        default=ROOT / "sft" / "data" / "wrong_drafts.jsonl")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "sft" / "data" / "targets_raw.jsonl")
    parser.add_argument("--splits", default="train,tune",
                        help="Comma-separated splits to generate for.")
    parser.add_argument("--samples", type=int, default=2,
                        help="Teacher answers per draft (more = higher yield).")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=6604)
    parser.add_argument("--limit", type=int, default=0,
                        help="Only the first N drafts (0 = all). Use for a pilot.")
    args = parser.parse_args()

    splits = set(args.splits.split(","))
    with args.input.open(encoding="utf-8") as file:
        drafts = [json.loads(line) for line in file if line.strip()]
    drafts = [d for d in drafts if d["split"] in splits]
    if args.limit:
        drafts = drafts[:args.limit]

    done = set()
    if args.output.exists():
        with args.output.open(encoding="utf-8") as file:
            for line in file:
                if line.strip():
                    row = json.loads(line)
                    done.add((row["draft_id"], row["sample"]))

    jobs = [
        (draft, sample)
        for sample in range(args.samples)
        for draft in drafts
        if (draft["draft_id"], sample) not in done
    ]
    print(f"Drafts: {len(drafts)} | samples each: {args.samples} | "
          f"already done: {len(done)} | to generate: {len(jobs)}")
    if not jobs:
        return

    # Similar lengths in a batch waste less padding.
    jobs.sort(key=lambda job: len(job[0]["prompt"]))

    model, tokenizer = load_model(args.teacher)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    with args.output.open("a", encoding="utf-8") as output_file, \
            tqdm(total=len(jobs), desc="Teacher") as progress:
        for start in range(0, len(jobs), args.batch_size):
            batch = jobs[start:start + args.batch_size]
            responses = generate_responses(
                model, tokenizer,
                [teacher_prompt(draft) for draft, _ in batch],
                do_sample=True,
                temperature=args.temperature,
                top_p=args.top_p,
                seed=args.seed + start,
            )
            for (draft, sample), (response, hit_limit) in zip(batch, responses):
                output_file.write(json.dumps({
                    "draft_id": draft["draft_id"],
                    "sample": sample,
                    "teacher": args.teacher,
                    "response": response,
                    "hit_token_limit": hit_limit,
                }, ensure_ascii=False) + "\n")
            output_file.flush()
            progress.update(len(batch))


if __name__ == "__main__":
    main()

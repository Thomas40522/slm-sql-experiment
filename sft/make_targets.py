"""Generate target diagnoses + corrected SQL with a teacher model.

For each wrong draft, the teacher sees the exact student prompt PLUS a hidden
hint: one correct SQL for the question. Knowing the answer lets the teacher
find the real mistake far more often; it is told to write as if it found the
mistake itself. The hint is NOT stored in the training data, and
sft/filter_and_build.py drops any answer that refers to it.

Output: sft/data/targets_raw.jsonl with one line per (draft_id, sample).
The run resumes: finished (draft_id, sample) pairs are skipped.

gpt-oss teachers write their reasoning in an "analysis" channel and the answer
in a "final" channel (OpenAI's harmony format). Only the final channel is
saved as "response", because the reasoning often quotes the hidden hint. The
full output is kept in "raw_response" for debugging.

Example (Slurm, H200):
  python -m sft.make_targets --teacher openai/gpt-oss-20b \
    --input sft/data/wrong_drafts.jsonl --output sft/data/targets_raw.jsonl \
    --samples 2 --batch-size 8
"""

import argparse
import json
import re
from pathlib import Path

from tqdm import tqdm

from generate.run_model import generate_responses, load_model
from sft.balance import balance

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


def is_harmony(teacher):
    return "gpt-oss" in teacher.lower()


FINAL_CHANNEL = "<|channel|>final<|message|>"


def final_channel(raw):
    """Text of the last final-channel message, or "" if the model never got
    there (e.g. its reasoning used up the token budget)."""
    position = raw.rfind(FINAL_CHANNEL)
    if position < 0:
        return ""
    text = raw[position + len(FINAL_CHANNEL):]
    text = re.split(r"<\|(?:return|end|call)\|>", text, maxsplit=1)[0]
    return text.strip()


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--teacher", default="openai/gpt-oss-20b")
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
    parser.add_argument("--max-drafts", type=int, default=10000,
                        help="Balanced subset of train drafts sent to the teacher "
                             "(0 = all). Tune drafts are always all kept.")
    parser.add_argument("--per-question", type=int, default=2)
    parser.add_argument("--per-db", type=int, default=250)
    parser.add_argument("--max-sql-error-share", type=float, default=0.4)
    parser.add_argument("--limit", type=int, default=0,
                        help="Only the first N selected drafts (0 = all). Use for a pilot.")
    parser.add_argument("--max-new-tokens", type=int, default=2048,
                        help="Room for reasoning + answer (gpt-oss reasons first).")
    parser.add_argument("--reasoning-effort", choices=["low", "medium", "high"],
                        default="low",
                        help="gpt-oss only. Low is fast; the hint makes the task easy.")
    parser.add_argument("--attn-implementation", default=None,
                        help="Default: eager for gpt-oss, sdpa otherwise.")
    args = parser.parse_args()

    splits = set(args.splits.split(","))
    with args.input.open(encoding="utf-8") as file:
        drafts = [json.loads(line) for line in file if line.strip()]
    drafts = [d for d in drafts if d["split"] in splits]
    train = balance(
        [d for d in drafts if d["split"] == "train"], args.seed,
        per_question=args.per_question, per_db=args.per_db,
        max_sql_error_share=args.max_sql_error_share, max_items=args.max_drafts,
    )
    tune = [d for d in drafts if d["split"] == "tune"]
    print(f"Selected {len(train)} train drafts (balanced) + {len(tune)} tune drafts")
    drafts = train + tune
    if args.limit:
        drafts = drafts[:args.limit]   # train drafts come first, in random order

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

    harmony = is_harmony(args.teacher)
    attn = args.attn_implementation or ("eager" if harmony else "sdpa")
    model, tokenizer = load_model(args.teacher, attn_implementation=attn)
    generation_settings = {"max_new_tokens": args.max_new_tokens}
    if harmony:
        # Keep the channel markers so the final answer can be cut out.
        generation_settings["skip_special_tokens"] = False
        generation_settings["chat_template_kwargs"] = {
            "reasoning_effort": args.reasoning_effort
        }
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
                **generation_settings,
            )
            for (draft, sample), (raw, hit_limit) in zip(batch, responses):
                record = {
                    "draft_id": draft["draft_id"],
                    "sample": sample,
                    "teacher": args.teacher,
                    "response": final_channel(raw) if harmony else raw,
                    "hit_token_limit": hit_limit,
                }
                if harmony:
                    record["raw_response"] = raw
                output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            output_file.flush()
            progress.update(len(batch))


if __name__ == "__main__":
    main()

"""R5: review the previous SQL, decide KEEP or REVISE, then regenerate without it.

Two model calls per question:
  1. Critique call: the model sees the original prompt, the previous SQL and
     the execution feedback. It lists problems and ends with a verdict line,
     "VERDICT: KEEP" or "VERDICT: REVISE".
  2. Regenerate call: the model sees the original prompt and the listed
     problems, but NOT the previous SQL. It writes a new query from scratch.

Variants (--variant):
  verdict  On KEEP, return the previous SQL unchanged. On REVISE, regenerate.
  force    Always regenerate, whatever the verdict says.
  oracle   Upper bound, not a method. Uses gold correctness labels:
           correct originals are returned unchanged with no model call;
           wrong originals get a line saying the SQL is wrong, then regenerate.
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from tqdm import tqdm

from generate.run_model import (
    MODEL_NAME,
    MAX_NEW_TOKENS,
    load_model,
    generate_responses,
)
from generate.run_regenerate import (
    extract_sql,
    load_saved_predictions,
    make_feedback,
    sha256_file,
    stable_seed,
    write_jsonl,
    write_metadata,
)

ROOT = Path(__file__).resolve().parent.parent
PROMPT_VERSION = "r5-v1"
MAX_ISSUE_CHARS = 1200


def make_critique_prompt(original_prompt, previous_sql, feedback, oracle_wrong):
    sql_text = previous_sql or "(No SQL was extracted from the previous response.)"
    oracle_line = (
        "\nNote: this SQL is known to return the wrong answer.\n"
        if oracle_wrong
        else ""
    )

    return f"""{original_prompt}

Previous SQL:
```sql
{sql_text}
```

Execution feedback:
{feedback}
{oracle_line}
Review the previous SQL. Do not write a new query in this step.
Check it against the question and the evidence: the tables it reads, how it
joins them, its filters, its grouping and aggregation, and the columns it
returns.
List each problem you find on its own line, starting with "- ".
If you find no problem, write "- none".
On the last line, write exactly one of:
VERDICT: KEEP
VERDICT: REVISE
"""


def make_regenerate_prompt(original_prompt, issues):
    return f"""{original_prompt}

A reviewer checked an earlier attempt at this question and noted these problems:
{issues}

Write a new SQLite query from scratch that answers the question and avoids
these problems. Return one final SQLite query inside a single SQL code block.
Do not include multiple alternatives.
"""


def parse_critique(response):
    """Return (verdict, verdict_parsed, issues_text)."""
    text = response.strip()

    # Drop reasoning. An unfinished <think> section carries no usable notes.
    lowered = text.lower()
    if "<think>" in lowered and "</think>" not in lowered:
        text = ""
    else:
        text = re.sub(
            r"<think>.*?</think>",
            "",
            text,
            flags=re.DOTALL | re.IGNORECASE,
        )

    verdicts = re.findall(
        r"VERDICT\s*:\s*\**\s*(KEEP|REVISE)",
        text,
        flags=re.IGNORECASE,
    )
    if verdicts:
        verdict = verdicts[-1].upper()
        verdict_parsed = True
    else:
        # Under combined accuracy a missed fix costs more than a regression.
        verdict = "REVISE"
        verdict_parsed = False

    # Remove code blocks so the old SQL does not leak into the regenerate call.
    notes = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    notes = re.sub(r"```.*", "", notes, flags=re.DOTALL)
    notes = re.sub(
        r"(?im)^.*VERDICT\s*:.*$",
        "",
        notes,
    )

    bullet_lines = [
        line.strip()
        for line in notes.splitlines()
        if re.match(r"^\s*(?:[-*•]|\d+[.)])\s+", line)
    ]

    if bullet_lines:
        issues = "\n".join(bullet_lines)
    else:
        issues = notes.strip()

    only_none = all(
        re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", line).strip().lower()
        in {"none", "none.", "no problem", "no problems"}
        for line in issues.splitlines()
        if line.strip()
    )

    if not issues.strip() or only_none:
        issues = "- No specific problem was identified."

    if len(issues) > MAX_ISSUE_CHARS:
        issues = issues[:MAX_ISSUE_CHARS].rsplit("\n", 1)[0]

    return verdict, verdict_parsed, issues


def main():
    parser = argparse.ArgumentParser(description="Run R5 (critique, then regenerate).")
    parser.add_argument(
        "--variant",
        choices=["verdict", "force", "oracle"],
        required=True,
    )
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=6604)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    if args.temperature <= 0 or not 0 < args.top_p <= 1:
        parser.error("Use temperature > 0 and 0 < top-p <= 1.")

    for name in ["predictions", "evaluation", "output"]:
        path = getattr(args, name)
        if not path.is_absolute():
            setattr(args, name, ROOT / path)

    with args.predictions.open(encoding="utf-8") as file:
        predictions = [json.loads(line) for line in file if line.strip()]

    evaluation = json.loads(args.evaluation.read_text(encoding="utf-8"))
    details = {str(row["id"]): row for row in evaluation.get("details", [])}
    skipped_ids = {
        str(row["id"]) for row in evaluation.get("skipped_references", [])
    }

    targets = []
    for prediction in predictions:
        example_id = str(prediction["id"])
        if example_id in skipped_ids:
            continue
        if example_id not in details:
            raise ValueError(f"ID {example_id} is absent from the evaluation.")
        if prediction["db_id"] != details[example_id]["db_id"]:
            raise ValueError(f"Database mismatch for ID {example_id}.")
        if prediction.get("predicted_sql") != details[example_id].get("predicted_sql"):
            raise ValueError(f"Previous SQL differs from evaluation for ID {example_id}.")
        targets.append(prediction)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    metadata_path = args.output.with_suffix(".metadata.json")

    expected_metadata = {
        "method": "r5",
        "variant": args.variant,
        "model": MODEL_NAME,
        "predictions_sha256": sha256_file(args.predictions),
        "evaluation_sha256": sha256_file(args.evaluation),
        "seed": args.seed,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_new_tokens": MAX_NEW_TOKENS,
        "prompt_version": PROMPT_VERSION,
        "batch_size": args.batch_size,
    }

    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        for key, expected in expected_metadata.items():
            if metadata.get(key) != expected:
                raise ValueError(f"Cannot resume: '{key}' changed. Choose another --output.")
    else:
        if args.output.exists() and args.output.stat().st_size > 0:
            raise ValueError("The output exists but its metadata is missing.")
        write_metadata(metadata_path, expected_metadata)

    saved = load_saved_predictions(args.output)
    completed_ids = {str(record["id"]) for record in saved}
    remaining = [p for p in targets if str(p["id"]) not in completed_ids]

    print(f"Variant: {args.variant}")
    print(f"Target examples: {len(targets)}")
    print(f"Already saved: {len(saved)}")
    print(f"Remaining: {len(remaining)}")

    if remaining:
        model, tokenizer = load_model()

        def run(prompts, batch_ids, stage):
            if not prompts:
                return []
            seed = stable_seed(
                args.seed,
                json.dumps(batch_ids, separators=(",", ":")),
                f"r5-{args.variant}-{stage}",
            )
            return generate_responses(
                model,
                tokenizer,
                prompts,
                do_sample=True,
                temperature=args.temperature,
                top_p=args.top_p,
                seed=seed,
            )

        with (
            args.output.open("a", encoding="utf-8") as output_file,
            tqdm(
                total=len(targets),
                initial=len(saved),
                desc=f"R5 {args.variant}",
                unit="example",
            ) as progress,
        ):
            for start in range(0, len(remaining), args.batch_size):
                batch = remaining[start:start + args.batch_size]
                records = {}

                # Oracle: correct originals are kept with no model call.
                to_review = []
                for prediction in batch:
                    example_id = str(prediction["id"])
                    result = details[example_id]
                    if args.variant == "oracle" and result["correct"]:
                        records[example_id] = {
                            "verdict": "ORACLE_SKIP",
                            "verdict_parsed": False,
                            "critique_prompt": None,
                            "critique_response": None,
                            "issues": None,
                            "regenerated": False,
                            "prompt": None,
                            "raw_response": None,
                            "predicted_sql": prediction.get("predicted_sql"),
                            "hit_token_limit": False,
                        }
                    else:
                        to_review.append(prediction)

                # Call 1: critique.
                critique_prompts = []
                for prediction in to_review:
                    result = details[str(prediction["id"])]
                    critique_prompts.append(
                        make_critique_prompt(
                            prediction["prompt"],
                            prediction.get("predicted_sql"),
                            make_feedback(result.get("status", ""), result.get("error")),
                            oracle_wrong=(args.variant == "oracle"),
                        )
                    )

                critique_ids = [str(p["id"]) for p in to_review]
                critiques = run(critique_prompts, critique_ids, "critique")

                # Call 2: regenerate without the previous SQL.
                to_regenerate = []
                regenerate_prompts = []
                for prediction, critique_prompt, (critique, critique_cut) in zip(
                    to_review, critique_prompts, critiques
                ):
                    example_id = str(prediction["id"])
                    verdict, verdict_parsed, issues = parse_critique(critique)

                    records[example_id] = {
                        "verdict": verdict,
                        "verdict_parsed": verdict_parsed,
                        "critique_prompt": critique_prompt,
                        "critique_response": critique,
                        "critique_hit_token_limit": critique_cut,
                        "issues": issues,
                        "regenerated": False,
                        "prompt": None,
                        "raw_response": None,
                        "predicted_sql": prediction.get("predicted_sql"),
                        "hit_token_limit": False,
                    }

                    keep = args.variant == "verdict" and verdict == "KEEP"
                    if not keep:
                        to_regenerate.append(example_id)
                        regenerate_prompts.append(
                            make_regenerate_prompt(prediction["prompt"], issues)
                        )

                regenerated = run(regenerate_prompts, to_regenerate, "regenerate")

                for example_id, prompt, (response, cut) in zip(
                    to_regenerate, regenerate_prompts, regenerated
                ):
                    records[example_id].update({
                        "regenerated": True,
                        "prompt": prompt,
                        "raw_response": response,
                        "predicted_sql": extract_sql(response),
                        "hit_token_limit": cut,
                    })

                for prediction in batch:
                    example_id = str(prediction["id"])
                    write_jsonl(output_file, {
                        "id": prediction["id"],
                        "db_id": prediction["db_id"],
                        "question": prediction.get("question", ""),
                        "previous_sql": prediction.get("predicted_sql"),
                        **records[example_id],
                    })
                    progress.update(1)

    # Verdict summary, split by whether the original was correct.
    saved = load_saved_predictions(args.output)
    table = Counter()
    parsed = 0
    for record in saved:
        original = "orig_correct" if details[str(record["id"])]["correct"] else "orig_wrong"
        table[(original, record["verdict"])] += 1
        parsed += bool(record.get("verdict_parsed"))

    print("\n=== R5 verdict summary")
    print(f"Verdict line parsed: {parsed}/{len(saved)}")
    for original in ["orig_correct", "orig_wrong"]:
        row = {
            verdict: table[(original, verdict)]
            for verdict in ["KEEP", "REVISE", "ORACLE_SKIP"]
        }
        print(f"{original:13s} {row}")


if __name__ == "__main__":
    main()

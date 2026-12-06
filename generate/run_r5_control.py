"""Control for two-stage repair: the second stage without the error list.

One model call per question. The prompt is the second-stage prompt of
run_r5.py with the list of errors removed. Comparing this run with
two-stage repair isolates the effect of the model's own error list;
comparing it with Fresh isolates the effect of the added instruction.
"""

import argparse
import json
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
    sha256_file,
    stable_seed,
    write_jsonl,
    write_metadata,
)

ROOT = Path(__file__).resolve().parent.parent
PROMPT_VERSION = "r5-control-v1"


def make_control_prompt(original_prompt):
    return f"""{original_prompt}

A reviewer checked an earlier attempt at this question and found that it may
contain errors.

Write a new SQLite query from scratch that answers the question. Return one
final SQLite query inside a single SQL code block.
Do not include multiple alternatives.
"""


def main():
    parser = argparse.ArgumentParser(description="Second stage without the error list.")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=6604)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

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
        targets.append(prediction)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    metadata_path = args.output.with_suffix(".metadata.json")

    expected_metadata = {
        "method": "r5-control",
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

    print(f"Target examples: {len(targets)}")
    print(f"Already saved: {len(saved)}")
    print(f"Remaining: {len(remaining)}")

    if not remaining:
        return

    model, tokenizer = load_model()

    with (
        args.output.open("a", encoding="utf-8") as output_file,
        tqdm(
            total=len(targets),
            initial=len(saved),
            desc="R5 control",
            unit="example",
        ) as progress,
    ):
        for start in range(0, len(remaining), args.batch_size):
            batch = remaining[start:start + args.batch_size]
            prompts = [make_control_prompt(p["prompt"]) for p in batch]
            batch_ids = [str(p["id"]) for p in batch]
            seed = stable_seed(
                args.seed,
                json.dumps(batch_ids, separators=(",", ":")),
                "r5-control-regenerate",
            )
            responses = generate_responses(
                model,
                tokenizer,
                prompts,
                do_sample=True,
                temperature=args.temperature,
                top_p=args.top_p,
                seed=seed,
            )

            for prediction, prompt, (response, cut) in zip(batch, prompts, responses):
                write_jsonl(output_file, {
                    "id": prediction["id"],
                    "db_id": prediction["db_id"],
                    "question": prediction.get("question", ""),
                    "previous_sql": prediction.get("predicted_sql"),
                    "prompt": prompt,
                    "raw_response": response,
                    "predicted_sql": extract_sql(response),
                    "hit_token_limit": cut,
                })
                progress.update(1)


if __name__ == "__main__":
    main()

import argparse
import json
from pathlib import Path

import torch
import transformers
from tqdm import tqdm

from run_model import (
    MODEL_NAME,
    MAX_NEW_TOKENS,
    load_model,
    generate_response,
    extract_sql,
)


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "bird"
DATA_PATH = DATA_DIR / "dev_sql_generate_omnisql_bird.json"


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=10,
        help="Number of examples to run. Use 0 for the entire dataset.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs" / "bird_first10.jsonl",
        help="Where to save predictions.",
    )

    args = parser.parse_args()

    if args.limit < 0:
        parser.error("--limit must be zero or positive.")

    # Avoid accidentally overwriting a previous experiment.
    if args.output.exists():
        raise FileExistsError(
            f"{args.output} already exists. Choose a different --output."
        )

    with DATA_PATH.open(encoding="utf-8") as file:
        examples = json.load(file)

    if args.limit > 0:
        examples = examples[:args.limit]

    if not examples:
        raise ValueError("No examples to run.")

    dataset_info = json.loads(
        (DATA_DIR / "dataset_info.json").read_text(encoding="utf-8")
    )

    # Load once, outside the question loop.
    model, tokenizer = load_model()

    args.output.parent.mkdir(parents=True, exist_ok=True)

    run_info = {
        "model": MODEL_NAME,
        "model_revision": getattr(model.config, "_commit_hash", None),
        "dataset": dataset_info,
        "num_examples": len(examples),
        "example_ids": [example["id"] for example in examples],
        "do_sample": False,
        "max_new_tokens": MAX_NEW_TOKENS,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
    }

    metadata_path = args.output.with_suffix(".metadata.json")
    metadata_path.write_text(
        json.dumps(run_info, indent=2),
        encoding="utf-8",
    )

    extracted_count = 0
    truncated_count = 0

    # JSONL saves one record per line, immediately after each generation.
    with args.output.open("x", encoding="utf-8") as output_file:
        for example in tqdm(examples, desc="Generating SQL"):

            # Use only input fields. Never include "sql" or "output".
            prompt = example["instruction"]

            extra_input = example.get("input", "")
            if extra_input:
                prompt += "\n\n" + extra_input

            response, hit_token_limit = generate_response(
                model,
                tokenizer,
                prompt,
            )

            predicted_sql = extract_sql(response)

            if predicted_sql is not None:
                extracted_count += 1
            if hit_token_limit:
                truncated_count += 1

            result = {
                "id": example["id"],
                "db_id": example["db_id"],
                "question": example.get("question", ""),
                "prompt": prompt,
                "raw_response": response,
                "predicted_sql": predicted_sql,
                "hit_token_limit": hit_token_limit,
            }

            output_file.write(
                json.dumps(result, ensure_ascii=False) + "\n"
            )
            output_file.flush()

    print(f"\nSaved predictions to: {args.output}")
    print(f"SQL extracted: {extracted_count}/{len(examples)}")
    print(f"Reached token limit: {truncated_count}/{len(examples)}")
    print("These are generation diagnostics, not execution accuracy.")


if __name__ == "__main__":
    main()
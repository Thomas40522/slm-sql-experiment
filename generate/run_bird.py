import argparse
import json
from pathlib import Path

import torch
import transformers
from tqdm import tqdm

from generate.run_model import (
    GENERATION_VERSION,
    MODEL_NAME,
    MAX_NEW_TOKENS,
    load_model,
    generate_responses,
    extract_sql,
)


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "bird"

# Prompt file and download manifest for each split (see utils/download_bird.py).
SPLIT_FILES = {
    "dev": ("dev_sql_generate_omnisql_bird.json", "dataset_info.json"),
    "train": ("train_sql_generate_omnisql_bird.json", "train_dataset_info.json"),
}


def load_saved_predictions(path):
    """Read completed records; remove an incomplete final line after a crash."""
    if not path.exists():
        return []

    records = []
    seen_ids = set()

    with path.open("rb+") as file:
        while True:
            line_start = file.tell()
            line = file.readline()

            if not line:
                break

            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError):
                # Only repair the final line. Corruption earlier in the
                # file should not silently discard subsequent results.
                if file.read().strip():
                    raise ValueError(
                        f"Invalid JSON before the end of {path}. "
                        "Inspect the file before resuming."
                    )

                file.seek(line_start)
                file.truncate()
                print("Removed an incomplete final output line.")
                break

            example_id = str(record["id"])

            if example_id in seen_ids:
                raise ValueError(f"Duplicate saved example ID: {example_id}")

            seen_ids.add(example_id)
            records.append(record)

        # A complete JSON record may have been saved without its newline.
        file.seek(0, 2)
        if file.tell() > 0:
            file.seek(-1, 2)
            if file.read(1) != b"\n":
                file.seek(0, 2)
                file.write(b"\n")

    return records


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=10,
        help="Total target examples, including saved ones. Use 0 for all.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs" / "bird_first10.jsonl",
        help="Prediction file. Existing records will be resumed.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Number of questions generated together.",
    )
    parser.add_argument(
        "--model",
        default=MODEL_NAME,
        help="Hugging Face model ID or local checkpoint (default: %(default)s).",
    )
    parser.add_argument(
        "--split",
        choices=sorted(SPLIT_FILES),
        default="dev",
        help="BIRD split to generate for (default: dev).",
    )

    args = parser.parse_args()

    if args.limit < 0:
        parser.error("--limit must be zero or positive.")

    data_filename, manifest_filename = SPLIT_FILES[args.split]
    data_path = DATA_DIR / data_filename

    with data_path.open(encoding="utf-8") as file:
        all_examples = json.load(file)

    examples_by_id = {
        str(example["id"]): example
        for example in all_examples
    }

    if len(examples_by_id) != len(all_examples):
        raise ValueError("Duplicate IDs in the dataset.")

    examples = all_examples[:args.limit] if args.limit > 0 else all_examples

    if not examples:
        raise ValueError("No examples to run.")

    dataset_info = json.loads(
        (DATA_DIR / manifest_filename).read_text(encoding="utf-8")
    )

    # Check settings before appending to an existing experiment.
    metadata_path = args.output.with_suffix(".metadata.json")
    previous_info = None

    if metadata_path.exists():
        previous_info = json.loads(
            metadata_path.read_text(encoding="utf-8")
        )

    if args.output.exists() and args.output.stat().st_size > 0:
        if previous_info is None:
            raise ValueError(
                "The output exists but its metadata file is missing. "
                "Restore the metadata before resuming."
            )

        expected_settings = {
            "model": args.model,
            "dataset": dataset_info,
            "do_sample": False,
            "max_new_tokens": MAX_NEW_TOKENS,
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "batch_size": args.batch_size,
            "generation_version": GENERATION_VERSION,
        }

        for key, expected in expected_settings.items():
            if previous_info.get(key) != expected:
                raise ValueError(
                    f"Cannot resume: '{key}' changed. "
                    "Use a new output file for a different configuration."
                )

    saved_predictions = load_saved_predictions(args.output)

    # Validate saved inputs against the current dataset.
    for record in saved_predictions:
        example_id = str(record["id"])

        if example_id not in examples_by_id:
            raise ValueError(f"Saved ID {example_id} is not in the dataset.")

        example = examples_by_id[example_id]
        prompt = example["instruction"]
        if example.get("input"):
            prompt += "\n\n" + example["input"]

        if record["db_id"] != example["db_id"] or record["prompt"] != prompt:
            raise ValueError(f"Saved input differs for ID {example_id}.")

    completed_ids = {
        str(record["id"])
        for record in saved_predictions
    }
    target_ids = {str(example["id"]) for example in examples}

    if completed_ids - target_ids:
        raise ValueError(
            "The file contains examples outside the requested --limit. "
            "Increase --limit or use --limit 0."
        )

    remaining_examples = [
        example
        for example in examples
        if str(example["id"]) not in completed_ids
    ]

    print(f"Target examples: {len(examples)}")
    print(f"Already saved: {len(saved_predictions)}")
    print(f"Remaining: {len(remaining_examples)}")

    if not remaining_examples:
        print("All requested examples are already generated.")
        return

    # Load only when there is more work to do.
    model, tokenizer = load_model(args.model)
    model_revision = getattr(model.config, "_commit_hash", None)

    if saved_predictions and previous_info is not None:
        if previous_info.get("model_revision") != model_revision:
            raise ValueError(
                "The model revision changed. Use the original checkpoint "
                "to resume, or choose a new output file."
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)

    run_info = {
        "model": args.model,
        "model_revision": model_revision,
        "dataset": dataset_info,
        "num_examples": len(examples),
        "example_ids": [example["id"] for example in examples],
        "do_sample": False,
        "max_new_tokens": MAX_NEW_TOKENS,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        # Both are checked when resuming (see expected_settings above).
        "batch_size": args.batch_size,
        "generation_version": GENERATION_VERSION,
    }

    metadata_path.write_text(
        json.dumps(run_info, indent=2),
        encoding="utf-8",
    )

    extracted_count = sum(
        record.get("predicted_sql") is not None
        for record in saved_predictions
    )
    truncated_count = sum(
        bool(record.get("hit_token_limit", False))
        for record in saved_predictions
    )

    # Append and flush each record so completed examples survive interruption.
    with (
        args.output.open("a", encoding="utf-8") as output_file,
        tqdm(
            total=len(examples),
            initial=len(saved_predictions),
            desc="Generating SQL",
            unit="example",
        ) as progress,
    ):
        for start in range(0, len(remaining_examples), args.batch_size):
            batch = remaining_examples[start:start + args.batch_size]

            prompts = []
            for example in batch:
                prompt = example["instruction"]
                if example.get("input"):
                    prompt += "\n\n" + example["input"]
                prompts.append(prompt)

            responses = generate_responses(
                model,
                tokenizer,
                prompts,
                do_sample=False,
            )

            for example, prompt, response_info in zip(
                batch, prompts, responses
            ):
                response, hit_token_limit = response_info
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
                progress.update(1)


if __name__ == "__main__":
    main()
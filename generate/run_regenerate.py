import argparse
import hashlib
import json
import re
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import GenerationConfig

from generate.run_model import (
    GENERATION_VERSION,
    MODEL_NAME,
    MAX_NEW_TOKENS,
    load_model,
    generate_responses,
)
from generate.oracle_prompt import (
    PROMPT_VERSION as ORACLE_PROMPT_VERSION,
    format_execution,
    make_oracle_repair_prompt,
    run_preview,
)

ROOT = Path(__file__).resolve().parent.parent


def stable_seed(base_seed, example_id, arm):
    value = f"{base_seed}:{example_id}:{arm}".encode()
    return int.from_bytes(hashlib.sha256(value).digest()[:4], "big")


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_metadata(path, metadata):
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    temporary_path.replace(path)

def write_jsonl(file, record):
    file.write(json.dumps(record, ensure_ascii=False) + "\n")
    file.flush()


def load_saved_predictions(path):
    """Load JSONL records and remove a damaged final line after a crash."""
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
                # Repair only a damaged final line; don't hide earlier corruption.
                if file.read().strip():
                    raise ValueError(
                        f"Invalid JSON before the end of {path}. "
                        "Inspect the file before resuming."
                    )
                file.seek(line_start)
                file.truncate()
                print(f"Removed incomplete final line from {path}")
                break

            example_id = str(record["id"])
            if example_id in seen_ids:
                raise ValueError(f"Duplicate saved ID {example_id} in {path}")
            seen_ids.add(example_id)
            records.append(record)

        # Ensure the next appended record starts on a new line.
        file.seek(0, 2)
        if file.tell() > 0:
            file.seek(-1, 2)
            if file.read(1) != b"\n":
                file.seek(0, 2)
                file.write(b"\n")

    return records


def generate_response(model, tokenizer, prompt, seed, temperature, top_p):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)

    input_length = inputs["input_ids"].shape[1]
    context_limit = model.config.max_position_embeddings
    if input_length + MAX_NEW_TOKENS > context_limit:
        raise ValueError(
            f"Context overflow: {input_length} + {MAX_NEW_TOKENS} "
            f"> {context_limit}"
        )

    config = GenerationConfig(
        do_sample=True,
        temperature=temperature,
        top_p=top_p,
        num_beams=1,
        max_new_tokens=MAX_NEW_TOKENS,
        eos_token_id=model.generation_config.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )

    with torch.inference_mode():
        output = model.generate(**inputs, generation_config=config)

    new_tokens = output[0, input_length:]
    response = tokenizer.decode(new_tokens, skip_special_tokens=True)

    eos_ids = config.eos_token_id
    if not isinstance(eos_ids, list):
        eos_ids = [eos_ids]

    hit_token_limit = (
        len(new_tokens) == MAX_NEW_TOKENS
        and new_tokens[-1].item() not in eos_ids
    )
    return response, hit_token_limit


def extract_sql(response):
    text = response.strip()

    if "<think>" in text.lower() and "</think>" not in text.lower():
        return None

    answer_blocks = re.findall(
        r"<answer>(.*?)</answer>",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if answer_blocks:
        text = answer_blocks[-1].strip()

    code_blocks = re.findall(
        r"```(?:sql|sqlite)?\s*(.*?)```",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    sql_blocks = [
        block.strip()
        for block in code_blocks
        if re.match(r"^(SELECT|WITH)\b", block.strip(), flags=re.IGNORECASE)
    ]
    if sql_blocks:
        return sql_blocks[-1]

    starts = list(re.finditer(r"(?im)^\s*(SELECT|WITH)\b", text))
    if starts:
        return text[starts[-1].start():].strip()

    return None


def make_feedback(status, error):
    # Don't reveal correctness labels, which depend on the reference SQL.
    if status == "sql_error":
        return (
            "SQLite execution failed with this error:\n"
            f"{error or '(no error text recorded)'}"
        )
    if status == "timeout":
        return (
            "The previous SQL timed out. Details: "
            f"{error or '(no details recorded)'}"
        )
    if status == "missing_sql":
        return "No SQL query was extracted from the previous response."
    if status == "too_many_rows":
        return f"The previous SQL returned too many rows. Details: {error}"
    return (
        "No SQLite execution error was recorded. The result rows and "
        "reference answer are withheld."
    )


def make_repair_prompt(original_prompt, previous_sql, feedback):
    sql_text = previous_sql or "(No SQL was extracted from the previous response.)"

    return f"""{original_prompt}

Previous SQL:
```sql
{sql_text}
```

Execution feedback:
{feedback}

Try again using this feedback. Return one final SQLite query inside a single SQL
code block. Do not include multiple alternatives.
"""


def main():
    parser = argparse.ArgumentParser(
        description="Run Fresh or error-cued Repair using saved evaluation feedback."
    )
    parser.add_argument(
        "--mode",
        choices=["fresh", "repair", "oracle_repair"],
        required=True,
        help=(
            "oracle_repair: only incorrect queries get a second call, told they "
            "are incorrect; correct queries are passed through unchanged."
        ),
    )
    parser.add_argument(
        "--model",
        default=MODEL_NAME,
        help="Hugging Face model ID or local checkpoint (default: %(default)s).",
    )
    parser.add_argument(
        "--db-root",
        type=Path,
        help="Database folder. Required for oracle_repair (execution preview).",
    )
    parser.add_argument(
        "--preview-timeout",
        type=float,
        default=30.0,
        help="Seconds allowed when re-running a wrong query for its preview.",
    )
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        help="Prediction JSONL. Defaults to outputs/fresh.jsonl or repair.jsonl.",
    )
    parser.add_argument("--seed", type=int, default=6604)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Number of questions generated together.",
    )
    args = parser.parse_args()

    if args.temperature <= 0 or not 0 < args.top_p <= 1:
        parser.error("Use temperature > 0 and 0 < top-p <= 1.")

    if args.mode == "oracle_repair":
        if args.db_root is None:
            parser.error("--db-root is required for --mode oracle_repair.")
        if not args.db_root.is_absolute():
            args.db_root = ROOT / args.db_root

    if not args.predictions.is_absolute():
        args.predictions = ROOT / args.predictions

    if not args.evaluation.is_absolute():
        args.evaluation = ROOT / args.evaluation

    if args.output is None:
        args.output = ROOT / "outputs" / f"{args.mode}.jsonl"
    elif not args.output.is_absolute():
        args.output = ROOT / args.output

    with args.predictions.open(encoding="utf-8") as file:
        predictions = [json.loads(line) for line in file if line.strip()]

    prediction_ids = [str(row["id"]) for row in predictions]
    if len(prediction_ids) != len(set(prediction_ids)):
        raise ValueError("Duplicate IDs in the input predictions.")

    evaluation = json.loads(
        args.evaluation.read_text(encoding="utf-8")
    )
    evaluation_rows = evaluation.get("details", [])
    details = {str(row["id"]): row for row in evaluation_rows}

    if len(details) != len(evaluation_rows):
        raise ValueError("Duplicate IDs in evaluation details.")

    skipped_ids = {
        str(row["id"])
        for row in evaluation.get("skipped_references", [])
    }

    # Both modes use the same scored examples.
    targets = []
    for prediction in predictions:
        example_id = str(prediction["id"])

        if example_id in skipped_ids:
            continue

        if example_id not in details:
            raise ValueError(
                f"ID {example_id} is absent from the evaluation. "
                "Check that the input files match."
            )

        if prediction["db_id"] != details[example_id]["db_id"]:
            raise ValueError(f"Database mismatch for ID {example_id}.")

        if "prompt" not in prediction:
            raise ValueError(f"No saved prompt for ID {example_id}.")

        targets.append(prediction)

    if not targets:
        raise ValueError("No scored examples are available.")

    def build_prompt(prediction):
        original_prompt = prediction["prompt"]

        if args.mode == "fresh":
            return original_prompt

        if args.mode == "oracle_repair":
            return build_oracle_prompt(prediction)

        result = details[str(prediction["id"])]
        previous_sql = prediction.get("predicted_sql")

        # Validate that feedback describes this exact previous query.
        if previous_sql != result.get("predicted_sql"):
            raise ValueError(
                f"Previous SQL differs from evaluation for ID {prediction['id']}. "
                "Use matching prediction and evaluation files."
            )

        feedback = make_feedback(
            result.get("status", ""),
            result.get("error"),
        )
        return make_repair_prompt(
            original_prompt,
            previous_sql,
            feedback,
        )

    def build_oracle_prompt(prediction):
        """Return None for correct queries: the protocol stops after call 1."""
        result = details[str(prediction["id"])]
        previous_sql = prediction.get("predicted_sql")

        if previous_sql != result.get("predicted_sql"):
            raise ValueError(
                f"Previous SQL differs from evaluation for ID {prediction['id']}. "
                "Use matching prediction and evaluation files."
            )

        if result["correct"]:
            return None

        if result["status"] in ("wrong_result", "too_many_rows"):
            db_id = prediction["db_id"]
            db_path = args.db_root / db_id / f"{db_id}.sqlite"
            preview = run_preview(db_path, previous_sql, args.preview_timeout)
        else:
            # sql_error, timeout or missing_sql: the saved error is enough.
            preview = {"status": result["status"], "error": result.get("error")}

        return make_oracle_repair_prompt(
            prediction["prompt"],
            previous_sql,
            format_execution(preview),
        )

    # Prepare and validate prompts before loading the model.
    prompts = {
        str(prediction["id"]): build_prompt(prediction)
        for prediction in targets
    }
    targets_by_id = {
        str(prediction["id"]): prediction
        for prediction in targets
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    metadata_path = args.output.with_suffix(".metadata.json")

    expected_metadata = {
        "mode": args.mode,
        "model": args.model,
        "predictions_sha256": sha256_file(args.predictions),
        "evaluation_sha256": sha256_file(args.evaluation),
        "seed": args.seed,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_new_tokens": MAX_NEW_TOKENS,
        "prompt_version": (
            ORACLE_PROMPT_VERSION
            if args.mode == "oracle_repair"
            else "fresh-repair-v2"
        ),
        "batch_size": args.batch_size,
        "generation_version": GENERATION_VERSION,
    }

    if metadata_path.exists():
        metadata = json.loads(
            metadata_path.read_text(encoding="utf-8")
        )
        for key, expected in expected_metadata.items():
            if metadata.get(key) != expected:
                raise ValueError(
                    f"Cannot resume: '{key}' changed. "
                    "Choose another --output."
                )
    else:
        if args.output.exists() and args.output.stat().st_size > 0:
            raise ValueError(
                "The output exists but its metadata is missing. "
                "Restore the metadata or choose another --output."
            )

        metadata = {
            **expected_metadata,
            "model_revision": None,
        }
        write_metadata(metadata_path, metadata)

    saved_predictions = load_saved_predictions(args.output)

    for record in saved_predictions:
        example_id = str(record["id"])

        if example_id not in targets_by_id:
            raise ValueError(f"Unexpected saved ID: {example_id}")

        if (
            record["db_id"] != targets_by_id[example_id]["db_id"]
            or record["prompt"] != prompts[example_id]
        ):
            raise ValueError(f"Saved input differs for ID {example_id}.")

    completed_ids = {
        str(record["id"])
        for record in saved_predictions
    }
    remaining = [
        prediction
        for prediction in targets
        if str(prediction["id"]) not in completed_ids
    ]

    print(f"Mode: {args.mode}")
    print(f"Target examples: {len(targets)}")
    print(f"Already saved: {len(saved_predictions)}")
    print(f"Remaining: {len(remaining)}")

    if not remaining:
        print("All requested predictions are already saved.")
        return

    # oracle_repair: correct queries need no second call. Save them unchanged
    # so the evaluation covers every question and its accuracy is the
    # protocol's final accuracy.
    passthrough = [
        prediction for prediction in remaining
        if prompts[str(prediction["id"])] is None
    ]
    remaining = [
        prediction for prediction in remaining
        if prompts[str(prediction["id"])] is not None
    ]

    if passthrough:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("a", encoding="utf-8") as output_file:
            for prediction in passthrough:
                write_jsonl(output_file, {
                    "id": prediction["id"],
                    "db_id": prediction["db_id"],
                    "question": prediction.get("question", ""),
                    "prompt": None,
                    "raw_response": None,
                    "predicted_sql": prediction.get("predicted_sql"),
                    "hit_token_limit": False,
                    "passed_through": True,
                })
        print(f"Passed through (already correct): {len(passthrough)}")

    if not remaining:
        print("No incorrect queries left to repair.")
        return

    model, tokenizer = load_model(args.model)
    model_revision = getattr(model.config, "_commit_hash", None)

    previous_revision = metadata.get("model_revision")
    if previous_revision is not None and previous_revision != model_revision:
        raise ValueError(
            "The model revision changed. Use the original checkpoint "
            "or choose another --output."
        )

    metadata["model_revision"] = model_revision
    write_metadata(metadata_path, metadata)

    with (
        args.output.open("a", encoding="utf-8") as output_file,
        tqdm(
            total=len(targets),
            initial=len(targets) - len(remaining),
            desc=f"Generating {args.mode}",
            unit="example",
        ) as progress,
    ):
        for start in range(0, len(remaining), args.batch_size):
            batch = remaining[start:start + args.batch_size]

            batch_ids = [str(prediction["id"]) for prediction in batch]
            batch_prompts = [
                prompts[example_id]
                for example_id in batch_ids
            ]

            # Seed this batch using its IDs and the selected experiment arm.
            batch_seed = stable_seed(
                args.seed,
                json.dumps(batch_ids, separators=(",", ":")),
                args.mode,
            )

            responses = generate_responses(
                model,
                tokenizer,
                batch_prompts,
                do_sample=True,
                temperature=args.temperature,
                top_p=args.top_p,
                seed=batch_seed,
            )

            for prediction, prompt, response_info in zip(
                batch, batch_prompts, responses
            ):
                response, hit_token_limit = response_info

                # Same seven fields as run_bird.py.
                record = {
                    "id": prediction["id"],
                    "db_id": prediction["db_id"],
                    "question": prediction.get("question", ""),
                    "prompt": prompt,
                    "raw_response": response,
                    "predicted_sql": extract_sql(response),
                    "hit_token_limit": hit_token_limit,
                }

                write_jsonl(output_file, record)
                progress.update(1)




if __name__ == "__main__":
    main()
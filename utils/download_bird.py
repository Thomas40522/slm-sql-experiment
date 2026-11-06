import json
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "bird"

REPO_ID = "cycloneboy/bird_train"
FILENAME = "dev_sql_generate_omnisql_bird.json"


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = DATA_DIR / "dataset_info.json"

    # Reuse the same dataset version on subsequent downloads.
    if manifest_path.exists():
        metadata = json.loads(manifest_path.read_text(encoding="utf-8"))
        revision = metadata["revision"]
    else:
        revision = HfApi().dataset_info(REPO_ID).sha

    downloaded_path = hf_hub_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        filename=FILENAME,
        revision=revision,
        local_dir=DATA_DIR,
    )

    with open(downloaded_path, encoding="utf-8") as file:
        examples = json.load(file)

    required_fields = {"id", "db_id", "instruction", "sql"}

    for example in examples:
        missing = required_fields - example.keys()
        if missing:
            raise ValueError(f"Missing dataset fields: {missing}")

    ids = [example["id"] for example in examples]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate example IDs in the dataset.")

    metadata = {
        "repo_id": REPO_ID,
        "filename": FILENAME,
        "revision": revision,
        "num_examples": len(examples),
    }

    manifest_path.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print(f"Downloaded {len(examples)} examples.")
    print(f"Saved to: {downloaded_path}")
    print(f"Dataset revision: {revision}")

    first = examples[0]
    print(f"\nFirst database: {first['db_id']}")
    print(f"First question: {first.get('question', '')}")
    print("\nBeginning of its prepared prompt:")
    print(first["instruction"][:500])


if __name__ == "__main__":
    main()
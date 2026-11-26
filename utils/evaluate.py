import argparse
import json
import sqlite3
import time
from collections import Counter
from pathlib import Path

from tqdm import tqdm


ROOT = Path(__file__).resolve().parent.parent

DEFAULT_REFERENCES = (
    ROOT
    / "data"
    / "bird"
    / "dev_sql_generate_omnisql_bird.json"
)


def execute_sql(db_path, query, timeout, max_rows):
    """Execute one read-only query and return its rows and status."""

    if not isinstance(query, str) or not query.strip():
        return {
            "status": "missing_sql",
            "rows": None,
            "error": "No SQL was extracted from the model response.",
        }

    # mode=ro prevents accidentally creating or modifying the database.
    connection = sqlite3.connect(
        db_path.resolve().as_uri() + "?mode=ro",
        uri=True,
    )

    try:
        connection.execute("PRAGMA query_only = ON")

        # Permit query operations only, including recursive CTEs.
        allowed = {
            sqlite3.SQLITE_SELECT,
            sqlite3.SQLITE_READ,
            sqlite3.SQLITE_FUNCTION,
            sqlite3.SQLITE_RECURSIVE,
        }

        def authorize(action, arg1, arg2, database, source):
            if action in allowed:
                return sqlite3.SQLITE_OK
            return sqlite3.SQLITE_DENY

        connection.set_authorizer(authorize)

        # SQLite periodically checks this callback during execution.
        deadline = time.monotonic() + timeout

        def check_timeout():
            return int(time.monotonic() >= deadline)

        connection.set_progress_handler(check_timeout, 1000)

        try:
            cursor = connection.execute(query)

            if cursor.description is None:
                raise sqlite3.DatabaseError("The statement returned no columns.")

            rows = cursor.fetchmany(max_rows + 1)

            # Never compare incomplete result sets. An oversized result
            # counts as an invalid run for this query; evaluation goes on.
            if len(rows) > max_rows:
                return {
                    "status": "too_many_rows",
                    "rows": None,
                    "error": f"Query returned more than {max_rows} rows.",
                }

            return {
                "status": "ok",
                "rows": rows,
                "error": None,
            }

        except sqlite3.Error as error:
            # Treat database corruption/I/O failures as setup problems.
            if isinstance(error, (sqlite3.OperationalError, sqlite3.DatabaseError)):
                code = getattr(error, "sqlite_errorcode", 0) or 0
                if (code & 255) in {
                    sqlite3.SQLITE_CORRUPT,
                    sqlite3.SQLITE_NOTADB,
                    sqlite3.SQLITE_IOERR,
                    sqlite3.SQLITE_CANTOPEN,
                }:
                    raise

            code = getattr(error, "sqlite_errorcode", None)
            status = (
                "timeout"
                if code == sqlite3.SQLITE_INTERRUPT
                else "sql_error"
            )

            return {
                "status": status,
                "rows": None,
                "error": str(error),
            }

    finally:
        connection.close()


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate saved BIRD SQL predictions."
    )

    parser.add_argument(
        "--predictions",
        type=Path,
        required=True,
        help="JSONL file produced by run_bird.py.",
    )
    parser.add_argument(
        "--db-root",
        type=Path,
        required=True,
        help="Directory containing BIRD's database folders.",
    )
    parser.add_argument(
        "--references",
        type=Path,
        default=DEFAULT_REFERENCES,
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs" / "evaluation.json",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=30,
        help="Approximate execution timeout per SQL query, in seconds.",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=100000,
        help="Abort if a query exceeds this result-size limit.",
    )

    args = parser.parse_args()

    if args.timeout <= 0 or args.max_rows <= 0:
        parser.error("--timeout and --max-rows must be positive.")

    # Load references and index them by ID, not file position.
    with args.references.open(encoding="utf-8") as file:
        reference_records = json.load(file)

    references = {
        str(record["id"]): record
        for record in reference_records
    }

    if len(references) != len(reference_records):
        raise ValueError("Duplicate IDs in the reference file.")

    with args.predictions.open(encoding="utf-8") as file:
        predictions = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    if not predictions:
        raise ValueError("The prediction file is empty.")

    prediction_ids = [str(record["id"]) for record in predictions]

    if len(prediction_ids) != len(set(prediction_ids)):
        raise ValueError("Duplicate IDs in the prediction file.")

    # Validate all mappings and database paths before scoring.
    for prediction in predictions:
        question_id = str(prediction["id"])

        if question_id not in references:
            raise ValueError(f"Unknown prediction ID: {question_id}")

        reference = references[question_id]

        if prediction["db_id"] != reference["db_id"]:
            raise ValueError(f"Database mismatch for ID {question_id}")

        db_id = reference["db_id"]
        db_path = args.db_root / db_id / f"{db_id}.sqlite"

        if not db_path.is_file():
            raise FileNotFoundError(f"Database not found: {db_path}")

    details = []
    skipped_references = []

    progress = tqdm(
        predictions,
        desc="Evaluating",
        unit="query",
        mininterval=5,      # fewer lines when written to a Slurm log
    )
    status_tally = Counter()

    for prediction in progress:
        question_id = str(prediction["id"])
        reference = references[question_id]

        db_id = reference["db_id"]
        db_path = args.db_root / db_id / f"{db_id}.sqlite"

        # Check the reference first. A broken reference/setup must not
        # silently become an incorrect model prediction.
        gold = execute_sql(
            db_path,
            reference["sql"],
            args.timeout,
            args.max_rows,
        )

        if gold["status"] in ("timeout", "too_many_rows"):
            reason = (
                "reference_timeout"
                if gold["status"] == "timeout"
                else "reference_too_many_rows"
            )
            skipped_references.append({
                "id": prediction["id"],
                "db_id": db_id,
                "reason": reason,
                "error": gold["error"],
            })
            tqdm.write(f"Skipping ID={question_id}: {reason}")
            continue

        if gold["status"] != "ok":
            raise RuntimeError(
                f"Reference SQL failed for ID {question_id}: "
                f"{gold['status']} — {gold['error']}"
            )

        predicted = execute_sql(
            db_path,
            prediction.get("predicted_sql"),
            args.timeout,
            args.max_rows,
        )

        correct = (
            predicted["status"] == "ok"
            and set(predicted["rows"]) == set(gold["rows"])
        )

        status = predicted["status"]
        if status == "ok":
            status = "correct" if correct else "wrong_result"

        details.append({
            "id": prediction["id"],
            "db_id": db_id,
            "question": reference.get("question", ""),
            "predicted_sql": prediction.get("predicted_sql"),
            "reference_sql": reference["sql"],
            "correct": correct,
            "status": status,
            "error": predicted["error"],
            "predicted_row_count": (
                len(predicted["rows"])
                if predicted["rows"] is not None
                else None
            ),
            "reference_row_count": len(gold["rows"]),
            "hit_token_limit": prediction.get("hit_token_limit", False),
        })

        status_tally[status] += 1
        progress.set_postfix(
            correct=status_tally["correct"],
            wrong=status_tally["wrong_result"],
            error=status_tally["sql_error"],
            refresh=False,
        )

    correct_count = sum(record["correct"] for record in details)
    total = len(details)
    accuracy = 100 * correct_count / total

    summary = {
        "evaluated_questions": total,
        "reference_questions": len(references),
        "full_reference_set_evaluated": set(prediction_ids) == set(references),
        "correct": correct_count,
        "execution_accuracy_percent": accuracy,
        "status_counts": dict(Counter(
            record["status"] for record in details
        )),
        "comparison": "exact_row_set",
        "timeout_seconds_per_query": args.timeout,
        "max_rows": args.max_rows,
        "sqlite_version": sqlite3.sqlite_version,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "summary": {
                    **summary,
                    "skipped_reference_count": len(skipped_references),
                    "scored_count": len(details),
                },
                "skipped_references": skipped_references,
                "details": details,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(f"\nExecution accuracy: {correct_count}/{total} = {accuracy:.2f}%")
    print(f"Saved evaluation to: {args.output}")

    if not summary["full_reference_set_evaluated"]:
        print("This is a subset score, not full-development-set accuracy.")


if __name__ == "__main__":
    main()
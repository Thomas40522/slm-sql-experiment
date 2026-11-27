import argparse
import hashlib
import json
import os
import signal
import sqlite3
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm


ROOT = Path(__file__).resolve().parent.parent

DEFAULT_REFERENCES = (
    ROOT
    / "data"
    / "bird"
    / "dev_sql_generate_omnisql_bird.json"
)


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_checkpoint(path):
    """Read saved results. A damaged final line (job killed mid-write) is cut
    off; damage earlier in the file stops the run instead of losing data."""
    finished = {}
    with path.open("rb+") as file:
        while True:
            line_start = file.tell()
            line = file.readline()
            if not line:
                break
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError):
                if file.read().strip():
                    raise ValueError(
                        f"Invalid line before the end of {path}. "
                        "Inspect it, or rerun with --restart."
                    )
                file.seek(line_start)
                file.truncate()
                print(f"Removed an incomplete final line from {path}")
                break
            record = entry["record"]
            finished[str(record["id"])] = (entry["kind"], record)
    return finished


def append_checkpoint(path, entries):
    """Append results and force them to disk."""
    with path.open("a", encoding="utf-8") as file:
        for kind, record in entries:
            file.write(json.dumps(
                {"kind": kind, "record": record}, ensure_ascii=False
            ) + "\n")
        file.flush()
        os.fsync(file.fileno())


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


def evaluate_one(task):
    """Score one question. Runs in a worker process.

    Returns ("detail", record) or ("skipped", record). The question is skipped
    when its reference query cannot be scored.
    """
    prediction, reference, db_path, timeout, max_rows = task
    db_path = Path(db_path)

    # Check the reference first. A broken reference/setup must not
    # silently become an incorrect model prediction.
    gold = execute_sql(db_path, reference["sql"], timeout, max_rows)

    # A reference that cannot be scored (timeout, too many rows, an SQL error
    # such as a missing column, or no SQL) skips this question instead of
    # stopping the run. BIRD-train has a few broken reference queries.
    # Database corruption or I/O errors still raise inside execute_sql().
    if gold["status"] != "ok":
        return "skipped", {
            "id": prediction["id"],
            "db_id": reference["db_id"],
            "reason": f"reference_{gold['status']}",
            "error": gold["error"],
        }

    predicted = execute_sql(
        db_path, prediction["predicted_sql"], timeout, max_rows
    )

    correct = (
        predicted["status"] == "ok"
        and set(predicted["rows"]) == set(gold["rows"])
    )

    status = predicted["status"]
    if status == "ok":
        status = "correct" if correct else "wrong_result"

    return "detail", {
        "id": prediction["id"],
        "db_id": reference["db_id"],
        "question": reference["question"],
        "predicted_sql": prediction["predicted_sql"],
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
        "hit_token_limit": prediction["hit_token_limit"],
    }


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
        help="A query returning more rows counts as too_many_rows.",
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=300,
        help="Save progress after this many questions (default: 300).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1)),
        help=(
            "Parallel worker processes, each running one question's queries "
            "(default: the job's CPU count). Use 1 for the old serial behaviour."
        ),
    )
    parser.add_argument(
        "--restart",
        action="store_true",
        help="Ignore saved progress and evaluate every question again.",
    )

    args = parser.parse_args()

    if min(args.timeout, args.max_rows, args.save_every, args.workers) <= 0:
        parser.error(
            "--timeout, --max-rows, --save-every and --workers must be positive."
        )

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

    # ---------- Saved progress (resume) ----------
    # Results are appended to <output>.partial.jsonl every --save-every
    # questions. A rerun with the same inputs skips the saved questions.
    checkpoint_path = args.output.with_name(args.output.name + ".partial.jsonl")
    checkpoint_meta_path = args.output.with_name(
        args.output.name + ".partial.meta.json"
    )
    # Anything that changes the scores must match before resuming.
    run_settings = {
        "predictions_sha256": sha256_file(args.predictions),
        "references_sha256": sha256_file(args.references),
        "db_root": str(args.db_root.resolve()),
        "timeout": args.timeout,
        "max_rows": args.max_rows,
    }

    if args.restart:
        for path in (checkpoint_path, checkpoint_meta_path):
            if path.exists():
                path.unlink()

    finished = {}
    if checkpoint_path.exists():
        saved_settings = (
            json.loads(checkpoint_meta_path.read_text(encoding="utf-8"))
            if checkpoint_meta_path.exists()
            else None
        )
        if saved_settings != run_settings:
            raise ValueError(
                f"Saved progress in {checkpoint_path} was made with different "
                "inputs or settings. Rerun with --restart to discard it."
            )
        finished = load_checkpoint(checkpoint_path)
        unknown = set(finished) - set(prediction_ids)
        if unknown:
            raise ValueError(
                f"Saved progress has IDs not in the predictions, e.g. "
                f"{sorted(unknown)[:3]}. Rerun with --restart."
            )
        print(f"Resuming: {len(finished)} of {len(predictions)} "
              "questions already evaluated.")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        checkpoint_meta_path.write_text(
            json.dumps(run_settings, indent=2), encoding="utf-8"
        )

    pending = []

    def save_pending():
        if pending:
            append_checkpoint(checkpoint_path, pending)
            for kind, record in pending:
                finished[str(record["id"])] = (kind, record)
            pending.clear()

    # Slurm sends SIGTERM at the time limit. Turn it into a normal exit so
    # the "finally" below saves the questions finished since the last save.
    signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(128 + signum))

    remaining = [
        prediction for prediction in predictions
        if str(prediction["id"]) not in finished
    ]
    status_tally = Counter(
        record["status"]
        for kind, record in finished.values()
        if kind == "detail"
    )

    # Only the fields a worker needs, so little data crosses processes.
    tasks = []
    for prediction in remaining:
        reference = references[str(prediction["id"])]
        db_id = reference["db_id"]
        tasks.append((
            {
                "id": prediction["id"],
                "predicted_sql": prediction.get("predicted_sql"),
                "hit_token_limit": prediction.get("hit_token_limit", False),
            },
            {
                "db_id": db_id,
                "sql": reference["sql"],
                "question": reference.get("question", ""),
            },
            str(args.db_root / db_id / f"{db_id}.sqlite"),
            args.timeout,
            args.max_rows,
        ))

    workers = max(1, min(args.workers, len(tasks)))
    print(f"Evaluating {len(tasks)} questions with {workers} worker(s).")

    progress = tqdm(
        total=len(predictions),
        initial=len(predictions) - len(remaining),
        desc="Evaluating",
        unit="query",
        mininterval=5,      # fewer lines when written to a Slurm log
    )

    def record_result(kind, record):
        pending.append((kind, record))
        if kind == "skipped":
            tqdm.write(
                f"Skipping ID={record['id']}: {record['reason']} "
                f"({record['error']})"
            )
        else:
            status_tally[record["status"]] += 1
        progress.update(1)
        progress.set_postfix(
            correct=status_tally["correct"],
            wrong=status_tally["wrong_result"],
            error=status_tally["sql_error"],
            refresh=False,
        )
        if len(pending) >= args.save_every:
            save_pending()

    pool = None
    try:
        if workers == 1:
            for task in tasks:
                record_result(*evaluate_one(task))
        else:
            # Each worker runs the gold and predicted query for one question.
            # Results arrive in completion order; the final file is re-sorted.
            pool = ProcessPoolExecutor(max_workers=workers)
            futures = [pool.submit(evaluate_one, task) for task in tasks]
            for future in as_completed(futures):
                record_result(*future.result())
    finally:
        # Runs on success, on an error, and on Slurm's SIGTERM.
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)
        save_pending()
        progress.close()

    # Rebuild the results in prediction order from everything saved.
    details = [
        finished[example_id][1]
        for example_id in prediction_ids
        if finished[example_id][0] == "detail"
    ]
    skipped_references = [
        finished[example_id][1]
        for example_id in prediction_ids
        if finished[example_id][0] == "skipped"
    ]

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
    # Write to a temporary file first so a crash never leaves half a JSON.
    temporary_output = args.output.with_name(args.output.name + ".tmp")
    temporary_output.write_text(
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
    temporary_output.replace(args.output)

    # The final file now holds everything; the saved progress is not needed.
    checkpoint_path.unlink()
    checkpoint_meta_path.unlink()

    print(f"\nExecution accuracy: {correct_count}/{total} = {accuracy:.2f}%")
    print(f"Saved evaluation to: {args.output}")

    if not summary["full_reference_set_evaluated"]:
        print("This is a subset score, not full-development-set accuracy.")


if __name__ == "__main__":
    main()
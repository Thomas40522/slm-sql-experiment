"""Oracle-feedback repair prompt, shared by SFT data building and evaluation.

Protocol: the second call happens only when the first SQL is wrong, and the
model is told so. It also sees the previous query's own execution result
(an error message, or columns, row count and a few rows). It never sees the
reference SQL or the reference rows.

Both sft/collect_wrong_drafts.py and generate/run_regenerate.py build prompts
with make_oracle_repair_prompt(), so training and evaluation inputs match
exactly. Change PROMPT_VERSION whenever the wording or preview format changes.
"""

import re
import sqlite3
import time

PROMPT_VERSION = "oracle-repair-v1"

PREVIEW_ROWS = 3        # rows shown to the model
CELL_CHARS = 30         # each cell is cut to this many characters
ROW_COUNT_CAP = 10000   # count rows up to this many, then report "more than"


def normalize_sql(sql):
    """Lowercase and collapse whitespace, for copy detection and dedupe."""
    if sql is None:
        return ""
    text = sql.strip().rstrip(";").strip()
    return re.sub(r"\s+", " ", text).lower()


def run_preview(db_path, query, timeout=30.0):
    """Run a read-only query and return what the model may see about it.

    Uses the same safety settings as utils/evaluate.py (read-only URI,
    query_only, an authorizer that allows only reads, and a timeout).
    """
    if not isinstance(query, str) or not query.strip():
        return {"status": "missing_sql",
                "error": "No SQL was extracted from the previous response."}

    connection = sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        connection.execute("PRAGMA query_only = ON")
        allowed = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ,
                   sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}
        connection.set_authorizer(
            lambda action, *_: sqlite3.SQLITE_OK if action in allowed
            else sqlite3.SQLITE_DENY
        )
        deadline = time.monotonic() + timeout
        connection.set_progress_handler(
            lambda: int(time.monotonic() >= deadline), 1000
        )
        try:
            cursor = connection.execute(query)
            if cursor.description is None:
                raise sqlite3.DatabaseError("The statement returned no columns.")
            columns = [column[0] for column in cursor.description]
            rows = cursor.fetchmany(PREVIEW_ROWS)
            count = len(rows)
            # Count the rest without keeping it in memory.
            while count <= ROW_COUNT_CAP:
                chunk = cursor.fetchmany(1000)
                if not chunk:
                    break
                count += len(chunk)
            return {
                "status": "ok",
                "error": None,
                "columns": columns,
                "row_count": min(count, ROW_COUNT_CAP),
                "row_count_capped": count > ROW_COUNT_CAP,
                "rows": [[_cell(value) for value in row] for row in rows],
            }
        except sqlite3.Error as error:
            # SQLITE_INTERRUPT (9) means the progress handler stopped the query.
            # The constant and sqlite_errorcode exist only on Python 3.11+.
            code = getattr(error, "sqlite_errorcode", None)
            interrupted = (
                code == getattr(sqlite3, "SQLITE_INTERRUPT", 9)
                or "interrupted" in str(error).lower()
            )
            status = "timeout" if interrupted else "sql_error"
            return {"status": status, "error": str(error)}
    finally:
        connection.close()


def _cell(value):
    text = "NULL" if value is None else str(value)
    return text if len(text) <= CELL_CHARS else text[:CELL_CHARS] + "..."


def format_execution(preview):
    """Turn a run_preview() result into the text shown in the prompt."""
    status = preview["status"]
    if status == "sql_error":
        return f"SQLite error: {preview['error']}"
    if status == "timeout":
        return "The query timed out."
    if status == "missing_sql":
        return "No SQL query was found in the previous response."

    count = preview["row_count"]
    count_text = f"more than {count}" if preview.get("row_count_capped") else str(count)
    lines = [
        f"Columns: {', '.join(preview['columns'])}",
        f"Rows returned: {count_text}",
    ]
    if preview["rows"]:
        lines.append("First rows:")
        lines.extend("(" + ", ".join(row) + ")" for row in preview["rows"])
    else:
        lines.append("The result is empty.")
    return "\n".join(lines)


def make_oracle_repair_prompt(original_prompt, previous_sql, execution_text):
    """The fixed call-2 prompt. Do not tune it: the study varies the model."""
    sql_text = previous_sql or "(No SQL was extracted from the previous response.)"
    return f"""{original_prompt}

Your previous SQL query for this question is incorrect.

Previous SQL:
```sql
{sql_text}
```

Execution result of the previous SQL:
{execution_text}

Explain what is wrong with the previous query, then write a corrected SQLite query in one SQL code block.
"""

"""Reward for GRPO on the repair turn.

For one sampled completion (the reflection plus the new query y2):

    R = r(y2) + alpha * (r(y2) - r(y1)) - lam * copied - no_sql

  r(y)     1 if the query runs and returns the reference rows, else 0
           (same row-set comparison and read-only execution as utils/evaluate.py)
  y1       the base model's first query, fixed in the dataset
  copied   1 if y2 is y1 again (after normalize_sql) and is still wrong
  no_sql   1 if no SQL can be extracted from the completion

The SQL is extracted with generate.run_regenerate.extract_sql, the function
that parses second-call outputs at evaluation time, so the reward and the
final score read a completion the same way.

Under the oracle-repair protocol every training prompt has a wrong y1, so
r(y1) = 0 and R takes four values: 1 + alpha (fixed), 0 (still wrong),
-lam (copied), -1 (no SQL). The r(y1) term is kept so the same code works when
correct first queries are in the data.

A completion whose reference query cannot be scored (error, timeout, too many
rows) gets the reward None; TRL ignores it.
"""

import json
import multiprocessing
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

from generate.oracle_prompt import normalize_sql
from utils.evaluate import execute_sql

# Statuses of y2. The first five come from execute_sql().
EXECUTION_FAILURES = ("sql_error", "timeout", "too_many_rows")


def score_group(job):
    """Run the reference query once, then every candidate query.

    Runs in a worker process. Returns (reference_status, {sql: status}) with
    status one of correct, wrong_result, sql_error, timeout, too_many_rows.
    """
    db_path, gold_sql, candidates, timeout, max_rows = job
    db_path = Path(db_path)

    gold = execute_sql(db_path, gold_sql, timeout, max_rows)
    if gold["status"] != "ok":
        return gold["status"], {}
    gold_rows = set(gold["rows"])

    statuses = {}
    for sql in candidates:
        result = execute_sql(db_path, sql, timeout, max_rows)
        if result["status"] != "ok":
            statuses[sql] = result["status"]
        elif set(result["rows"]) == gold_rows:
            statuses[sql] = "correct"
        else:
            statuses[sql] = "wrong_result"
    return "ok", statuses


def completion_text(completion):
    """TRL passes a chat completion as [{"role": "assistant", "content": ...}]."""
    if isinstance(completion, str):
        return completion
    return completion[-1]["content"]


class RepairReward:
    """Scores completions against the databases under db_root.

    workers=0 runs the queries in this process (tests, debugging). Otherwise
    one job per question goes to a pool of worker processes, so the eight
    samples of a prompt share one run of the reference query.
    """

    def __init__(self, db_root, alpha=1.0, lam=0.1, timeout=5.0,
                 max_rows=100000, workers=8, extract_sql=None):
        self.db_root = Path(db_root)
        self.alpha = alpha
        self.lam = lam
        self.timeout = timeout
        self.max_rows = max_rows
        self.workers = workers
        if extract_sql is None:
            # Imported here because it loads torch and transformers, which the
            # worker processes (they import this module) do not need.
            from generate.run_regenerate import extract_sql
        self.extract_sql = extract_sql
        self._pool = None
        self.pool_restarts = 0

    # ---------- query execution ----------

    def db_path(self, db_id):
        return self.db_root / db_id / f"{db_id}.sqlite"

    def _get_pool(self):
        if self._pool is None:
            # "spawn" on every platform: the training process holds a CUDA
            # context and threads, which a forked child must not inherit.
            self._pool = ProcessPoolExecutor(
                max_workers=self.workers,
                mp_context=multiprocessing.get_context("spawn"),
            )
        return self._pool

    def close(self):
        if self._pool is not None:
            # A stuck query would block a normal shutdown, so stop the workers.
            for process in list(getattr(self._pool, "_processes", {}).values()):
                process.terminate()
            self._pool.shutdown(wait=False, cancel_futures=True)
            self._pool = None

    def _run_jobs(self, jobs):
        """Return one (reference_status, statuses) per job, in order."""
        if self.workers <= 0:
            return [score_group(job) for job in jobs]

        pool = self._get_pool()
        futures = [pool.submit(score_group, job) for job in jobs]
        results = []
        broken = False
        for job, future in zip(jobs, futures):
            # SQLite checks the time limit itself; this second limit only
            # catches a worker that stopped responding.
            budget = self.timeout * (len(job[2]) + 1) + 60
            try:
                results.append(future.result(timeout=budget))
            except (FutureTimeout, BrokenProcessPool):
                results.append(("worker_failed", {}))
                broken = True
        if broken:
            self.close()
            self.pool_restarts += 1
        return results

    # ---------- scoring ----------

    def score(self, completions, gold_sql, db_id, y1_sql, y1_correct):
        """Score a batch. Every argument is a list with one entry per completion.

        Returns one dict per completion:
          sql      extracted y2 (None if nothing was found)
          status   correct | wrong_result | sql_error | timeout | too_many_rows
                   | missing_sql | reference_failed
          copied   y2 repeats a wrong y1
          reward   the number above, or None when the reference failed
        """
        texts = [completion_text(completion) for completion in completions]
        sqls = [self.extract_sql(text) for text in texts]

        # One job per question: its reference query and its distinct candidates.
        groups = OrderedDict()
        for sql, gold, db in zip(sqls, gold_sql, db_id):
            candidates = groups.setdefault((db, gold), [])
            if sql is not None and sql not in candidates:
                candidates.append(sql)

        jobs = [
            (str(self.db_path(db)), gold, candidates, self.timeout, self.max_rows)
            for (db, gold), candidates in groups.items()
        ]
        outcomes = dict(zip(groups, self._run_jobs(jobs)))

        records = []
        for sql, gold, db, first_sql, first_correct in zip(
            sqls, gold_sql, db_id, y1_sql, y1_correct
        ):
            reference_status, statuses = outcomes[(db, gold)]
            if reference_status != "ok":
                records.append({"sql": sql, "status": "reference_failed",
                                "copied": False, "reward": None})
                continue

            status = "missing_sql" if sql is None else statuses[sql]
            r2 = 1.0 if status == "correct" else 0.0
            r1 = 1.0 if first_correct else 0.0
            copied = (
                sql is not None
                and r2 == 0.0
                and normalize_sql(sql) == normalize_sql(first_sql)
            )
            reward = r2 + self.alpha * (r2 - r1)
            if copied:
                reward -= self.lam
            if sql is None:
                reward -= 1.0
            records.append({"sql": sql, "status": status,
                            "copied": copied, "reward": reward})
        return records


def make_reward_funcs(scorer, log_path=None, get_split=None):
    """Reward functions for TRL's GRPOTrainer, plus the weight of each.

    Only repair_reward is optimized (weight 1). The others have weight 0:
    TRL logs the mean of every reward function, so they show up in the
    training log as rates (rewards/fixed/mean is the fix rate, and so on).

    The dataset must have the columns gold_sql, db_id, y1_sql and y1_correct;
    TRL passes every dataset column to the functions by name.

    log_path: if given, every scored completion is appended to this JSONL file
    (update number, question id, extracted SQL, status, copied, reward), to
    follow the fix and copy rates per question during training. get_split()
    names the split being scored ("train" or "eval") for that file.
    """
    last = {"key": None, "records": None}

    def write_log(records, kwargs):
        state = kwargs.get("trainer_state")
        ids = kwargs.get("id") or [None] * len(records)
        with open(log_path, "a", encoding="utf-8", newline="\n") as file:
            for example_id, record in zip(ids, records):
                file.write(json.dumps({
                    "step": getattr(state, "global_step", None),
                    "split": get_split() if get_split else None,
                    "id": example_id,
                    **record,
                }, ensure_ascii=False) + "\n")

    def scored(completions, gold_sql, db_id, y1_sql, y1_correct, kwargs):
        # TRL calls the functions one after another on the same batch:
        # execute the queries once and reuse the result.
        key = (tuple(completion_text(c) for c in completions), tuple(gold_sql))
        if last["key"] != key:
            last["records"] = scorer.score(
                completions, gold_sql, db_id, y1_sql, y1_correct
            )
            last["key"] = key
            if log_path is not None:
                write_log(last["records"], kwargs)
        return last["records"]

    def per_completion(value):
        def function(prompts, completions, gold_sql, db_id, y1_sql, y1_correct,
                     **kwargs):
            records = scored(completions, gold_sql, db_id, y1_sql, y1_correct, kwargs)
            return [
                None if record["reward"] is None else float(value(record))
                for record in records
            ]
        return function

    functions = {
        "repair_reward": per_completion(lambda r: r["reward"]),
        "fixed": per_completion(lambda r: r["status"] == "correct"),
        "copied": per_completion(lambda r: r["copied"]),
        "no_sql": per_completion(lambda r: r["status"] == "missing_sql"),
        "exec_failed": per_completion(lambda r: r["status"] in EXECUTION_FAILURES),
    }
    for name, function in functions.items():
        function.__name__ = name      # TRL names its log entries after this

    weights = [1.0 if name == "repair_reward" else 0.0 for name in functions]
    return list(functions.values()), weights

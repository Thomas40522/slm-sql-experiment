"""Pick a balanced subset of wrong drafts. Shared by make_targets (before the
teacher, to save GPU time) and filter_and_build (after verification)."""

import random


def balance(items, seed, per_question=2, per_db=250, max_sql_error_share=0.4,
            max_items=0):
    """Return a shuffled, balanced subset of draft records.

    - Greedy drafts are preferred: at test time the model repairs greedy drafts.
    - At most `per_question` drafts per question and `per_db` per database,
      so no single question or database dominates.
    - sql_error drafts are at most `max_sql_error_share` of the result: they
      are the easiest fixes (the error message names the problem).
    - At most `max_items` records (0 = no limit).
    The same inputs and seed always give the same subset, so runs can resume.
    """
    rng = random.Random(seed)
    items = sorted(items, key=lambda d: d["draft_id"])   # input-order independent
    rng.shuffle(items)
    items.sort(key=lambda d: d["draft_source"] != "greedy")  # stable: greedy first

    per_q_count, per_db_count, capped = {}, {}, []
    for d in items:
        if per_q_count.get(d["id"], 0) >= per_question:
            continue
        if per_db_count.get(d["db_id"], 0) >= per_db:
            continue
        per_q_count[d["id"]] = per_q_count.get(d["id"], 0) + 1
        per_db_count[d["db_id"]] = per_db_count.get(d["db_id"], 0) + 1
        capped.append(d)

    errors = [d for d in capped if d["draft_status"] == "sql_error"]
    others = [d for d in capped if d["draft_status"] != "sql_error"]
    if max_sql_error_share < 1:
        max_errors = int(max_sql_error_share / (1 - max_sql_error_share) * len(others))
        errors = errors[:max_errors]   # already in random order
    chosen = errors + others
    rng.shuffle(chosen)
    return chosen[:max_items] if max_items else chosen

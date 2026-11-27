"""Tests for grpo/reward.py on a small SQLite database.

Run from the repository root:
  python -m unittest tests.test_grpo_reward -v
"""

import sqlite3
import tempfile
import unittest
from pathlib import Path

from grpo.reward import RepairReward, make_reward_funcs

GOLD = "SELECT name FROM students WHERE age > 20"
Y1_WRONG = "SELECT name FROM students WHERE age > 30"
# A query that never finishes on its own, to test the time limit.
ENDLESS = (
    "WITH RECURSIVE counter(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM counter) "
    "SELECT COUNT(*) FROM counter"
)


def answer(sql, think="Mistake: wrong filter.\nFix: use the right one."):
    """A completion in the format the fine-tuned model writes."""
    return f"<think>\n{think}\n</think>\n<answer>\n```sql\n{sql}\n```\n</answer>"


class RewardTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.db_root = Path(cls.folder.name)
        db_dir = cls.db_root / "school"
        db_dir.mkdir()
        connection = sqlite3.connect(db_dir / "school.sqlite")
        connection.execute(
            "CREATE TABLE students (student_id INTEGER PRIMARY KEY, name TEXT, age INTEGER)"
        )
        connection.executemany(
            "INSERT INTO students (name, age) VALUES (?, ?)",
            [("Ann", 19), ("Bob", 22), ("Cy", 25), ("Di", 35)],
        )
        connection.commit()
        connection.close()

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def score(self, completions, y1_sql=Y1_WRONG, y1_correct=0, gold=GOLD, **settings):
        scorer = RepairReward(self.db_root, workers=0, **settings)
        count = len(completions)
        return scorer.score(
            completions, [gold] * count, ["school"] * count,
            [y1_sql] * count, [y1_correct] * count,
        )

    # ---------- the four reward values of the oracle-repair protocol ----------

    def test_fixed(self):
        record = self.score([answer(GOLD)])[0]
        self.assertEqual(record["status"], "correct")
        self.assertEqual(record["reward"], 2.0)             # 1 + alpha

    def test_still_wrong(self):
        record = self.score([answer("SELECT name FROM students WHERE age > 24")])[0]
        self.assertEqual(record["status"], "wrong_result")
        self.assertFalse(record["copied"])
        self.assertEqual(record["reward"], 0.0)

    def test_copy_of_wrong_query(self):
        copy = "select name\n  from students where age > 30;"   # spacing, case, ;
        record = self.score([answer(copy)])[0]
        self.assertTrue(record["copied"])
        self.assertAlmostEqual(record["reward"], -0.1)       # -lam

    def test_no_sql(self):
        for text in ("I am not sure how to fix this.",
                     "<think>\nMistake: the filter... SELECT name FROM students"):
            record = self.score([text])[0]
            self.assertIsNone(record["sql"])
            self.assertEqual(record["status"], "missing_sql")
            self.assertEqual(record["reward"], -1.0)

    # ---------- execution ----------

    def test_sql_error_scores_zero(self):
        record = self.score([answer("SELECT nme FROM students")])[0]
        self.assertEqual(record["status"], "sql_error")
        self.assertEqual(record["reward"], 0.0)

    def test_rows_compared_as_a_set(self):
        reordered = "SELECT name FROM students WHERE age > 20 ORDER BY name DESC"
        self.assertEqual(self.score([answer(reordered)])[0]["status"], "correct")
        same_rows = "SELECT name FROM students WHERE age > 21"      # Bob is 22
        self.assertEqual(self.score([answer(same_rows)])[0]["status"], "correct")
        other_column = "SELECT age FROM students WHERE age > 20"
        self.assertEqual(self.score([answer(other_column)])[0]["status"], "wrong_result")

    def test_time_limit(self):
        record = self.score([answer(ENDLESS)], timeout=0.5)[0]
        self.assertEqual(record["status"], "timeout")
        self.assertEqual(record["reward"], 0.0)

    def test_too_many_rows(self):
        record = self.score([answer("SELECT name FROM students")], max_rows=3)[0]
        self.assertEqual(record["status"], "too_many_rows")
        self.assertEqual(record["reward"], 0.0)

    def test_writes_are_refused(self):
        record = self.score([answer("WITH x AS (SELECT 1) DELETE FROM students")])[0]
        self.assertEqual(record["status"], "sql_error")
        connection = sqlite3.connect(self.db_root / "school" / "school.sqlite")
        self.assertEqual(connection.execute("SELECT COUNT(*) FROM students").fetchone()[0], 4)
        connection.close()

    def test_reference_that_fails_gives_none(self):
        records = self.score([answer(GOLD), "no sql"], gold="SELECT missing FROM students")
        self.assertEqual([r["status"] for r in records], ["reference_failed"] * 2)
        self.assertEqual([r["reward"] for r in records], [None, None])

    # ---------- settings and the r(y1) term ----------

    def test_alpha_and_lam(self):
        copy = answer(Y1_WRONG)
        self.assertEqual(self.score([answer(GOLD)], alpha=0.0)[0]["reward"], 1.0)
        self.assertAlmostEqual(self.score([copy], lam=0.5)[0]["reward"], -0.5)

    def test_correct_first_query(self):
        # Not used by the oracle protocol: y1 is already right.
        keep = self.score([answer(GOLD)], y1_sql=GOLD, y1_correct=1)[0]
        self.assertFalse(keep["copied"])
        self.assertEqual(keep["reward"], 1.0)                # 1 + alpha * (1 - 1)
        broke = self.score([answer(Y1_WRONG)], y1_sql=GOLD, y1_correct=1)[0]
        self.assertEqual(broke["reward"], -1.0)              # 0 + alpha * (0 - 1)

    # ---------- batches ----------

    def test_batch_with_two_questions(self):
        scorer = RepairReward(self.db_root, workers=0)
        gold_b = "SELECT COUNT(*) FROM students"
        records = scorer.score(
            [answer(GOLD), answer(Y1_WRONG), answer(gold_b), "nothing"],
            [GOLD, GOLD, gold_b, gold_b],
            ["school"] * 4,
            [Y1_WRONG, Y1_WRONG, "SELECT 1", "SELECT 1"],
            [0, 0, 0, 0],
        )
        self.assertEqual([r["status"] for r in records],
                         ["correct", "wrong_result", "correct", "missing_sql"])
        self.assertEqual([round(r["reward"], 3) for r in records], [2.0, -0.1, 2.0, -1.0])

    def test_worker_processes_match_inline(self):
        completions = [answer(GOLD), answer(Y1_WRONG), "nothing",
                       answer("SELECT nme FROM students")]
        inline = self.score(completions)
        scorer = RepairReward(self.db_root, workers=2)
        try:
            pooled = scorer.score(completions, [GOLD] * 4, ["school"] * 4,
                                  [Y1_WRONG] * 4, [0] * 4)
        finally:
            scorer.close()
        self.assertEqual(pooled, inline)

    def test_trl_reward_functions(self):
        calls = []

        class CountingScorer(RepairReward):
            def score(self, *args):
                calls.append(1)
                return super().score(*args)

        functions, weights = make_reward_funcs(CountingScorer(self.db_root, workers=0))
        names = [function.__name__ for function in functions]
        self.assertEqual(names, ["repair_reward", "fixed", "copied", "no_sql", "exec_failed"])
        self.assertEqual(weights, [1.0, 0.0, 0.0, 0.0, 0.0])

        # TRL's calling convention: chat completions, dataset columns by name,
        # and extra keyword arguments such as trainer_state.
        texts = [answer(GOLD), answer(Y1_WRONG), "nothing", answer("SELECT nme FROM students")]
        batch = {
            "prompts": [[{"role": "user", "content": "..."}]] * 4,
            "completions": [[{"role": "assistant", "content": text}] for text in texts],
            "completion_ids": [[0]] * 4,
            "gold_sql": [GOLD] * 4, "db_id": ["school"] * 4,
            "y1_sql": [Y1_WRONG] * 4, "y1_correct": [0] * 4,
            "id": ["7"] * 4, "trainer_state": None,
        }
        outputs = {name: function(**batch) for name, function in zip(names, functions)}
        self.assertEqual([round(v, 3) for v in outputs["repair_reward"]], [2.0, -0.1, -1.0, 0.0])
        self.assertEqual(outputs["fixed"], [1.0, 0.0, 0.0, 0.0])
        self.assertEqual(outputs["copied"], [0.0, 1.0, 0.0, 0.0])
        self.assertEqual(outputs["no_sql"], [0.0, 0.0, 1.0, 0.0])
        self.assertEqual(outputs["exec_failed"], [0.0, 0.0, 0.0, 1.0])
        self.assertEqual(len(calls), 1)      # the queries ran once for all five


if __name__ == "__main__":
    unittest.main()

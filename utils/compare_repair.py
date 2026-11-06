import argparse
import json
from pathlib import Path


def load_evaluation(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    records = {}

    for row in data["details"]:
        example_id = str(row["id"])

        if example_id in records:
            raise ValueError(f"Duplicate ID {example_id} in {path}")

        if not isinstance(row.get("correct"), bool):
            raise ValueError(f"Invalid correctness value for ID {example_id}")

        records[example_id] = row

    return records


def percentage(numerator, denominator):
    return 100 * numerator / denominator if denominator else None


def main():
    parser = argparse.ArgumentParser(
        description="Compare original/reparsed and repaired BIRD evaluations."
    )
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--repaired", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/repair_comparison.json"),
    )
    args = parser.parse_args()

    initial = load_evaluation(args.initial)
    repaired = load_evaluation(args.repaired)

    common_ids = [
        example_id for example_id in initial
        if example_id in repaired
    ]

    if not common_ids:
        raise ValueError("The evaluation files have no shared question IDs.")

    initial_only = sorted(set(initial) - set(repaired))
    repaired_only = sorted(set(repaired) - set(initial))

    counts = {
        "correct_to_correct": 0,
        "incorrect_to_correct": 0,
        "correct_to_incorrect": 0,
        "incorrect_to_incorrect": 0,
    }
    details = []

    for example_id in common_ids:
        before = initial[example_id]
        after = repaired[example_id]

        if before["db_id"] != after["db_id"]:
            raise ValueError(f"Database mismatch for ID {example_id}")

        if before.get("reference_sql") != after.get("reference_sql"):
            raise ValueError(f"Reference SQL mismatch for ID {example_id}")

        was_correct = before["correct"]
        now_correct = after["correct"]

        if was_correct and now_correct:
            transition = "correct_to_correct"
        elif not was_correct and now_correct:
            transition = "incorrect_to_correct"
        elif was_correct and not now_correct:
            transition = "correct_to_incorrect"
        else:
            transition = "incorrect_to_incorrect"

        counts[transition] += 1

        details.append({
            "id": before["id"],
            "db_id": before["db_id"],
            "question": before.get("question", ""),
            "transition": transition,
            "initial_correct": was_correct,
            "repaired_correct": now_correct,
            "either_correct": was_correct or now_correct,
            "initial_status": before.get("status"),
            "repaired_status": after.get("status"),
            "initial_sql": before.get("predicted_sql"),
            "repaired_sql": after.get("predicted_sql"),
            "reference_sql": before.get("reference_sql"),
        })

    total = len(common_ids)
    fixes = counts["incorrect_to_correct"]
    regressions = counts["correct_to_incorrect"]

    initial_correct = counts["correct_to_correct"] + regressions
    initial_incorrect = total - initial_correct
    repaired_correct = counts["correct_to_correct"] + fixes
    either_correct = initial_correct + fixes

    summary = {
        "compared_questions": total,
        "initial_correct": initial_correct,
        "initial_incorrect": initial_incorrect,
        "fixed_after_repair": fixes,
        "regressions_after_repair": regressions,
        "repaired_correct": repaired_correct,
        "either_correct": either_correct,
        "initial_execution_accuracy_percent": percentage(initial_correct, total),
        "repair_success_rate_percent": percentage(fixes, initial_incorrect),
        "regression_rate_percent": percentage(regressions, initial_correct),
        "repaired_execution_accuracy_percent": percentage(repaired_correct, total),
        "either_correct_execution_accuracy_percent": percentage(either_correct, total),
        "net_accuracy_change_percentage_points": percentage(
            fixes - regressions, total
        ),
        "transition_counts": counts,
    }

    report = {
        "summary": summary,
        "excluded_ids": {
            "only_in_initial_evaluation": initial_only,
            "only_in_repaired_evaluation": repaired_only,
        },
        "details": details,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    def display(value):
        return "N/A" if value is None else f"{value:.2f}%"

    print(f"Compared questions: {total}")
    print(f"Fixed after repair: {fixes}/{initial_incorrect}")
    print(
        "Repair success rate: "
        f"{display(summary['repair_success_rate_percent'])}"
    )
    print(
        "Original execution accuracy: "
        f"{display(summary['initial_execution_accuracy_percent'])}"
    )
    print(
        "Repaired execution accuracy: "
        f"{display(summary['repaired_execution_accuracy_percent'])}"
    )
    print(
        "Either-correct execution accuracy: "
        f"{display(summary['either_correct_execution_accuracy_percent'])}"
    )
    print(f"Regressions: {regressions}")

    if initial_only or repaired_only:
        print(
            "Warning: some IDs appear in only one evaluation. "
            "All rates use shared IDs only; excluded IDs are saved in the report."
        )

    print(f"Saved comparison to: {args.output}")


if __name__ == "__main__":
    main()
import argparse
import html
import json
from pathlib import Path


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Incorrect SQL Inspector</title>
<style>
  body { font: 15px system-ui, sans-serif; margin: 24px auto; max-width: 1100px; padding: 0 18px; color: #222; }
  header { position: sticky; top: 0; background: white; padding: 12px 0; border-bottom: 1px solid #ddd; }
  input, select, button { font: inherit; padding: 7px 10px; margin: 3px; }
  pre { white-space: pre-wrap; overflow-wrap: anywhere; background: #f5f5f5; padding: 12px; border-radius: 6px; }
  .label { font-weight: 650; margin: 18px 0 4px; }
  .status { color: #a21; font-weight: 700; }
  .muted { color: #666; }
</style>
</head>
<body>
<header>
  <h1>Incorrect SQL Inspector</h1>
  <div id="count"></div>
  <input id="search" type="search" placeholder="Search question, SQL, response, or ID">
  <select id="status"><option value="">All incorrect statuses</option></select>
  <button id="previous">Previous</button>
  <button id="next">Next</button>
  <span id="position"></span>
</header>
<main id="record"></main>

<script>
const items = __ITEMS__;
const search = document.getElementById("search");
const statusFilter = document.getElementById("status");
const record = document.getElementById("record");
const count = document.getElementById("count");
const position = document.getElementById("position");
let visible = [];
let current = 0;

function addStatusOptions() {
  [...new Set(items.map(x => x.status))].sort().forEach(status => {
    const option = document.createElement("option");
    option.value = status;
    option.textContent = status;
    statusFilter.appendChild(option);
  });
}

function section(title, value) {
  const label = document.createElement("div");
  label.className = "label";
  label.textContent = title;
  record.appendChild(label);

  const pre = document.createElement("pre");
  pre.textContent = value || "(empty)";
  record.appendChild(pre);
}

function render() {
  const query = search.value.toLowerCase();
  const selectedStatus = statusFilter.value;

  visible = items.filter(x => {
    const text = [
      x.id, x.db_id, x.status, x.question, x.predicted_sql,
      x.reference_sql, x.raw_response, x.error
    ].join(" ").toLowerCase();

    return (!selectedStatus || x.status === selectedStatus)
      && (!query || text.includes(query));
  });

  count.textContent = `${visible.length} incorrect prediction(s) shown; ${items.length} total scored as incorrect.`;

  if (!visible.length) {
    record.textContent = "No matching predictions.";
    position.textContent = "";
    return;
  }

  current = Math.min(current, visible.length - 1);
  const x = visible[current];
  record.replaceChildren();

  const heading = document.createElement("h2");
  heading.textContent = `ID ${x.id} · ${x.db_id}`;
  record.appendChild(heading);

  const status = document.createElement("div");
  status.className = "status";
  status.textContent = `Status: ${x.status}`;
  record.appendChild(status);

  if (x.error) section("Execution error", x.error);
  section("Question", x.question);
  section("Predicted SQL", x.predicted_sql);
  section("Reference SQL", x.reference_sql);
  section("Full model response", x.raw_response);

  position.textContent = `${current + 1} / ${visible.length}`;
}

document.getElementById("previous").onclick = () => {
  if (visible.length) { current = (current - 1 + visible.length) % visible.length; render(); }
};
document.getElementById("next").onclick = () => {
  if (visible.length) { current = (current + 1) % visible.length; render(); }
};
search.oninput = render;
statusFilter.onchange = render;

addStatusOptions();
render();
</script>
</body>
</html>
"""


def read_jsonl(path):
    records = []
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON on line {line_number}: {error}")
    return records


def main():
    parser = argparse.ArgumentParser(
        description="Create an HTML report for incorrect BIRD SQL predictions."
    )
    parser.add_argument("--predictions", type=Path, required=True,
                        help="Prediction JSONL produced by the BIRD runner.")
    parser.add_argument("--evaluation", type=Path, required=True,
                        help="Evaluation JSON produced by evaluate.py.")
    parser.add_argument("--output", type=Path,
                        default=Path("outputs/incorrect_sql_report.html"))
    args = parser.parse_args()

    predictions = read_jsonl(args.predictions)
    prediction_by_id = {str(row["id"]): row for row in predictions}

    evaluation = json.loads(args.evaluation.read_text(encoding="utf-8"))
    details = evaluation.get("details", [])

    # Includes wrong_result, sql_error, missing_sql, and timeout.
    # Reference queries skipped by the evaluator are not scored predictions.
    incorrect = [row for row in details if not row.get("correct", False)]

    items = []
    for row in incorrect:
        prediction = prediction_by_id.get(str(row["id"]), {})
        items.append({
            "id": row.get("id", ""),
            "db_id": row.get("db_id", ""),
            "status": row.get("status", "unknown"),
            "error": row.get("error") or "",
            "question": row.get("question") or prediction.get("question", ""),
            "predicted_sql": row.get("predicted_sql") or prediction.get("predicted_sql") or "",
            "reference_sql": row.get("reference_sql") or "",
            "raw_response": prediction.get("raw_response") or "",
        })

    embedded = json.dumps(items, ensure_ascii=False).replace("</", "<\\/")
    page = PAGE.replace("__ITEMS__", embedded)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(page, encoding="utf-8")

    print(f"Incorrect scored predictions: {len(items)}")
    print(f"Report saved to: {args.output.resolve()}")


if __name__ == "__main__":
    main()
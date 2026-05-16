"""Show ground truth vs prediction for the most recent experiment."""
import sqlite3, json
from pathlib import Path

conn = sqlite3.connect("results/experiments.db")
exp_id = conn.execute("SELECT experiment_id FROM experiments ORDER BY timestamp DESC LIMIT 1").fetchone()[0]
benchmark = exp_id.split("_")[0]
print(f"Experiment: {exp_id}\n")

tasks = conn.execute(
    "SELECT task_id, output, score, normalized_prediction FROM task_results WHERE experiment_id=? ORDER BY rowid",
    (exp_id,)
).fetchall()

# Load ground truth
gt_map = {}
if benchmark == "math":
    data_file = Path("data/math/math_test.jsonl")
    if data_file.exists():
        with open(data_file) as f:
            for line in f:
                item = json.loads(line)
                gt_map[item.get("id", "")] = item.get("solution", "")
elif benchmark == "hotpotqa":
    data_file = Path("data/hotpotqa/hotpot_dev_distractor_v1.json")
    if data_file.exists():
        data = json.load(open(data_file))
        gt_map = {item["_id"]: item["answer"] for item in data}

for task_id, output, score, norm_pred in tasks:
    gt_raw = gt_map.get(task_id, "?")
    # Extract boxed answer from solution
    import re
    boxed = None
    for m in re.finditer(r"\\boxed\{", gt_raw):
        start = m.end(); depth = 1; i = start
        while i < len(gt_raw) and depth > 0:
            if gt_raw[i] == "{": depth += 1
            elif gt_raw[i] == "}": depth -= 1
            i += 1
        if depth == 0:
            boxed = gt_raw[start:i-1]
    gt_answer = boxed or gt_raw[:60]

    print(f"  [{score:.1f}] {task_id[:25]}")
    print(f"    GT answer:   {gt_answer!r}")
    print(f"    Norm pred:   {norm_pred!r}")
    print(f"    Raw output:  {(output or '')[:80]!r}")
    print()

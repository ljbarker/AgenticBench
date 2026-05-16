"""Show outputs for a specific experiment by partial ID match."""
import sqlite3, sys
conn = sqlite3.connect("results/experiments.db")
# Find experiment matching args
search = sys.argv[1] if len(sys.argv) > 1 else ""
rows = conn.execute(
    "SELECT experiment_id FROM experiments WHERE experiment_id LIKE ? ORDER BY timestamp DESC LIMIT 1",
    (f"%{search}%",)
).fetchall()
if not rows:
    print("No match")
    sys.exit(1)
exp_id = rows[0][0]
print(f"Experiment: {exp_id}\n")
tasks = conn.execute(
    "SELECT task_id, output, score, latency, tool_calls FROM task_results WHERE experiment_id=? ORDER BY rowid",
    (exp_id,)
).fetchall()
for task_id, output, score, latency, tool_calls in tasks:
    print(f"  [{score:.1f}] {task_id[:25]}  lat={latency:.1f}s  tools={tool_calls}")
    print(f"       {(output or '')[:120]!r}")
    print()

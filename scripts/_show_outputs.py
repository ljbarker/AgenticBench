"""Show full outputs from the most recent experiment."""
import sqlite3
from pathlib import Path

DB_PATH = Path("results/experiments.db")
conn = sqlite3.connect(DB_PATH)

exp_id = conn.execute(
    "SELECT experiment_id FROM experiments ORDER BY timestamp DESC LIMIT 1"
).fetchone()[0]

print(f"Experiment: {exp_id}\n")
rows = conn.execute(
    "SELECT task_id, output, score FROM task_results WHERE experiment_id=? ORDER BY rowid",
    (exp_id,)
).fetchall()

for task_id, output, score in rows:
    print(f"--- {task_id} (score={score}) ---")
    print((output or "")[:400])
    print()

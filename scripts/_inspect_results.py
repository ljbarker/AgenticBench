"""Inspect the most recent experiment results from the SQLite database."""
import sqlite3
import json
import sys
from pathlib import Path

DB_PATH = Path("results/experiments.db")

def main():
    if not DB_PATH.exists():
        print("No results database found.")
        return

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row

    # Get the most recent experiment
    exp = conn.execute(
        "SELECT * FROM experiments ORDER BY timestamp DESC LIMIT 1"
    ).fetchone()
    if not exp:
        print("No experiments found.")
        return

    print(f"\nExperiment: {exp['experiment_id']}")
    print(f"  Framework : {exp['framework']}")
    print(f"  Model     : {exp['model_name']}")
    print(f"  Benchmark : {exp['benchmark']}")

    # Get task results for this experiment (flat schema — no trial_results join)
    tasks = conn.execute(
        """SELECT task_id, output, success, score, error, latency
           FROM task_results
           WHERE experiment_id = ?
           ORDER BY rowid""",
        (exp["experiment_id"],)
    ).fetchall()

    print(f"\n  Task results ({len(tasks)} tasks):")
    for t in tasks:
        status = "OK" if t["success"] else "XX"
        output_preview = (t["output"] or "")[:80].replace("\n", " ")
        error = t["error"] or ""
        latency = t["latency"] or 0
        print(f"    [{status}] {t['task_id'][:20]}  score={t['score']:.1f}  lat={latency:.1f}s")
        if error:
            print(f"         ERROR: {error[:100]}")
        else:
            print(f"         output: {output_preview!r}")

    conn.close()

if __name__ == "__main__":
    main()

"""List recent experiments and their task outputs."""
import sqlite3
conn = sqlite3.connect("results/experiments_stratified.db")
rows = conn.execute("SELECT experiment_id, framework, model_name, benchmark, timestamp FROM experiments ORDER BY timestamp DESC LIMIT 15").fetchall()
for r in rows:
    print(f"{r[4][:19]}  {r[3]:<12} {r[1]:<12} {r[2]}")

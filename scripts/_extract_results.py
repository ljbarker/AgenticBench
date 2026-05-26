"""Extract all experiment results for thesis analysis."""
import sqlite3
import json
import statistics
from pathlib import Path

DB = Path("results/experiments_stratified.db")
conn = sqlite3.connect(DB)
conn.row_factory = sqlite3.Row

# Full results table
rows = conn.execute("""
    SELECT e.model_name, e.framework, e.benchmark, e.timestamp,
           m.avg_score, m.score_std, m.success_rate,
           m.avg_latency, m.latency_std,
           m.total_energy_j, m.energy_std_j, m.energy_per_task,
           m.avg_power_w, m.total_tokens, m.avg_tokens_per_task,
           m.num_tool_calls, m.avg_tool_calls_per_task,
           m.performance_energy_ratio, m.completed_tasks, m.estimated_energy
    FROM experiments e
    JOIN benchmark_metrics m ON m.experiment_id = e.experiment_id
    ORDER BY e.benchmark, e.model_name, e.framework
""").fetchall()

print(f"Total experiments: {len(rows)}\n")

# Print full table
print(f"{'Model':<16} {'Framework':<12} {'Benchmark':<14} {'Score':>6} {'Std':>5} "
      f"{'Energy(J)':>10} {'EStd':>7} {'Lat(s)':>7} {'Tokens':>7} {'Tools':>6} {'PER':>8}")
print("-" * 110)
for r in rows:
    print(f"{r['model_name']:<16} {r['framework']:<12} {r['benchmark']:<14} "
          f"{r['avg_score']:>6.3f} {r['score_std']:>5.3f} "
          f"{r['total_energy_j']:>10.0f} {r['energy_std_j']:>7.0f} "
          f"{r['avg_latency']:>7.1f} {r['avg_tokens_per_task']:>7.0f} "
          f"{r['avg_tool_calls_per_task']:>6.1f} {r['performance_energy_ratio']:>8.6f}")

# Timeout analysis
print("\n\n=== TIMEOUT ANALYSIS ===")
for r in rows:
    exp = conn.execute("SELECT experiment_id FROM experiments WHERE model_name=? AND framework=? AND benchmark=?",
                       (r['model_name'], r['framework'], r['benchmark'])).fetchone()
    if not exp: continue
    tasks = conn.execute("SELECT error FROM task_results WHERE experiment_id=?",
                         (exp['experiment_id'],)).fetchall()
    n = len(tasks)
    n_timeout = sum(1 for t in tasks if t['error'] and 'timed out' in (t['error'] or ''))
    if n_timeout > 0:
        print(f"  {r['model_name']:<16} {r['framework']:<12} {r['benchmark']:<14} "
              f"timeouts={n_timeout}/{n} ({n_timeout/n*100:.0f}%)")

conn.close()

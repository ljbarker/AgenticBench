"""Comprehensive campaign analysis — categorises every completed cell."""
import sqlite3
from pathlib import Path

DB = Path("results/experiments_stratified.db")

ALL_MODELS     = ["qwen2.5:3b", "llama3.2:3b", "gpt-oss", "qwen3"]
ALL_FRAMEWORKS = ["langchain", "autogen", "crewai"]
ALL_BENCHMARKS = ["math", "gsm8k", "humaneval", "mbpp", "hotpotqa", "2wikimultihop"]
BASELINE_CELLS = [("trivial_empty", "baseline_empty"), ("trivial_random", "baseline_random")]

conn = sqlite3.connect(DB)
conn.row_factory = sqlite3.Row

exps = conn.execute("""
    SELECT e.experiment_id, e.model_name, e.framework, e.benchmark, e.timestamp,
           m.avg_score, m.total_energy_j, m.completed_tasks
    FROM experiments e
    JOIN benchmark_metrics m ON m.experiment_id = e.experiment_id
    ORDER BY e.benchmark, e.model_name, e.framework
""").fetchall()

task_stats = {}
for exp in exps:
    eid = exp["experiment_id"]
    rows = conn.execute(
        "SELECT success, score, error, latency FROM task_results WHERE experiment_id = ?",
        (eid,)
    ).fetchall()
    n = len(rows)
    task_stats[eid] = {
        "n": n,
        "n_success":  sum(1 for r in rows if r["success"]),
        "n_timeout":  sum(1 for r in rows if r["error"] and "timed out" in (r["error"] or "").lower()),
        "n_error":    sum(1 for r in rows if r["error"] and "timed out" not in (r["error"] or "").lower()),
        "avg_lat":    sum(r["latency"] for r in rows) / n if n else 0,
    }

conn.close()

completed = {(e["model_name"], e["framework"], e["benchmark"]) for e in exps}

TIMEOUT_THRESH = 0.25
ERROR_THRESH   = 0.25

successful, timeout_heavy, error_heavy = [], [], []
for exp in exps:
    ts = task_stats[exp["experiment_id"]]
    n  = ts["n"]
    if n == 0:
        error_heavy.append(exp); continue
    if ts["n_error"] / n > ERROR_THRESH:
        error_heavy.append(exp)
    elif ts["n_timeout"] / n > TIMEOUT_THRESH:
        timeout_heavy.append(exp)
    else:
        successful.append(exp)

def _row(exp):
    ts = task_stats[exp["experiment_id"]]
    n  = ts["n"]
    to_pct = f"{ts['n_timeout']/n*100:.0f}%" if n else "?"
    er_pct = f"{ts['n_error']/n*100:.0f}%"   if n else "?"
    return (f"  {exp['model_name']:<16} {exp['framework']:<12} {exp['benchmark']:<14} "
            f"score={exp['avg_score']:.3f}  tasks={n}  "
            f"timeouts={ts['n_timeout']}({to_pct})  errors={ts['n_error']}({er_pct})  "
            f"avg_lat={ts['avg_lat']:.0f}s")

print("=" * 100)
print("CAMPAIGN ANALYSIS")
print("=" * 100)

print(f"\n{'SUCCESSFUL':=<60}  ({len(successful)} cells)")
for e in successful: print(_row(e))

print(f"\n{'TIMEOUT-HEAVY (>25% tasks timed out)':=<60}  ({len(timeout_heavy)} cells)")
for e in timeout_heavy: print(_row(e))

print(f"\n{'ERROR-HEAVY (>25% tasks errored)':=<60}  ({len(error_heavy)} cells)")
for e in error_heavy: print(_row(e))

missing = []
for bench in ALL_BENCHMARKS:
    for model in ALL_MODELS:
        for fw in ALL_FRAMEWORKS:
            if (model, fw, bench) not in completed:
                missing.append((model, fw, bench))
    for model, fw in BASELINE_CELLS:
        if (model, fw, bench) not in completed:
            missing.append((model, fw, bench))

print(f"\n{'MISSING (never ran)':=<60}  ({len(missing)} cells)")
for m, f, b in missing: print(f"  {m:<16} {f:<12} {b}")

needs_rerun = timeout_heavy + error_heavy
print(f"\n{'SUMMARY':=<60}")
print(f"  Total cells   : 84")
print(f"  Completed     : {len(exps)}")
print(f"  Missing       : {len(missing)}")
print(f"  Successful    : {len(successful)}")
print(f"  Timeout-heavy : {len(timeout_heavy)}")
print(f"  Error-heavy   : {len(error_heavy)}")
print(f"  Need re-run   : {len(needs_rerun)}")
print()
for exp in needs_rerun:
    ts = task_stats[exp["experiment_id"]]
    reason = "TIMEOUT" if exp in timeout_heavy else "ERROR"
    print(f"  [{reason}] {exp['model_name']:<16} {exp['framework']:<12} {exp['benchmark']:<14}  "
          f"id={exp['experiment_id']}")

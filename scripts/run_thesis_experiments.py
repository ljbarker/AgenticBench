"""Comprehensive thesis experiment runner.

Runs the full ablation study for the AgenticBench thesis:
  - Baseline validation (empty + random)
  - Local models (qwen2.5:3b, llama3.2:3b) via Ollama
  - API models (gpt-oss, qwen3) via NRP endpoint
  - Framework comparison (LangChain vs AutoGen)
  - All benchmarks: gsm8k, math, hotpotqa, humaneval

Usage:
    python scripts/run_thesis_experiments.py [--phase PHASE] [--dry-run]

Phases:
    1  Baseline validation (fast, no API needed)
    2  Local model experiments
    3  API model experiments
    4  Framework comparison (AutoGen)
    all  Run everything (default)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

PYTHON = str(Path(sys.executable))
SCRIPT = "scripts/run_experiments.py"
DATA = "./data"
RESULTS_DIR = Path("results")

# ---------------------------------------------------------------------------
# Experiment matrix
# ---------------------------------------------------------------------------

# (config, model_label, framework, benchmark, phase, notes)
EXPERIMENTS = [
    # ---- Phase 1: Baseline validation (Zhu et al. best practices) ----
    ("configs/thesis_baseline_empty.yaml",  "trivial_empty",  "baseline_empty",  "gsm8k",     1, "floor"),
    ("configs/thesis_baseline_empty.yaml",  "trivial_empty",  "baseline_empty",  "math",      1, "floor"),
    ("configs/thesis_baseline_empty.yaml",  "trivial_empty",  "baseline_empty",  "hotpotqa",  1, "floor"),
    ("configs/thesis_baseline_empty.yaml",  "trivial_empty",  "baseline_empty",  "humaneval", 1, "floor"),
    ("configs/thesis_baseline_random.yaml", "trivial_random", "baseline_random", "gsm8k",     1, "chance"),
    ("configs/thesis_baseline_random.yaml", "trivial_random", "baseline_random", "math",      1, "chance"),
    ("configs/thesis_baseline_random.yaml", "trivial_random", "baseline_random", "hotpotqa",  1, "chance"),
    ("configs/thesis_baseline_random.yaml", "trivial_random", "baseline_random", "humaneval", 1, "chance"),

    # ---- Phase 2: Local models (Ollama) ----
    ("configs/thesis_local_qwen25.yaml",    "qwen2.5:3b",     "langchain",       "gsm8k",     2, "local_small"),
    ("configs/thesis_local_qwen25.yaml",    "qwen2.5:3b",     "langchain",       "math",      2, "local_small"),
    ("configs/thesis_local_qwen25.yaml",    "qwen2.5:3b",     "langchain",       "hotpotqa",  2, "local_small"),
    ("configs/thesis_local_qwen25.yaml",    "qwen2.5:3b",     "langchain",       "humaneval", 2, "local_small"),
    ("configs/thesis_local_llama32.yaml",   "llama3.2:3b",    "langchain",       "gsm8k",     2, "local_small"),
    ("configs/thesis_local_llama32.yaml",   "llama3.2:3b",    "langchain",       "math",      2, "local_small"),
    ("configs/thesis_local_llama32.yaml",   "llama3.2:3b",    "langchain",       "hotpotqa",  2, "local_small"),
    ("configs/thesis_local_llama32.yaml",   "llama3.2:3b",    "langchain",       "humaneval", 2, "local_small"),

    # ---- Phase 3: API models ----
    ("configs/thesis_api_gptoss.yaml",      "gpt-oss",        "langchain",       "gsm8k",     3, "api_large"),
    ("configs/thesis_api_gptoss.yaml",      "gpt-oss",        "langchain",       "math",      3, "api_large"),
    ("configs/thesis_api_gptoss.yaml",      "gpt-oss",        "langchain",       "hotpotqa",  3, "api_large"),
    ("configs/thesis_api_gptoss.yaml",      "gpt-oss",        "langchain",       "humaneval", 3, "api_large"),
    ("configs/thesis_api_qwen3.yaml",       "qwen3",          "langchain",       "gsm8k",     3, "api_mid"),
    ("configs/thesis_api_qwen3.yaml",       "qwen3",          "langchain",       "math",      3, "api_mid"),
    ("configs/thesis_api_qwen3.yaml",       "qwen3",          "langchain",       "hotpotqa",  3, "api_mid"),
    ("configs/thesis_api_qwen3.yaml",       "qwen3",          "langchain",       "humaneval", 3, "api_mid"),

    # ---- Phase 4: Framework comparison (AutoGen vs LangChain) ----
    ("configs/thesis_autogen_gptoss.yaml",  "gpt-oss",        "autogen",         "gsm8k",     4, "framework_cmp"),
    ("configs/thesis_autogen_gptoss.yaml",  "gpt-oss",        "autogen",         "math",      4, "framework_cmp"),
    ("configs/thesis_autogen_gptoss.yaml",  "gpt-oss",        "autogen",         "hotpotqa",  4, "framework_cmp"),
    ("configs/thesis_autogen_gptoss.yaml",  "gpt-oss",        "autogen",         "humaneval", 4, "framework_cmp"),
]


def run_experiment(config: str, framework: str, benchmark: str, dry_run: bool = False) -> dict:
    """Run a single experiment and return parsed results."""
    cmd = [
        PYTHON, SCRIPT,
        "--config", config,
        "--benchmark", benchmark,
        "--framework", framework,
        "--data-path", DATA,
    ]

    if dry_run:
        print(f"  [DRY RUN] Would run: {' '.join(cmd)}")
        return {"accuracy": None, "energy_j": None, "elapsed_s": 0, "error": None}

    # Per-experiment timeout: 20 tasks × 3 trials × 120s/task + 60s overhead
    # Generous upper bound to handle slow API responses without hanging forever.
    EXPERIMENT_TIMEOUT = 20 * 3 * 120 + 60  # 7260 seconds (~2 hours)

    t0 = time.time()
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=EXPERIMENT_TIMEOUT
        )
    except subprocess.TimeoutExpired:
        elapsed = time.time() - t0
        print(f"  TIMEOUT: experiment exceeded {EXPERIMENT_TIMEOUT}s")
        return {"accuracy": None, "energy_j": None, "elapsed_s": elapsed,
                "error": f"Experiment timed out after {EXPERIMENT_TIMEOUT}s"}
    elapsed = time.time() - t0

    accuracy = None
    energy = None
    for line in result.stdout.splitlines():
        if "Accuracy" in line and ":" in line:
            try:
                accuracy = float(line.split(":")[-1].strip())
            except ValueError:
                pass
        if "Total energy" in line and ":" in line:
            try:
                energy = float(line.split(":")[-1].strip().split()[0])
            except ValueError:
                pass

    error = None
    if result.returncode != 0 and accuracy is None:
        for line in (result.stderr + result.stdout).splitlines():
            if "Error" in line or "Traceback" in line:
                error = line[:120]
                break

    return {"accuracy": accuracy, "energy_j": energy, "elapsed_s": elapsed, "error": error}


def main():
    parser = argparse.ArgumentParser(description="Run AgenticBench thesis experiments")
    parser.add_argument(
        "--phase", default="all",
        help="Phase to run: 1 (baselines), 2 (local), 3 (api), 4 (framework), all"
    )
    parser.add_argument("--dry-run", action="store_true", help="Print commands without running")
    parser.add_argument("--benchmark", default=None, help="Run only this benchmark")
    args = parser.parse_args()

    # Filter experiments by phase
    if args.phase == "all":
        phases = {1, 2, 3, 4}
    else:
        phases = {int(p) for p in args.phase.split(",")}

    experiments = [e for e in EXPERIMENTS if e[4] in phases]
    if args.benchmark:
        experiments = [e for e in experiments if e[3] == args.benchmark]

    print(f"\n{'='*70}")
    print(f"AgenticBench Thesis Experiment Runner")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Phases: {sorted(phases)} | Experiments: {len(experiments)}")
    print(f"{'='*70}\n")

    results = []
    for config, model, framework, benchmark, phase, notes in experiments:
        print(f"\n{'─'*60}")
        print(f"Phase {phase} | {model} / {framework} / {benchmark} [{notes}]")
        print(f"{'─'*60}")

        r = run_experiment(config, framework, benchmark, dry_run=args.dry_run)

        acc_str = f"{r['accuracy']:.3f}" if r["accuracy"] is not None else "N/A"
        energy_str = f"{r['energy_j']:.0f}J" if r["energy_j"] is not None else "N/A"
        status = "ERROR" if r["error"] else "OK"
        print(f"  accuracy={acc_str}  energy={energy_str}  time={r['elapsed_s']:.0f}s  [{status}]")
        if r["error"]:
            print(f"  Error: {r['error']}")

        results.append({
            "phase": phase,
            "model": model,
            "framework": framework,
            "benchmark": benchmark,
            "notes": notes,
            **r,
        })

    # Print summary table
    print(f"\n\n{'='*90}")
    print("THESIS EXPERIMENT SUMMARY")
    print(f"{'='*90}")
    print(f"{'Ph':<3} {'Model':<16} {'Framework':<14} {'Benchmark':<12} {'Accuracy':>10} {'Energy(J)':>12} {'Time(s)':>8}")
    print("-" * 90)
    for r in results:
        acc = f"{r['accuracy']:.3f}" if r["accuracy"] is not None else "ERROR"
        energy = f"{r['energy_j']:.0f}" if r["energy_j"] is not None else "N/A"
        elapsed = f"{r['elapsed_s']:.0f}"
        print(f"{r['phase']:<3} {r['model']:<16} {r['framework']:<14} {r['benchmark']:<12} {acc:>10} {energy:>12} {elapsed:>8}")
    print(f"{'='*90}")

    # Save results to JSON for notebook consumption
    RESULTS_DIR.mkdir(exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = RESULTS_DIR / f"thesis_run_{ts}.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {out_path}")

    # Generate plots immediately
    if not args.dry_run and any(r["accuracy"] is not None for r in results):
        print("\nGenerating plots...")
        try:
            subprocess.run(
                [PYTHON, "scripts/analyze_results.py", "--db-path", "results/experiments.db",
                 "--output-dir", "results/plots"],
                capture_output=True, text=True
            )
            print("Plots saved to results/plots/")
        except Exception as e:
            print(f"Plot generation failed: {e}")


if __name__ == "__main__":
    main()

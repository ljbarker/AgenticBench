"""Run the full experiment matrix and print a summary table.

Usage:
    python scripts/_run_all_experiments.py [--skip-api] [--skip-autogen]
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

PYTHON = str(Path(sys.executable))
SCRIPT = "scripts/run_experiments.py"
DATA = "./data"

# (config, model_label, framework, benchmark)
EXPERIMENTS = [
    # ---- Local: qwen2.5:3b ----
    ("configs/local_config.yaml",       "qwen2.5:3b",  "langchain", "math"),
    ("configs/local_config.yaml",       "qwen2.5:3b",  "langchain", "hotpotqa"),
    ("configs/local_config.yaml",       "qwen2.5:3b",  "langchain", "humaneval"),
    ("configs/local_config.yaml",       "qwen2.5:3b",  "autogen",   "math"),
    # ---- Local: llama3.2:3b ----
    ("configs/local_llama_config.yaml", "llama3.2:3b", "langchain", "math"),
    ("configs/local_llama_config.yaml", "llama3.2:3b", "langchain", "hotpotqa"),
    ("configs/local_llama_config.yaml", "llama3.2:3b", "langchain", "humaneval"),
    ("configs/local_llama_config.yaml", "llama3.2:3b", "autogen",   "math"),
    # ---- API: gpt-oss ----
    ("configs/api_config.yaml",         "gpt-oss",     "langchain", "math"),
    ("configs/api_config.yaml",         "gpt-oss",     "langchain", "hotpotqa"),
    ("configs/api_config.yaml",         "gpt-oss",     "langchain", "humaneval"),
    ("configs/api_config.yaml",         "gpt-oss",     "autogen",   "math"),
]


def run_experiment(config, framework, benchmark):
    cmd = [
        PYTHON, SCRIPT,
        "--config", config,
        "--benchmark", benchmark,
        "--framework", framework,
        "--data-path", DATA,
    ]
    t0 = time.time()
    result = subprocess.run(cmd, capture_output=True, text=True)
    elapsed = time.time() - t0

    # Parse summary from stdout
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
        # Check for actual errors (not just warnings on stderr)
        for line in result.stderr.splitlines():
            if "Error" in line or "Traceback" in line:
                error = line[:80]
                break

    return accuracy, energy, elapsed, error


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-api", action="store_true", help="Skip API experiments")
    parser.add_argument("--skip-autogen", action="store_true", help="Skip AutoGen experiments")
    args = parser.parse_args()

    results = []
    for config, model, framework, benchmark in EXPERIMENTS:
        if args.skip_api and "api_config" in config:
            continue
        if args.skip_autogen and framework == "autogen":
            continue

        print(f"\n{'='*60}")
        print(f"Running: {model} / {framework} / {benchmark}")
        print(f"{'='*60}")

        accuracy, energy, elapsed, error = run_experiment(config, framework, benchmark)

        status = "ERROR" if error else "OK"
        acc_str = f"{accuracy:.3f}" if accuracy is not None else "N/A"
        energy_str = f"{energy:.0f}J" if energy is not None else "N/A"
        print(f"  Result: accuracy={acc_str}  energy={energy_str}  time={elapsed:.0f}s  [{status}]")
        if error:
            print(f"  Error: {error}")

        results.append({
            "model": model,
            "framework": framework,
            "benchmark": benchmark,
            "accuracy": accuracy,
            "energy_j": energy,
            "elapsed_s": elapsed,
            "error": error,
        })

    # Print summary table
    print(f"\n\n{'='*80}")
    print("EXPERIMENT SUMMARY")
    print(f"{'='*80}")
    print(f"{'Model':<15} {'Framework':<12} {'Benchmark':<12} {'Accuracy':>10} {'Energy(J)':>12} {'Time(s)':>8}")
    print("-" * 80)
    for r in results:
        acc = f"{r['accuracy']:.3f}" if r['accuracy'] is not None else "ERROR"
        energy = f"{r['energy_j']:.0f}" if r['energy_j'] is not None else "N/A"
        elapsed = f"{r['elapsed_s']:.0f}"
        print(f"{r['model']:<15} {r['framework']:<12} {r['benchmark']:<12} {acc:>10} {energy:>12} {elapsed:>8}")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()

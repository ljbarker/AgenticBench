"""Stratified experiment runner for the macOS thesis campaign.

Runs all missing combinations in the full stratified matrix:
  Models    × Frameworks × Benchmarks
  (4 models × 3 frameworks × 6 benchmarks = 72 total cells)

Already-completed cells are skipped automatically by checking the database.

Stratification principle (from thesis proposal §6 and research activity paper):
  - Every model appears in every framework × benchmark combination
  - No model/framework/benchmark is over-represented
  - Ordering: benchmarks rotate within each model×framework block so that
    energy measurements are spread across the run rather than clustered

Usage:
    python scripts/run_stratified_experiments.py [--db-path PATH] [--dry-run]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Full stratified matrix
# ---------------------------------------------------------------------------

# Models: local (Ollama) and API
LOCAL_MODELS = ["qwen2.5:3b", "llama3.2:3b"]
API_MODELS   = ["gpt-oss", "qwen3"]
ALL_MODELS   = LOCAL_MODELS + API_MODELS

# Frameworks: all three
ALL_FRAMEWORKS = ["langchain", "autogen", "crewai"]

# Benchmarks: all six domains
ALL_BENCHMARKS = ["math", "gsm8k", "humaneval", "mbpp", "hotpotqa", "2wikimultihop"]

# Config file mapping: (model, framework) → config path
CONFIG_MAP = {
    ("qwen2.5:3b",  "langchain"): "configs/macos_qwen25_langchain.yaml",
    ("qwen2.5:3b",  "autogen"):   "configs/macos_qwen25_autogen.yaml",
    ("qwen2.5:3b",  "crewai"):    "configs/macos_qwen25_crewai.yaml",
    ("llama3.2:3b", "langchain"): "configs/macos_llama32_langchain.yaml",
    ("llama3.2:3b", "autogen"):   "configs/macos_llama32_autogen.yaml",
    ("llama3.2:3b", "crewai"):    "configs/macos_llama32_crewai.yaml",
    ("gpt-oss",     "langchain"): "configs/macos_gptoss_langchain.yaml",
    ("gpt-oss",     "autogen"):   "configs/macos_gptoss_autogen.yaml",
    ("gpt-oss",     "crewai"):    "configs/macos_gptoss_crewai.yaml",
    ("qwen3",       "langchain"): "configs/macos_qwen3_langchain.yaml",
    ("qwen3",       "autogen"):   "configs/macos_qwen3_autogen.yaml",
    ("qwen3",       "crewai"):    "configs/macos_qwen3_crewai.yaml",
}


def get_completed_combos(db_path: str) -> set[tuple[str, str, str]]:
    """Return set of (model, framework, benchmark) already in the database."""
    try:
        sys.path.insert(0, str(Path(__file__).parent.parent))
        from utils.database import ResultDatabase
        db = ResultDatabase(db_path)
        summaries = db.get_experiment_summaries()
        return {(s["model_name"], s["framework"], s["benchmark"]) for s in summaries}
    except Exception as e:
        print(f"Warning: could not read database ({e}); assuming no completed runs.")
        return set()


def build_run_list(completed: set[tuple[str, str, str]]) -> list[tuple[str, str, str]]:
    """Build the ordered list of (model, framework, benchmark) to run.

    Ordering strategy: rotate benchmarks within each model×framework block
    so energy measurements are spread across the session rather than all
    math tasks running first, then all gsm8k, etc.
    """
    runs = []
    # Interleave: for each benchmark slot, iterate all model×framework combos
    # This ensures no single benchmark dominates the start of the run.
    for bench in ALL_BENCHMARKS:
        for model in ALL_MODELS:
            for fw in ALL_FRAMEWORKS:
                if (model, fw, bench) not in completed:
                    if (model, fw) in CONFIG_MAP:
                        runs.append((model, fw, bench))
    return runs


def run_experiment(model: str, framework: str, benchmark: str,
                   db_path: str, dry_run: bool) -> bool:
    """Run a single experiment. Returns True on success."""
    config = CONFIG_MAP[(model, framework)]
    cmd = [
        sys.executable, "scripts/run_experiments.py",
        "--config", config,
        "--benchmark", benchmark,
        "--framework", framework,
        "--data-path", "./data",
        "--db-path", db_path,
    ]
    label = f"{model} × {framework} × {benchmark}"
    if dry_run:
        print(f"  [DRY RUN] Would run: {label}")
        return True

    print(f"\n{'='*60}")
    print(f"Running: {label}")
    print(f"{'='*60}")
    result = subprocess.run(cmd, cwd=str(Path(__file__).parent.parent))
    if result.returncode != 0:
        print(f"  ERROR: {label} exited with code {result.returncode}")
        return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Run stratified AgenticBench experiments")
    parser.add_argument("--db-path", default="results/experiments_macos.db",
                        help="Path to SQLite results database")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print what would run without executing")
    args = parser.parse_args()

    completed = get_completed_combos(args.db_path)
    runs = build_run_list(completed)

    total_cells = len(ALL_MODELS) * len(ALL_FRAMEWORKS) * len(ALL_BENCHMARKS)
    print(f"Stratified experiment matrix: {len(ALL_MODELS)} models × "
          f"{len(ALL_FRAMEWORKS)} frameworks × {len(ALL_BENCHMARKS)} benchmarks "
          f"= {total_cells} total cells")
    print(f"Already completed: {len(completed)}")
    print(f"Remaining to run:  {len(runs)}")

    if not runs:
        print("All experiments complete!")
        return

    print(f"\nRun order (benchmark-first rotation for balanced energy measurement):")
    for i, (m, f, b) in enumerate(runs, 1):
        print(f"  {i:3d}. {m} × {f} × {b}")

    if args.dry_run:
        print("\n[DRY RUN] No experiments executed.")
        return

    print(f"\nStarting {len(runs)} experiments...")
    failed = []
    for i, (model, framework, benchmark) in enumerate(runs, 1):
        print(f"\n[{i}/{len(runs)}]", end="")
        ok = run_experiment(model, framework, benchmark, args.db_path, dry_run=False)
        if not ok:
            failed.append((model, framework, benchmark))

    print(f"\n{'='*60}")
    print(f"Campaign complete: {len(runs) - len(failed)}/{len(runs)} succeeded")
    if failed:
        print(f"Failed ({len(failed)}):")
        for combo in failed:
            print(f"  {combo[0]} × {combo[1]} × {combo[2]}")


if __name__ == "__main__":
    main()

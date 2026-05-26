"""Unified stratified experiment runner for the AgenticBench thesis campaign.

Runs the full stratified matrix:
    4 models x 3 frameworks x 6 benchmarks = 72 cells

Plus baselines (empty + random) across all 6 benchmarks = 12 extra cells.

Already-completed cells are skipped automatically by checking the database,
so the script is safe to re-run after interruptions.

Statistical design
------------------
- Local models (Ollama):  20 tasks, 1 trial  — inference is slow
- API models:             20 tasks, 3 trials — fast enough for replication
- Baselines:              20 tasks, 1 trial  — deterministic, no need to repeat

Ordering strategy: benchmarks rotate within each model x framework block so
that energy measurements are spread across the session rather than clustered
by benchmark type.

Usage
-----
    # Full campaign (Windows or WSL/Linux)
    python scripts/run_stratified_experiments.py

    # Preview without running
    python scripts/run_stratified_experiments.py --dry-run

    # Custom database path
    python scripts/run_stratified_experiments.py --db-path results/my_run.db

    # Run only specific models or frameworks
    python scripts/run_stratified_experiments.py --models gpt-oss qwen3
    python scripts/run_stratified_experiments.py --frameworks langchain autogen
    python scripts/run_stratified_experiments.py --benchmarks math gsm8k

    # Skip baselines (if already done)
    python scripts/run_stratified_experiments.py --skip-baselines
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Experiment matrix
# ---------------------------------------------------------------------------

LOCAL_MODELS = ["qwen2.5:3b", "llama3.2:3b"]
API_MODELS   = ["gpt-oss", "qwen3"]
ALL_MODELS   = LOCAL_MODELS + API_MODELS

ALL_FRAMEWORKS = ["langchain", "autogen", "crewai"]

ALL_BENCHMARKS = ["math", "gsm8k", "humaneval", "mbpp", "hotpotqa", "2wikimultihop"]

BASELINE_FRAMEWORKS = ["baseline_empty", "baseline_random"]
BASELINE_MODELS     = {"baseline_empty": "trivial_empty", "baseline_random": "trivial_random"}

# Multi-agent framework keys — run separately from the main 3-framework matrix
# so they can be added to an existing campaign without disrupting completed cells.
MULTIAGENT_FRAMEWORKS = ["autogen_multiagent"]

# ---------------------------------------------------------------------------
# Config map: (model, framework) -> config file path
#
# All configs use psutil energy backend (cross-platform).
# Local models: num_trials=1, timeout=120s
# API models:   num_trials=3, timeout=180-300s (qwen3 uses 300s for extended CoT)
# Baselines:    num_trials=1, timeout=10s
# ---------------------------------------------------------------------------

CONFIG_MAP: dict[tuple[str, str], str] = {
    # --- Local: qwen2.5:3b ---
    ("qwen2.5:3b", "langchain"): "configs/macos_qwen25_langchain.yaml",
    ("qwen2.5:3b", "autogen"):   "configs/macos_qwen25_autogen.yaml",
    ("qwen2.5:3b", "crewai"):    "configs/macos_qwen25_crewai.yaml",
    ("qwen2.5:3b", "autogen_multiagent"): "configs/multiagent_qwen25.yaml",
    # --- Local: llama3.2:3b ---
    ("llama3.2:3b", "langchain"): "configs/macos_llama32_langchain.yaml",
    ("llama3.2:3b", "autogen"):   "configs/macos_llama32_autogen.yaml",
    ("llama3.2:3b", "crewai"):    "configs/macos_llama32_crewai.yaml",
    # --- API: gpt-oss ---
    ("gpt-oss", "langchain"): "configs/macos_gptoss_langchain.yaml",
    ("gpt-oss", "autogen"):   "configs/macos_gptoss_autogen.yaml",
    ("gpt-oss", "crewai"):    "configs/macos_gptoss_crewai.yaml",
    ("gpt-oss", "autogen_multiagent"): "configs/multiagent_gptoss.yaml",
    # --- API: qwen3 ---
    ("qwen3", "langchain"): "configs/macos_qwen3_langchain.yaml",
    ("qwen3", "autogen"):   "configs/macos_qwen3_autogen.yaml",
    ("qwen3", "crewai"):    "configs/macos_qwen3_crewai.yaml",
    ("qwen3", "autogen_multiagent"): "configs/multiagent_qwen3.yaml",
    # --- Baselines ---
    ("trivial_empty",  "baseline_empty"):  "configs/thesis_baseline_empty.yaml",
    ("trivial_random", "baseline_random"): "configs/thesis_baseline_random.yaml",
}

# Per-experiment wall-clock timeout passed to subprocess.run().
# Formula: task_limit x num_trials x per_task_timeout + overhead
# Local:   20 x 1 x 120s + 120s  =  2,520s (~42 min)
# API:     20 x 3 x 900s + 120s  = 54,120s (~15 h, covers qwen3 worst case)
# Baseline: 20 x 1 x 10s + 60s  =    260s
_TIMEOUT_LOCAL    = 20 * 1 * 120  + 120    #  2520 s
_TIMEOUT_API      = 20 * 3 * 900  + 120    # 54120 s
_TIMEOUT_BASELINE = 20 * 1 * 10   + 60     #   260 s
# Multi-agent: per-task timeout is higher (300s for gpt-oss, 1200s for qwen3)
# Use the qwen3 ceiling as the subprocess timeout for all multi-agent API cells.
_TIMEOUT_MULTIAGENT_API   = 20 * 3 * 1200 + 120   # 72120 s (~20 h)
_TIMEOUT_MULTIAGENT_LOCAL = 20 * 1 * 300  + 120   #  6120 s (~1.7 h)

TIMEOUT_MAP: dict[tuple[str, str], int] = {}
for _m in LOCAL_MODELS:
    for _f in ALL_FRAMEWORKS:
        TIMEOUT_MAP[(_m, _f)] = _TIMEOUT_LOCAL
for _m in API_MODELS:
    for _f in ALL_FRAMEWORKS:
        TIMEOUT_MAP[(_m, _f)] = _TIMEOUT_API
# Multi-agent overrides
for _m in API_MODELS:
    TIMEOUT_MAP[(_m, "autogen_multiagent")] = _TIMEOUT_MULTIAGENT_API
for _m in LOCAL_MODELS:
    TIMEOUT_MAP[(_m, "autogen_multiagent")] = _TIMEOUT_MULTIAGENT_LOCAL
TIMEOUT_MAP[("trivial_empty",  "baseline_empty")]  = _TIMEOUT_BASELINE
TIMEOUT_MAP[("trivial_random", "baseline_random")] = _TIMEOUT_BASELINE


# ---------------------------------------------------------------------------
# Database helpers
# ---------------------------------------------------------------------------

def get_completed_combos(db_path: str) -> set[tuple[str, str, str]]:
    """Return set of (model, framework, benchmark) already in the database."""
    try:
        sys.path.insert(0, str(Path(__file__).parent.parent))
        from utils.database import ResultDatabase
        db = ResultDatabase(db_path)
        summaries = db.get_experiment_summaries()
        return {(s["model_name"], s["framework"], s["benchmark"]) for s in summaries}
    except Exception as exc:
        print(f"Warning: could not read database ({exc}); assuming no completed runs.")
        return set()


# ---------------------------------------------------------------------------
# Run list construction
# ---------------------------------------------------------------------------

def build_run_list(
    completed: set[tuple[str, str, str]],
    models: list[str],
    frameworks: list[str],
    benchmarks: list[str],
    include_baselines: bool,
    include_multiagent: bool = False,
) -> list[tuple[str, str, str]]:
    """Build the ordered list of (model, framework, benchmark) to run."""
    runs: list[tuple[str, str, str]] = []

    # Main matrix: benchmark-first rotation
    for bench in benchmarks:
        for model in models:
            for fw in frameworks:
                if (model, fw, bench) not in completed and (model, fw) in CONFIG_MAP:
                    runs.append((model, fw, bench))

    # Multi-agent cells (only API models — local 3B models struggle with coordination)
    if include_multiagent:
        for bench in benchmarks:
            for model in API_MODELS:
                fw = "autogen_multiagent"
                if (model, fw, bench) not in completed and (model, fw) in CONFIG_MAP:
                    runs.append((model, fw, bench))
        # Also include local models that have a multi-agent config
        for bench in benchmarks:
            for model in LOCAL_MODELS:
                fw = "autogen_multiagent"
                if (model, fw, bench) not in completed and (model, fw) in CONFIG_MAP:
                    runs.append((model, fw, bench))

    # Baselines: one pass per benchmark
    if include_baselines:
        for bench in benchmarks:
            for fw, model in BASELINE_MODELS.items():
                if (model, fw, bench) not in completed and (model, fw) in CONFIG_MAP:
                    runs.append((model, fw, bench))

    return runs


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------

def run_experiment(
    model: str,
    framework: str,
    benchmark: str,
    db_path: str,
    dry_run: bool,
) -> bool:
    """Run a single experiment cell. Returns True on success."""
    config = CONFIG_MAP[(model, framework)]
    timeout = TIMEOUT_MAP.get((model, framework), _TIMEOUT_API)

    # Resolve project root (one level above scripts/)
    project_root = Path(__file__).parent.parent

    cmd = [
        sys.executable,
        str(project_root / "scripts" / "run_experiments.py"),
        "--config", config,
        "--benchmark", benchmark,
        "--framework", framework,
        "--data-path", "./data",
        "--db-path", db_path,
    ]
    label = f"{model} x {framework} x {benchmark}"

    if dry_run:
        print(f"  [DRY RUN] {label}")
        return True

    print(f"\n{'='*60}")
    print(f"Running: {label}")
    print(f"{'='*60}")

    try:
        result = subprocess.run(
            cmd,
            cwd=str(project_root),
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        print(f"  TIMEOUT: {label} exceeded {timeout}s — skipping")
        return False

    if result.returncode != 0:
        print(f"  ERROR: {label} exited with code {result.returncode}")
        return False

    return True


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the AgenticBench stratified experiment campaign",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--db-path",
        default="results/experiments_stratified.db",
        help="SQLite results database (default: results/experiments_stratified.db)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would run without executing anything",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=ALL_MODELS,
        metavar="MODEL",
        help=f"Models to include (default: all). Choices: {ALL_MODELS}",
    )
    parser.add_argument(
        "--frameworks",
        nargs="+",
        default=ALL_FRAMEWORKS,
        metavar="FW",
        help=f"Frameworks to include (default: all). Choices: {ALL_FRAMEWORKS}",
    )
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        default=ALL_BENCHMARKS,
        metavar="BENCH",
        help=f"Benchmarks to include (default: all). Choices: {ALL_BENCHMARKS}",
    )
    parser.add_argument(
        "--skip-baselines",
        action="store_true",
        help="Skip baseline_empty and baseline_random experiments",
    )
    parser.add_argument(
        "--include-multiagent",
        action="store_true",
        help="Include multi-agent (autogen_multiagent Planner+Executor) cells",
    )
    args = parser.parse_args()

    # Validate selections
    bad_models = [m for m in args.models if m not in ALL_MODELS]
    if bad_models:
        parser.error(f"Unknown model(s): {bad_models}. Valid: {ALL_MODELS}")
    bad_fw = [f for f in args.frameworks if f not in ALL_FRAMEWORKS]
    if bad_fw:
        parser.error(f"Unknown framework(s): {bad_fw}. Valid: {ALL_FRAMEWORKS}")
    bad_bench = [b for b in args.benchmarks if b not in ALL_BENCHMARKS]
    if bad_bench:
        parser.error(f"Unknown benchmark(s): {bad_bench}. Valid: {ALL_BENCHMARKS}")

    completed = get_completed_combos(args.db_path)
    runs = build_run_list(
        completed,
        models=args.models,
        frameworks=args.frameworks,
        benchmarks=args.benchmarks,
        include_baselines=not args.skip_baselines,
        include_multiagent=args.include_multiagent,
    )

    # Summary header
    n_main  = len(args.models) * len(args.frameworks) * len(args.benchmarks)
    n_base  = 0 if args.skip_baselines else len(BASELINE_MODELS) * len(args.benchmarks)
    n_multi = len(API_MODELS) * len(args.benchmarks) if args.include_multiagent else 0
    n_total = n_main + n_base + n_multi
    print(f"\nStratified experiment matrix")
    print(f"  Models      : {args.models}")
    print(f"  Frameworks  : {args.frameworks}")
    print(f"  Benchmarks  : {args.benchmarks}")
    print(f"  Total cells : {n_total}  ({n_main} main + {n_base} baselines"
          + (f" + {n_multi} multi-agent" if n_multi else "") + ")")
    print(f"  Completed   : {len(completed)}")
    print(f"  To run      : {len(runs)}")

    if not runs:
        print("\nAll experiments complete — nothing to do.")
        return

    print(f"\nRun order (benchmark-first rotation):")
    for i, (m, f, b) in enumerate(runs, 1):
        trials_note = ""
        if m in API_MODELS:
            trials_note = " [3 trials]"
        elif m in LOCAL_MODELS:
            trials_note = " [1 trial]"
        print(f"  {i:3d}. {m} x {f} x {b}{trials_note}")

    if args.dry_run:
        print("\n[DRY RUN] No experiments executed.")
        return

    print(f"\nStarting {len(runs)} experiments ...")
    failed: list[tuple[str, str, str]] = []
    for i, (model, framework, benchmark) in enumerate(runs, 1):
        print(f"\n[{i}/{len(runs)}]", end=" ")
        ok = run_experiment(model, framework, benchmark, args.db_path, dry_run=False)
        if not ok:
            failed.append((model, framework, benchmark))

    print(f"\n{'='*60}")
    print(f"Campaign complete: {len(runs) - len(failed)}/{len(runs)} succeeded")
    if failed:
        print(f"Failed ({len(failed)}):")
        for combo in failed:
            print(f"  {combo[0]} x {combo[1]} x {combo[2]}")


if __name__ == "__main__":
    main()

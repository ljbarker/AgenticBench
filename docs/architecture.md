# Architecture

This document describes the system architecture of AgenticBench, including component diagrams, data flow, and key design decisions.

---

## High-level overview

AgenticBench is a **modular evaluation harness** that decouples three concerns:

1. **What to test** — benchmarks define tasks and scoring
2. **How to run it** — framework adapters execute tasks using different agent libraries
3. **How to measure it** — the energy profiler and metrics collector capture performance and energy signals

```
┌─────────────────────────────────────────────────────────────────┐
│                        CLI / Scripts                            │
│   run_experiments.py   run_stratified_experiments.py            │
└────────────────────────────┬────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                      BenchmarkRunner                            │
│   Orchestrates trials, tasks, energy profiling, persistence     │
└──────┬──────────────────────┬──────────────────────┬────────────┘
       │                      │                      │
       ▼                      ▼                      ▼
┌─────────────┐   ┌───────────────────┐   ┌──────────────────────┐
│  Benchmark  │   │  Framework Adapter│   │   Energy Profiler    │
│  (task def  │   │  (agent execution)│   │   (RAPL / psutil /   │
│  + scoring) │   │                   │   │    nvidia-smi)       │
└─────────────┘   └───────────────────┘   └──────────────────────┘
       │                      │                      │
       └──────────────────────┴──────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                    MetricsCollector                             │
│   Aggregates scores, latency, tokens, energy across trials      │
└────────────────────────────┬────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                    ResultDatabase (SQLite)                      │
│   experiments / trial_results / task_results / benchmark_metrics│
└─────────────────────────────────────────────────────────────────┘
```

---

## Component breakdown

### BenchmarkRunner (`core/benchmark_runner.py`)

The central orchestrator. For each experiment it:

1. Selects a deterministic task subset from the benchmark
2. Runs `num_trials` trials
3. Within each trial: starts energy monitoring, executes all tasks, stops monitoring
4. Calls `MetricsCollector` to aggregate per-trial metrics
5. Calls `MetricsCollector.aggregate_trial_metrics` across all trials
6. Collects system info (OS, CPU, GPU, Python version)
7. Returns a `BenchmarkResult` dataclass

```
BenchmarkRunner.run_benchmark()
  └── for each trial:
        ├── EnergyProfiler.start()
        ├── for each task:
        │     ├── adapter.reset()
        │     ├── adapter.execute_task(task)  →  TaskResult (raw)
        │     └── benchmark.evaluate_task()   →  TaskResult (scored)
        ├── EnergyProfiler.stop()             →  EnergyMetrics
        ├── adapter.teardown()
        └── MetricsCollector.collect_metrics() → BenchmarkMetrics
```

---

### Benchmarks (`benchmarks/`)

Each benchmark extends `BaseBenchmark` and implements:

- `_load_tasks()` — reads data files, returns `List[BenchmarkTask]`
- `evaluate(prediction, ground_truth)` — returns a float score 0.0–1.0
- `normalize_prediction(prediction)` — extracts the answer from raw model output

**Benchmark registry:**

```
BENCHMARK_REGISTRY = {
    "gsm8k":         GSM8KBenchmark,
    "math":          MATHBenchmark,
    "humaneval":     HumanEvalBenchmark,
    "mbpp":          MBPPBenchmark,
    "hotpotqa":      HotpotQABenchmark,
    "2wikimultihop": TwoWikiMultihopQABenchmark,
}
```

**Evaluation is benchmark-owned.** Scoring logic lives in the benchmark class, not in the adapter. Adapters only execute tasks and return raw text output.

---

### Framework Adapters (`frameworks/`)

Each adapter extends `BaseAdapter` and implements:

- `initialize_agent(config)` — creates the LLM client and agent
- `execute_task(task)` — runs the task, returns `TaskResult`
- `reset()` — clears per-task state between tasks
- `teardown()` — releases resources at end of trial

**Framework registry:**

```
FRAMEWORK_REGISTRY = {
    "langchain":          LangChainAdapter,
    "autogen":            AutoGenAdapter,
    "autogen_multiagent": MultiAgentAutoGenAdapter,
    "crewai":             CrewAIAdapter,
    "baseline_empty":     EmptyBaselineAdapter,
    "baseline_random":    RandomBaselineAdapter,
}
```

**Timeout safety:** All adapters use daemon threads or a persistent event-loop thread for task execution. LangChain and CrewAI use `threading.Thread(daemon=True)` with `thread.join(timeout=N)`. AutoGen uses a `_LoopThread` with `CancellationToken`-based cancellation. If a task exceeds `config.timeout` seconds, it is cancelled and a `TaskResult` with `error="Task timed out"` is returned. The campaign continues.

---

### Energy Profiler (`core/energy_profiler.py`)

Measures energy consumption during each trial. Three backends in priority order:

```
Priority 1: RAPL sysfs (Linux only, Intel CPUs)
  └── /sys/class/powercap/intel-rapl/intel-rapl:0/energy_uj
  └── Hardware-accurate CPU energy, is_estimated=False

Priority 2: psutil CPU% + nvidia-smi GPU polling (cross-platform)
  └── CPU energy = utilisation% × TDP_estimate × duration
  └── GPU energy = nvidia-smi power.draw × duration (real hardware watts)
  └── RAM energy = RAM_GB × 3 W/GB × duration
  └── is_estimated=True (CPU/RAM estimated, GPU real if nvidia-smi available)

Priority 3: psutil CPU% only (no GPU)
  └── Same as above without GPU component
  └── is_estimated=True
```

The `is_estimated` flag is stored with every result so analysis can filter or annotate estimated values.

---

### Data Models (`core/models.py`)

All shared types are dataclasses in a single file:

```
BenchmarkConfig          ← YAML config fields
BenchmarkTask            ← single task (prompt, ground_truth, tools)
TaskResult               ← single task execution result
EnergyMetrics            ← energy for one trial
BenchmarkMetrics         ← aggregated metrics for one trial
TrialResult              ← one trial (tasks + energy + metrics)
BenchmarkResult          ← full experiment (all trials + aggregate)
SystemInfo               ← hardware/software context at run time
```

---

### Database (`utils/database.py`)

SQLite via raw `sqlite3`. Four tables:

```
experiments          ← one row per experiment (config, system_info)
trial_results        ← one row per trial (energy, aggregate metrics)
task_results         ← one row per task per trial (output, score, trace)
benchmark_metrics    ← one row per experiment (cross-trial aggregates)
```

`save_result()` uses `INSERT OR REPLACE` on `experiment_id`, so re-running an experiment cleanly overwrites the previous record.

---

## Data flow diagram

```
YAML config
    │
    ▼
load_config()  ──────────────────────────────────────────────────┐
    │                                                             │
    ▼                                                             │
BenchmarkConfig                                                   │
    │                                                             │
    ├──► get_benchmark_class(name)                                │
    │         └── BaseBenchmark._load_tasks()                     │
    │               └── List[BenchmarkTask]                       │
    │                                                             │
    ├──► get_framework_class(name)                                │
    │         └── BaseAdapter.initialize_agent(config)            │
    │                                                             │
    └──► BenchmarkRunner.run_benchmark()                          │
              │                                                   │
              ├── EnergyProfiler.start()                          │
              │                                                   │
              ├── for task in selected_tasks:                     │
              │     adapter.execute_task(task)                    │
              │       └── LLM API call (OpenAI-compatible)        │
              │     benchmark.evaluate_task(output, task)         │
              │       └── normalize_prediction()                  │
              │       └── evaluate()  ──► score: float            │
              │                                                   │
              ├── EnergyProfiler.stop()  ──► EnergyMetrics        │
              │                                                   │
              ├── MetricsCollector.collect_metrics()              │
              │     └── BenchmarkMetrics                          │
              │                                                   │
              └── BenchmarkResult                                 │
                    │                                             │
                    ▼                                             │
              ResultDatabase.save_result()  ◄────────────────────┘
                    │
                    ▼
              SQLite (experiments_stratified.db)
                    │
                    ▼
              analyze_results.py  ──► Pareto plots, summaries
```

---

## Execution model

### Single experiment

```
run_experiments.py
  ├── load_config(yaml)
  ├── BenchmarkClass(data_path)
  ├── AdapterClass().initialize_agent(config)
  ├── BenchmarkRunner(config).run_benchmark(benchmark, adapter)
  └── ResultDatabase.save_result(result)
```

### Stratified campaign

```
run_stratified_experiments.py
  ├── get_completed_combos(db)          ← skip already-done cells
  ├── build_run_list(completed, ...)    ← benchmark-first rotation
  └── for each (model, framework, benchmark):
        subprocess.run(run_experiments.py, timeout=per_cell_timeout)
```

Each cell runs in a **subprocess** so that a crash or hang in one cell cannot corrupt the parent process or the database. The per-cell timeout is calculated as `task_limit × num_trials × per_task_timeout + overhead`.

---

## Key design decisions

**Abstract base classes enforce contracts.** `BaseBenchmark` and `BaseAdapter` define the interfaces. New benchmarks go in `benchmarks/`, new adapters go in `frameworks/`. The registries in `__init__.py` are the only place that needs updating.

**Benchmark-owned evaluation.** Scoring logic lives in the benchmark class. This prevents adapters from accidentally influencing scores and makes it easy to swap evaluation logic without touching execution code.

**Energy always returns a result.** `EnergyProfiler` never raises. If RAPL is unavailable it falls back to psutil; if psutil fails it returns zero metrics. The `is_estimated` flag signals which path was taken.

**Daemon threads for timeouts.** All adapters use `threading.Thread(daemon=True)` for task execution. When `thread.join(timeout=N)` returns with the thread still alive, the thread is abandoned. Because it's a daemon thread, it won't block process exit. This prevents the campaign from hanging on a single stuck task.

**SQLite is append-friendly.** `INSERT OR REPLACE` on `experiment_id` means re-running an experiment is safe and idempotent.

**Config is the single source of truth.** All experiment parameters flow through `BenchmarkConfig`. There are no hardcoded values in the runner or adapters.

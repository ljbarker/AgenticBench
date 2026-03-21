# AgenticBench Complete Guide

## Overview

AgenticBench is a modular benchmark harness for evaluating agentic systems across multiple task types while tracking execution cost signals such as latency, token use, tool use, and energy. The current implementation is designed around three priorities:

- clean separation between benchmark logic, framework adapters, and persistence
- deterministic experiment setup for repeatable research runs
- transparent reporting of what the harness can and cannot currently claim

This guide reflects the code as implemented in this repository.

## Repository layout

```text
AgenticBench/
|-- analysis/
|   `-- visualization.py
|-- benchmarks/
|   |-- __init__.py
|   |-- base_benchmark.py
|   |-- hotpotqa.py
|   |-- math.py
|   `-- humaneval.py
|-- configs/
|   `-- example_config.yaml
|-- core/
|   |-- benchmark_runner.py
|   |-- energy_profiler.py
|   |-- metrics_collector.py
|   |-- models.py
|   `-- result_analyzer.py
|-- data/
|-- frameworks/
|   |-- __init__.py
|   |-- base_adapter.py
|   |-- autogen_adapter.py
|   `-- langchain_adapter.py
|-- scripts/
|   |-- analyze_results.py
|   `-- run_experiments.py
|-- utils/
|   |-- config.py
|   |-- database.py
|   |-- logging.py
|   `-- tool_registry.py
|-- COMPLETE_GUIDE.md
|-- IMPLEMENTATION_SUMMARY.md
|-- QUICKSTART.md
|-- README.md
|-- requirements.txt
`-- SETUP.md
```

## Design principles

### 1. Benchmarks own evaluation

Adapters only execute tasks. Benchmarks parse outputs and assign scores. This avoids adapter-specific logic silently changing benchmark outcomes.

### 2. Registries replace hard-coded switches

`benchmarks/__init__.py` and `frameworks/__init__.py` expose registries so new modules can be added without editing multiple CLI branches.

### 3. Trials are first-class data

Each run stores:

- experiment metadata
- per-trial summaries
- per-task outputs, traces, errors, and scores
- aggregate metrics across trials

This is necessary for later debugging, significance checks, and thesis reporting.

### 4. Determinism is configurable

The config supports:

- `random_seed`
- `task_limit`
- `task_shuffle`
- benchmark-specific constructor options through `benchmark_options`

## Current benchmarks

### HotpotQA

- evaluation mode: answer matching with token-level F1 fallback
- default tools: `wikipedia_search`, `wikipedia_lookup`
- output convention: final answer after `[ANSWER]`

### MATH

- evaluation mode: normalized exact match
- default tool: `python_calculator`
- output convention: final answer after `[ANSWER]`

### HumanEval

- evaluation mode: direct execution against provided tests
- default tool: `python_executor`
- output convention: code after `[CODE]`

Warning: HumanEval currently uses direct Python execution and should be treated as a research prototype, not a hardened evaluation sandbox.

## Current framework adapters

### AutoGen

- uses `AssistantAgent` and `UserProxyAgent`
- returns message traces, token estimates, and tool-call counts
- requires `pyautogen`

### LangChain

- uses a ReAct-style agent with tools from `utils/tool_registry.py`
- returns intermediate steps as structured trace records
- requires `langchain` and `langchain-openai`

## Tool registry

The default tool registry is intentionally lightweight. It exists to keep adapters modular and to make tool wiring explicit, but it does not claim full benchmark realism.

Included tools:

- `wikipedia_search`
- `wikipedia_lookup`
- `python_calculator`
- `python_executor`

The Wikipedia tools are offline stubs. The calculator is a constrained AST-based evaluator. The executor is intentionally disabled by default for adapter-side use.

## Configuration model

Example fields in `configs/example_config.yaml`:

```yaml
framework: autogen
model: gpt-4o-mini
agent_pattern: react
temperature: 0.2
max_iterations: 8
timeout: 300
num_trials: 3
energy_backend: rapl
random_seed: 42
task_limit: 25
task_shuffle: true
api_key: YOUR_API_KEY_HERE
tools:
  - wikipedia_search
  - wikipedia_lookup
  - python_calculator
benchmark_options: {}
```

## Running experiments

Basic usage:

```bash
python scripts/run_experiments.py \
  --config configs/example_config.yaml \
  --benchmark hotpotqa \
  --framework autogen \
  --data-path ./data \
  --subset test
```

What happens during a run:

1. config is loaded and normalized
2. a benchmark is instantiated from the registry
3. an adapter is instantiated from the registry
4. tasks are selected deterministically from the benchmark
5. each task is executed and then scored by the benchmark
6. trial metrics are computed
7. aggregate metrics are computed across trials
8. all evidence is saved to SQLite

## Stored results

The SQLite database contains four tables:

- `experiments`
- `trial_results`
- `task_results`
- `benchmark_metrics`

This supports both high-level summaries and task-level audits.

## Inspecting results

List summaries:

```bash
python scripts/analyze_results.py --db-path results/experiments.db
```

Inspect one run:

```bash
python scripts/analyze_results.py \
  --db-path results/experiments.db \
  --experiment-id <experiment_id>
```

If multiple runs are present, the analysis script also writes a Pareto frontier plot to `results/plots/pareto_frontier.png`.

## Critical evaluation against benchmark best practice

The framework is closer to good benchmark practice than the original scaffold, but it is not finished.

### What is strong now

- open and inspectable evaluation harness
- modular separation of execution, scoring, persistence, and analysis
- deterministic task selection controls
- task-level trace retention
- trial-aware aggregate reporting

### What remains weak

- no held-out or contamination-resistant evaluation split
- no trivial, oracle, or human baselines
- only a minimal unit-test scaffold so far
- no benchmark cards or explicit benchmark maintenance process
- HumanEval execution path is not sandboxed
- default tool integrations are placeholders, not production benchmark environments

## Relation to the papers in `Papers/`

The current implementation was reviewed against the themes emphasized by the local papers:

- `BestPracticesforAgenticBenchmarks.pdf`
  - prioritize benchmark validity, transparent reporting, and flaw disclosure
- `TheCostofDynamicReasoning.pdf`
  - motivate keeping cost and energy signals alongside quality metrics
- `Energy-AwareData-DrivenModelSelection.pdf`
  - motivate energy-aware comparisons rather than accuracy-only reporting
- `AnEmpiricalStudyofTestingPractices.pdf`
  - motivate evaluation designs that are realistic and auditable

## Recommended next work

1. Add tests for every benchmark parser and evaluator.
2. Add baseline agents and a no-op trivial agent.
3. Introduce benchmark cards with assumptions and known limitations.
4. Replace the HumanEval `exec` path with a proper sandbox.
5. Add a contamination-aware held-out evaluation workflow.

# AgenticBench

A modular research harness for evaluating agentic AI systems across benchmark tasks, jointly measuring **task performance** and **energy consumption**.

Built as the primary artifact of a Master's thesis at Cal Poly SLO (Spring 2026) by Logan Barker, advised by Dr. Franz Kurfess.

---

## What it does

- Runs curated benchmark tasks (GSM8K, MATH, HumanEval, MBPP, HotpotQA, 2WikiMultihopQA) against agentic systems
- Collects latency, token usage, tool-call counts, and energy signals per task and trial
- Supports three agent frameworks: LangChain, AutoGen, CrewAI
- Supports local models via Ollama and API models via any OpenAI-compatible endpoint
- Persists full experiment traces to SQLite for reproducibility and post-hoc analysis
- Generates Pareto-frontier visualizations of performance vs. energy trade-offs

---

## Quick start

```bash
# 1. Clone and set up (Python 3.12 required)
git clone https://github.com/ljbarker/AgenticBench.git
cd AgenticBench
py -3.12 -m venv .venv && .venv\Scripts\Activate.ps1  # Windows
# python3.12 -m venv .venv && source .venv/bin/activate  # macOS/Linux

pip install -e .

# 2. Add API key
echo OPENAI_API_KEY=your_key > .env

# 3. Download benchmark data
python scripts/download_data.py

# 4. Run a single experiment
python scripts/run_experiments.py \
  --config configs/macos_gptoss_langchain.yaml \
  --benchmark gsm8k \
  --framework langchain \
  --data-path ./data

# 5. Run the full stratified campaign (84 cells)
python scripts/run_stratified_experiments.py --db-path results/experiments_stratified.db
```

---

## Supported benchmarks

| Benchmark | Domain | Metric |
|---|---|---|
| GSM8K | Grade-school math | Exact numeric match |
| MATH | Competition math | Normalized symbolic match |
| HumanEval | Code generation | Pass@1 |
| MBPP | Code generation | Pass@1 |
| HotpotQA | Multi-hop QA | Token F1 |
| 2WikiMultihopQA | Multi-hop QA | Token F1 |

## Supported frameworks

| Framework | Key | Notes |
|---|---|---|
| LangChain 1.x | `langchain` | LangGraph ReAct agent |
| AutoGen 0.4.x | `autogen` | Single-agent AssistantAgent |
| AutoGen 0.4.x | `autogen_multiagent` | Two-agent Planner + Executor |
| CrewAI 1.x | `crewai` | Single-agent crew (requires Python < 3.14) |
| Empty baseline | `baseline_empty` | Always returns empty string |
| Random baseline | `baseline_random` | Returns random plausible answer |

---

## Documentation

Full documentation is in [`docs/`](docs/):

| Document | Description |
|---|---|
| [docs/setup.md](docs/setup.md) | Installation on Windows, macOS, Linux |
| [docs/quickstart.md](docs/quickstart.md) | Run your first experiment in 5 minutes |
| [docs/architecture.md](docs/architecture.md) | System diagrams and design decisions |
| [docs/benchmarks.md](docs/benchmarks.md) | Benchmark details and expected performance |
| [docs/frameworks.md](docs/frameworks.md) | Framework adapter details |
| [docs/configuration.md](docs/configuration.md) | Full YAML config reference |
| [docs/experiments.md](docs/experiments.md) | Running experiments and analyzing results |
| [docs/energy.md](docs/energy.md) | Energy measurement backends |
| [docs/nautilus.md](docs/nautilus.md) | NRP Nautilus Kubernetes setup, local GPU jobs, and result collection |
| [docs/extending.md](docs/extending.md) | Adding new benchmarks, frameworks, tools |
| [docs/api.md](docs/api.md) | Python API reference |

---

## NRP Nautilus cluster runs

Cluster submission lives in `k8s/submit_jobs.py`. For thesis-grade local-model energy measurements, use GPU-local jobs so Ollama and the benchmark run in the same GPU container:

```bash
# Local 3B matrix with per-cell GPU energy measurement
python k8s/submit_jobs.py --model-set local3b --local-mode gpu-job

# Quick smoke run before launching a full matrix
python k8s/submit_jobs.py --models qwen2.5:3b --frameworks langchain \
  --benchmarks humaneval --local-mode gpu-job --task-limit 5 --num-trials 1 --timeout 90

# API model matrix
python k8s/submit_jobs.py --model-set api

# Add AutoGen Planner+Executor cells where configs exist
python k8s/submit_jobs.py --model-set all --include-multiagent --benchmarks math gsm8k
```

The older shared `ollama-service` path remains available with `--local-mode service`, but its per-cell rows exclude the service GPU and should be treated as throughput/correctness evidence rather than local-model energy evidence. Runtime overrides (`--task-limit`, `--num-trials`, `--timeout`) are useful for short smoke runs before committing GPU time to the full campaign; each Job prints the effective cloned config before execution.

---

## Project structure

```
AgenticBench/
├── core/                   # Execution engine
│   ├── benchmark_runner.py     # Orchestrates trials, tasks, energy profiling
│   ├── energy_profiler.py      # RAPL / psutil / nvidia-smi backends
│   ├── metrics_collector.py    # Per-trial and aggregate metric computation
│   ├── models.py               # All shared dataclasses
│   └── result_analyzer.py      # Post-run analysis helpers
├── benchmarks/             # One file per benchmark
│   ├── base_benchmark.py       # BaseBenchmark ABC
│   ├── gsm8k.py
│   ├── math.py
│   ├── humaneval.py
│   ├── mbpp.py
│   ├── hotpotqa.py
│   └── twowiki.py
├── frameworks/             # One file per agent framework
│   ├── base_adapter.py         # BaseAdapter ABC
│   ├── langchain_adapter.py
│   ├── autogen_adapter.py
│   ├── autogen_multiagent_adapter.py  # Planner + Executor two-agent
│   ├── crewai_adapter.py
│   └── baseline_adapter.py
├── utils/
│   ├── config.py               # YAML → BenchmarkConfig loader
│   ├── database.py             # ResultDatabase (SQLite)
│   ├── tool_registry.py        # TOOL_REGISTRY + resolve_tools()
│   └── system_info.py          # Hardware/software context collection
├── scripts/
│   ├── run_experiments.py          # Single experiment CLI
│   ├── run_stratified_experiments.py  # Full campaign runner
│   ├── analyze_results.py          # Result analysis + Pareto plots
│   └── download_data.py            # HuggingFace data downloader
├── configs/                # YAML experiment configs
├── data/                   # Benchmark data (gitignored)
├── results/                # SQLite databases + plots
├── tests/unit/             # pytest unit tests (119 tests)
├── docs/                   # Full documentation
└── notebooks/              # Jupyter analysis notebook
```

---

## Known limitations

- Energy is estimated (not hardware-measured) on Windows and macOS
- HumanEval code execution is not sandboxed
- 2WikiMultihopQA uses a 1,000-record streaming sample (full dataset is 682 MB) so local and Nautilus data setup stay lightweight
- CrewAI requires Python 3.10–3.13 (not 3.14+)
- No oracle or human baselines

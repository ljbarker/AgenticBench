# AgenticBench Setup Guide

## Purpose

This guide describes the setup required for the current AgenticBench implementation. It is focused on the code in this repository, not on planned future features.

## 1. Prerequisites

Minimum:

- Python 3.10+
- Git
- enough disk space for your chosen datasets and result files

Recommended for fuller experiments:

- Linux if you want the best chance of hardware-backed energy measurement
- NVIDIA GPU if you plan to run local models
- a dedicated virtual environment

## 2. Install dependencies

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

### Linux or macOS

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Notes:

- `perun` is used when available for energy monitoring
- `nvidia-ml-py3` is included for optional GPU telemetry integrations
- LangChain and AutoGen dependencies are both installed by default because the harness supports both adapters

## 3. Configure model access

The config file supports either an inline API key or an environment variable.

### Environment variable

```powershell
$env:OPENAI_API_KEY="your-key"
```

### Config file

Copy the example and edit it:

```powershell
Copy-Item configs\example_config.yaml configs\my_config.yaml
```

Fields you are most likely to change:

- `model`
- `framework`
- `num_trials`
- `task_limit`
- `task_shuffle`
- `tools`
- `benchmark_options`

## 4. Prepare benchmark data

AgenticBench expects a benchmark-specific file under the root passed to `--data-path`.

### HotpotQA

Expected file names checked by the harness:

- `hotpotqa_test.json`
- `hotpot_dev_distractor_v1.json`
- `hotpotqa_<subset>.json`

Recommended location:

```text
data/hotpotqa/hotpotqa_test.json
```

### MATH

Expected file names checked by the harness:

- `math_test.jsonl`
- `math_<subset>.jsonl`

Recommended location:

```text
data/math/math_test.jsonl
```

### HumanEval

Expected file names checked by the harness:

- `humaneval_test.jsonl`
- `HumanEval.jsonl`
- `humaneval_<subset>.jsonl`

Recommended location:

```text
data/humaneval/humaneval_test.jsonl
```

## 5. Energy profiling setup

### Best case: Linux + supported counters

If Perun and the relevant hardware counters are available, the harness will use them.

### Fallback mode

If Perun is missing or the backend is unavailable, AgenticBench falls back to a conservative estimated-energy path and records that the reading was estimated.

This means:

- the run still completes
- energy comparisons are weaker than hardware-backed measurements
- the estimated status is stored in the database and should be reported in analysis

## 6. Run the harness

### Example: HotpotQA with AutoGen

```powershell
python scripts\run_experiments.py `
  --config configs\my_config.yaml `
  --benchmark hotpotqa `
  --framework autogen `
  --data-path .\data\hotpotqa `
  --subset test `
  --db-path results\experiments.db
```

### Example: MATH with LangChain

```powershell
python scripts\run_experiments.py `
  --config configs\my_config.yaml `
  --benchmark math `
  --framework langchain `
  --data-path .\data\math `
  --subset test
```

## 7. Analyze stored results

List experiment summaries:

```powershell
python scripts\analyze_results.py --db-path results\experiments.db
```

Inspect a specific experiment:

```powershell
python scripts\analyze_results.py `
  --db-path results\experiments.db `
  --experiment-id <experiment_id>
```

If enough runs exist, the script also writes a Pareto frontier plot into `results/plots/`.

## 8. Verification checklist

You have a valid setup when all of the following are true:

- `pip install -r requirements.txt` completes successfully
- the selected benchmark data file is present under your chosen `--data-path`
- `scripts/run_experiments.py` creates rows in `results/experiments.db`
- `scripts/analyze_results.py` lists those runs
- the experiment record shows whether energy was estimated or hardware-backed

## 9. Known limitations you should report honestly

The current implementation should be described as a modular research harness, not a fully mature public benchmark platform.

Report these limitations when using it:

- no private held-out split or contamination mitigation workflow yet
- no trivial baseline, human baseline, or oracle solver baseline yet
- HumanEval uses direct execution and is not sandboxed
- default tool implementations are simple local stubs, not benchmark-faithful environments
- only a minimal unit-test scaffold is present today

Those limitations matter because benchmark best-practice guidance stresses open harnesses, flaw disclosure, baseline reporting, and careful outcome validity.

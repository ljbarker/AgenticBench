# AgenticBench Quickstart

## 1. Create an environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If `python` is not on your PATH, use the full interpreter path for your local installation.

## 2. Prepare data

Expected locations:

- `data/hotpotqa/hotpotqa_test.json`
- `data/math/math_test.jsonl`
- `data/humaneval/humaneval_test.jsonl`

You can also point `--data-path` at another root directory that contains those files.

## 3. Copy the example config

```powershell
Copy-Item configs\example_config.yaml configs\my_config.yaml
```

Then edit:

- `model`
- `api_key` or `OPENAI_API_KEY`
- `num_trials`
- `task_limit`
- `tools`

## 4. Run a benchmark

```powershell
python scripts\run_experiments.py `
  --config configs\my_config.yaml `
  --benchmark hotpotqa `
  --framework autogen `
  --data-path .\data `
  --subset test
```

## 5. Inspect results

```powershell
python scripts\analyze_results.py --db-path results\experiments.db
```

For one run:

```powershell
python scripts\analyze_results.py `
  --db-path results\experiments.db `
  --experiment-id <experiment_id>
```

## What the quickstart now gives you

- benchmark-owned task scoring
- trial-aware aggregate metrics
- SQLite records for experiments, trials, and task traces
- deterministic task selection through config

## Important limitations

- energy may be estimated if Perun or hardware counters are unavailable
- Wikipedia tools are offline stubs by default
- HumanEval currently executes code directly and should not be treated as sandboxed
- there is not yet a built-in trivial baseline, oracle baseline, or private test split

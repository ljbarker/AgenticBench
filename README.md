# AgenticBench

AgenticBench is a modular research harness for evaluating agentic systems across benchmark tasks while collecting latency, token, tool-use, and energy signals.

## Current capabilities

- registry-based benchmark and framework selection
- benchmark-owned task evaluation logic
- multi-trial execution with aggregate metrics
- SQLite persistence for experiments, trials, and task traces
- basic analysis and Pareto plotting from stored runs

## Included benchmarks

- HotpotQA
- MATH
- HumanEval

## Included framework adapters

- AutoGen
- LangChain

## Quick start

```powershell
python scripts\run_experiments.py `
  --config configs\example_config.yaml `
  --benchmark hotpotqa `
  --framework autogen `
  --data-path .\data\hotpotqa
```

Then inspect results:

```powershell
python scripts\analyze_results.py --db-path results\experiments.db
```

## Important limitations

- tool integrations are lightweight by default
- energy may be estimated if hardware-backed measurement is unavailable
- HumanEval execution is not sandboxed
- no built-in trivial, oracle, or human baselines yet
- no held-out contamination-resistant evaluation split yet

See `SETUP.md`, `QUICKSTART.md`, `COMPLETE_GUIDE.md`, and `IMPLEMENTATION_SUMMARY.md` for the current state of the project.

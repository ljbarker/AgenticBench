# Quickstart

Run your first experiment in 5 minutes.

---

## Prerequisites

- Python 3.12 venv activated
- `pip install -e .` completed
- Benchmark data downloaded (`python scripts/download_data.py`)
- `.env` file with `OPENAI_API_KEY` set (for API experiments)
- Ollama running with models pulled (for local experiments)

---

## Option A — API model (gpt-oss, no GPU required)

```bash
python scripts/run_experiments.py \
  --config configs/macos_gptoss_langchain.yaml \
  --benchmark gsm8k \
  --framework langchain \
  --data-path ./data
```

Expected output:

```
============================================================
Experiment Summary
============================================================
  Experiment ID : gsm8k_langchain_gpt-oss_20260519_...
  Benchmark     : gsm8k
  Framework     : langchain
  Model         : gpt-oss
  Tasks         : 20
  Trials        : 3
  Accuracy      : 0.850
  Total energy  : 12345.67 J [ESTIMATED ENERGY]
============================================================
```

---

## Option B — Local model (Ollama, no API key needed)

Make sure `ollama serve` is running, then:

```bash
python scripts/run_experiments.py \
  --config configs/macos_qwen25_langchain.yaml \
  --benchmark math \
  --framework langchain \
  --data-path ./data
```

---

## Option C — Baseline validation (no API, no Ollama)

```bash
python scripts/run_experiments.py \
  --config configs/thesis_baseline_empty.yaml \
  --benchmark humaneval \
  --framework baseline_empty \
  --data-path ./data
```

This should produce `Accuracy: 0.000` — confirming the benchmark floor.

---

## View results

```bash
# List all experiments
python scripts/_list_experiments.py

# Inspect the most recent experiment in detail
python scripts/_inspect_results.py

# Generate Pareto plots
python scripts/analyze_results.py --db-path results/experiments.db --output-dir results/plots
```

---

## Run the full stratified campaign

The campaign runs 84 cells (4 models × 3 frameworks × 6 benchmarks + 12 baselines), skipping any already-completed cells:

```bash
python scripts/run_stratified_experiments.py --db-path results/experiments_stratified.db
```

Preview without running:

```bash
python scripts/run_stratified_experiments.py --dry-run
```

Run only specific models or benchmarks:

```bash
python scripts/run_stratified_experiments.py --models gpt-oss --benchmarks math gsm8k
python scripts/run_stratified_experiments.py --frameworks langchain --skip-baselines
```

---

## Key files at a glance

```
AgenticBench/
├── scripts/run_experiments.py          # single experiment runner
├── scripts/run_stratified_experiments.py  # full campaign runner
├── scripts/analyze_results.py          # result analysis + plots
├── configs/                            # YAML experiment configs
├── data/                               # benchmark data (gitignored)
├── results/experiments_stratified.db  # SQLite results store
└── results/plots/                      # generated plots
```

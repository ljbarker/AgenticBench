# Running Experiments

---

## Single experiment

```bash
python scripts/run_experiments.py \
  --config configs/macos_gptoss_langchain.yaml \
  --benchmark gsm8k \
  --framework langchain \
  --data-path ./data \
  --db-path results/experiments.db
```

### All flags

| Flag | Default | Description |
|---|---|---|
| `--config` | required | Path to YAML config file |
| `--benchmark` | required | Benchmark key (gsm8k, math, humaneval, mbpp, hotpotqa, 2wikimultihop) |
| `--framework` | required | Framework key (langchain, autogen, crewai, baseline_empty, baseline_random) |
| `--data-path` | `data/` | Root directory containing benchmark data subdirectories |
| `--subset` | `test` | Benchmark subset name (used in data file lookup) |
| `--db-path` | `results/experiments.db` | SQLite database path |
| `--log-file` | `results/experiment.log` | Log file path |

### Output

The script prints a summary to stdout and writes full results to the database:

```
============================================================
Experiment Summary
============================================================
  Experiment ID : gsm8k_langchain_gpt-oss_20260519_150000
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

## Stratified campaign

The campaign runner executes the full 84-cell matrix and skips already-completed cells:

```bash
python scripts/run_stratified_experiments.py \
  --db-path results/experiments_stratified.db
```

### Campaign matrix

```
4 models × 3 frameworks × 6 benchmarks = 72 main cells
+ 2 baselines × 6 benchmarks            = 12 baseline cells
                                         = 84 total cells
```

**Models:**
- Local: `qwen2.5:3b`, `llama3.2:3b` (via Ollama, 1 trial each)
- API: `gpt-oss`, `qwen3` (via NRP Nautilus, 3 trials each)

**Frameworks:** `langchain`, `autogen`, `crewai`

**Benchmarks:** `math`, `gsm8k`, `humaneval`, `mbpp`, `hotpotqa`, `2wikimultihop`

### Ordering strategy

Benchmarks rotate within each model×framework block (benchmark-first rotation). This spreads energy measurements across the session rather than clustering all math tasks at the start.

```
Cell 1:  qwen2.5:3b × langchain × math
Cell 2:  qwen2.5:3b × autogen   × math
Cell 3:  qwen2.5:3b × crewai    × math
Cell 4:  llama3.2:3b × langchain × math
...
Cell 13: qwen2.5:3b × langchain × gsm8k
Cell 14: qwen2.5:3b × autogen   × gsm8k
...
```

### Campaign flags

| Flag | Default | Description |
|---|---|---|
| `--db-path` | `results/experiments_stratified.db` | Results database |
| `--dry-run` | false | Print run order without executing |
| `--models` | all | Restrict to specific models |
| `--frameworks` | all | Restrict to specific frameworks |
| `--benchmarks` | all | Restrict to specific benchmarks |
| `--skip-baselines` | false | Skip baseline_empty and baseline_random cells |
| `--include-multiagent` | false | Include multi-agent (autogen_multiagent Planner+Executor) cells |

### Examples

```bash
# Preview the full run order
python scripts/run_stratified_experiments.py --dry-run

# Run only API models
python scripts/run_stratified_experiments.py --models gpt-oss qwen3

# Run only math and gsm8k, skip baselines
python scripts/run_stratified_experiments.py --benchmarks math gsm8k --skip-baselines

# Resume after interruption (already-completed cells are skipped automatically)
python scripts/run_stratified_experiments.py --db-path results/experiments_stratified.db
```

### Timeout safety

Each cell runs in a subprocess with a calculated timeout:

| Model type | Formula | Example |
|---|---|---|
| Local | `20 × 1 × 120s + 120s` | 2,520s (~42 min) |
| API | `20 × 3 × 300s + 120s` | 18,120s (~5 hours) |
| Baseline | `20 × 1 × 10s + 60s` | 260s |

If a subprocess exceeds its timeout, it is killed and the cell is marked as failed. The campaign continues with the next cell.

---

## Monitoring progress

```bash
# Check completed vs remaining cells
python scripts/run_stratified_experiments.py --dry-run --db-path results/experiments_stratified.db

# Tail the live log
Get-Content results\multiagent_campaign.log -Tail 20   # Windows
tail -f results/multiagent_campaign.log                # Linux/macOS

# List all completed experiments
python scripts/_list_experiments.py

# Inspect the most recent experiment
python scripts/_inspect_results.py

# Full campaign health report
python scripts/_campaign_analysis.py

# Extract all experiment results as a formatted table (for thesis analysis)
python scripts/_extract_results.py
```

---

## Nautilus cluster campaign

Use `k8s/submit_jobs.py` for Kubernetes-backed experiments on NRP Nautilus. Local-model energy evidence should use GPU-local jobs:

```bash
# Local 3B single-agent matrix, measured in the same GPU container as Ollama
python k8s/submit_jobs.py --model-set local3b --local-mode gpu-job

# Smoke test the GPU-local path before launching a full matrix
python k8s/submit_jobs.py --models qwen2.5:3b --frameworks langchain \
  --benchmarks humaneval --local-mode gpu-job --task-limit 5 --num-trials 1 --timeout 90

# Larger local models, LangChain first
python k8s/submit_jobs.py --model-set local7b --local-mode gpu-job

# API model matrix
python k8s/submit_jobs.py --model-set api

# Add available AutoGen Planner+Executor cells
python k8s/submit_jobs.py --model-set all --include-multiagent --benchmarks math gsm8k
```

Cluster databases are separated by measurement meaning:

| Database | Contents | Energy interpretation |
|---|---|---|
| `/results/experiments_nautilus_gpu.db` | `--local-mode gpu-job` local Ollama cells | Best local-model energy evidence; benchmark and Ollama share the GPU Job |
| `/results/experiments_nautilus_service.db` | `--local-mode service` local Ollama cells | Throughput/correctness only; excludes shared Ollama Deployment GPU |
| `/results/experiments_nautilus.db` | API endpoint cells | Client-side framework/API overhead only |

Use `--task-limit`, `--num-trials`, and `--timeout` for smoke tests or bounded diagnostic runs. GPU-local rows record the actual backend used in system metadata; if RAPL is not exposed by the selected node, the profiler falls back to `psutil+nvidia-smi` and marks CPU energy as estimated while still sampling GPU power with `nvidia-smi`.

See [nautilus.md](nautilus.md) for PVC setup, secrets, monitoring, and result collection.

---

### Campaign analysis report

`scripts/_campaign_analysis.py` reads `results/experiments_stratified.db` and prints a structured health report for the full 84-cell matrix. Run it from the `AgenticBench/` directory:

```bash
python scripts/_campaign_analysis.py
```

The report has five sections:

| Section | What it shows |
|---|---|
| **SUCCESSFUL** | Cells with ≤25% timeouts and ≤25% errors |
| **TIMEOUT-HEAVY** | Cells where >25% of tasks timed out |
| **ERROR-HEAVY** | Cells where >25% of tasks raised non-timeout errors |
| **MISSING CELLS** | Model × framework × benchmark combinations not yet in the DB |
| **SUMMARY** | Counts for each category plus a list of experiment IDs to delete and re-run |

Each row shows model, framework, benchmark, average score, task count, timeout count, error count, and average latency.

The "Cells to delete & re-run" list at the bottom gives the exact experiment IDs for any timeout-heavy or error-heavy cells, making it straightforward to remove bad records and re-run those cells:

```bash
# Example: delete a bad record then re-run
sqlite3 results/experiments_stratified.db \
  "DELETE FROM experiments WHERE experiment_id = 'math_autogen_qwen2.5:3b_20260519_120000';"
python scripts/run_stratified_experiments.py --models qwen2.5:3b --frameworks autogen --benchmarks math
```

---

### Extract results table

`scripts/_extract_results.py` reads `results/experiments_stratified.db` and prints a flat results table plus a timeout breakdown — useful for pulling numbers into thesis analysis. Run it from the `AgenticBench/` directory:

```bash
python scripts/_extract_results.py
```

The script produces two sections:

| Section | What it shows |
|---|---|
| **Results table** | One row per experiment: model, framework, benchmark, avg score ± std, total energy (J) ± std, avg latency, avg tokens/task, avg tool calls/task, and performance-energy ratio |
| **Timeout analysis** | Only experiments with at least one timeout; shows timeout count and percentage out of total tasks |

The columns map directly to the `benchmark_metrics` table (joined with `experiments`):

| Column | Source field |
|---|---|
| Score / Std | `avg_score`, `score_std` |
| Energy(J) / EStd | `total_energy_j`, `energy_std_j` |
| Lat(s) | `avg_latency` |
| Tokens | `avg_tokens_per_task` |
| Tools | `avg_tool_calls_per_task` |
| PER | `performance_energy_ratio` |

---

## Analyzing results

```bash
# Generate Pareto frontier plot
python scripts/analyze_results.py \
  --db-path results/experiments_stratified.db \
  --output-dir results/plots

# Inspect a specific experiment
python scripts/analyze_results.py \
  --db-path results/experiments_stratified.db \
  --experiment-id gsm8k_langchain_gpt-oss_20260519_150000
```

The Pareto plot shows accuracy vs. energy consumption for all experiments, with the Pareto frontier highlighted. Points on the frontier represent the best accuracy achievable at each energy budget.

---

## Database schema

Results are stored in SQLite at the path specified by `--db-path`.

```sql
-- One row per experiment
experiments (
    experiment_id TEXT PRIMARY KEY,
    timestamp TEXT,
    framework TEXT,
    agent_pattern TEXT,
    model_name TEXT,
    benchmark TEXT,
    config TEXT,          -- JSON
    benchmark_metadata TEXT,  -- JSON
    system_info TEXT      -- JSON (OS, CPU, GPU, Python version)
)

-- One row per trial
trial_results (
    experiment_id TEXT,
    trial_index INTEGER,
    started_at TEXT,
    duration REAL,
    total_energy_j REAL,
    avg_power_w REAL,
    peak_power_w REAL,
    cpu_energy_j REAL,
    gpu_energy_j REAL,
    memory_energy_j REAL,
    estimated_energy INTEGER,
    accuracy REAL,
    avg_score REAL,
    success_rate REAL,
    avg_latency REAL,
    total_tokens INTEGER,
    num_tool_calls INTEGER
)

-- One row per task per trial
task_results (
    experiment_id TEXT,
    trial_index INTEGER,
    task_id TEXT,
    success INTEGER,
    score REAL,
    latency REAL,
    tokens INTEGER,
    tool_calls INTEGER,
    num_turns INTEGER,
    output TEXT,
    normalized_prediction TEXT,
    error TEXT,
    trace TEXT,           -- JSON
    metadata TEXT         -- JSON
)

-- One row per experiment (cross-trial aggregates)
benchmark_metrics (
    experiment_id TEXT PRIMARY KEY,
    accuracy REAL,
    avg_score REAL,
    score_std REAL,
    success_rate REAL,
    avg_latency REAL,
    latency_std REAL,
    total_tokens INTEGER,
    avg_tokens_per_task REAL,
    num_tool_calls INTEGER,
    avg_tool_calls_per_task REAL,
    total_energy_j REAL,
    energy_std_j REAL,
    energy_per_task REAL,
    avg_power_w REAL,
    energy_per_token REAL,
    performance_energy_ratio REAL,
    completed_tasks INTEGER,
    estimated_energy INTEGER
)
```

---

## Jupyter notebook

`notebooks/results_analysis.ipynb` provides interactive analysis of the database, including:

- Summary tables by model, framework, and benchmark
- Accuracy vs. energy scatter plots
- Pareto frontier visualization
- Per-benchmark breakdown
- Trial-level variance analysis

Open with:

```bash
jupyter notebook notebooks/results_analysis.ipynb
```

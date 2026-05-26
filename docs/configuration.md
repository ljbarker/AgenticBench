# Configuration Reference

All experiment parameters are controlled by a YAML config file passed to `run_experiments.py` via `--config`.

---

## Full field reference

```yaml
# ── Required ──────────────────────────────────────────────────────────────────

framework: langchain          # adapter key: langchain | autogen | crewai |
                              #   baseline_empty | baseline_random

model: gpt-oss                # model identifier passed to the LLM client
                              # API models: gpt-oss, qwen3, gpt-4o-mini, etc.
                              # Local (Ollama): qwen2.5:3b, llama3.2:3b, etc.

# ── Agent behaviour ───────────────────────────────────────────────────────────

agent_pattern: react          # informational label stored in results
                              # react | autogen_react | crewai_single | baseline

temperature: 0.0              # LLM sampling temperature (0.0 = deterministic)

max_iterations: 8             # max reasoning/tool-call cycles per task
                              # LangChain: controls LangGraph recursion limit
                              # AutoGen: controls MaxMessageTermination
                              # CrewAI: controls Agent.max_iter

max_tokens: 4096              # max tokens in the LLM response
                              # Increase to 8192 for qwen3 (extended CoT)
                              # Default: 4096 if not set

timeout: 120                  # per-task wall-clock timeout in seconds
                              # Task is abandoned and scored 0 if exceeded
                              # Use 300 for qwen3 or complex MATH problems

# ── Experiment design ─────────────────────────────────────────────────────────

num_trials: 3                 # number of repeated runs for statistical aggregation
                              # API models: 3 (fast enough)
                              # Local models: 1 (slow inference)
                              # Baselines: 1 (deterministic)

random_seed: 42               # seed for deterministic task selection and shuffling
                              # Must be consistent across runs for reproducibility

task_limit: 20                # number of tasks to sample from the benchmark
                              # null = use all tasks

task_shuffle: true            # whether to shuffle tasks before selecting task_limit
                              # true + random_seed = deterministic random subset

# ── Energy measurement ────────────────────────────────────────────────────────

energy_backend: psutil        # psutil | rapl | nvidia-smi
                              # psutil: cross-platform CPU% estimate + optional GPU
                              # rapl: Linux only, hardware-accurate Intel CPU
                              # nvidia-smi: GPU-only (rarely used directly)
                              # Falls back to psutil if requested backend unavailable

# ── API / model endpoint ──────────────────────────────────────────────────────

api_key: YOUR_API_KEY_HERE    # API key — replaced with OPENAI_API_KEY env var
                              # if value is placeholder, null, or empty string
                              # Use "ollama" for local Ollama models (no auth needed)
                              # Use "none" for baselines

api_base: https://ellm.nrp-nautilus.io/v1
                              # OpenAI-compatible base URL
                              # NRP Nautilus: https://ellm.nrp-nautilus.io/v1
                              # Ollama: http://localhost:11434/v1
                              # Standard OpenAI: omit or set to null

# ── Tools ─────────────────────────────────────────────────────────────────────

tools:                        # list of tool names from utils/tool_registry.py
  - wikipedia_search          # search Wikipedia by query
  - wikipedia_lookup          # look up Wikipedia article by exact title
  - python_calculator         # evaluate safe arithmetic expressions
  # - python_executor         # stub for code generation tasks (rarely needed)

# ── Benchmark options ─────────────────────────────────────────────────────────

benchmark_options: {}         # passed to benchmark constructor as **options
                              # currently unused by all built-in benchmarks
```

---

## Config files by use case

### Local model (Ollama)

```yaml
framework: langchain
model: qwen2.5:3b
temperature: 0.0
max_iterations: 6
max_tokens: 4096
timeout: 120
num_trials: 1          # 1 trial — local inference is slow
energy_backend: psutil
random_seed: 42
task_limit: 20
task_shuffle: true
api_key: ollama
api_base: http://localhost:11434/v1
tools: [wikipedia_search, wikipedia_lookup, python_calculator]
benchmark_options: {}
```

### API model (standard)

```yaml
framework: langchain
model: gpt-oss
temperature: 0.0
max_iterations: 8
max_tokens: 4096
timeout: 120
num_trials: 3          # 3 trials for statistical significance
energy_backend: psutil
random_seed: 42
task_limit: 20
task_shuffle: true
api_key: YOUR_API_KEY_HERE
api_base: https://ellm.nrp-nautilus.io/v1
tools: [wikipedia_search, wikipedia_lookup, python_calculator]
benchmark_options: {}
```

### API model with extended CoT (qwen3)

```yaml
framework: langchain
model: qwen3
temperature: 0.0
max_iterations: 8
max_tokens: 8192       # qwen3 generates long chain-of-thought responses
timeout: 300           # generous timeout for complex problems
num_trials: 3
energy_backend: psutil
random_seed: 42
task_limit: 20
task_shuffle: true
api_key: YOUR_API_KEY_HERE
api_base: https://ellm.nrp-nautilus.io/v1
tools: [wikipedia_search, wikipedia_lookup, python_calculator]
benchmark_options: {}
```

### Baseline

```yaml
framework: baseline_empty
model: trivial_empty
agent_pattern: baseline
temperature: 0.0
max_iterations: 1
timeout: 10
num_trials: 1
energy_backend: psutil
random_seed: 42
task_limit: 20
task_shuffle: true
api_key: none
api_base: null
tools: []
benchmark_options: {}
```

---

## API key resolution

The config loader resolves API keys in this order:

1. Value in the YAML file (if not a placeholder)
2. `OPENAI_API_KEY` environment variable
3. `.env` file found by walking up from the config file's directory

Placeholder values that trigger env var lookup: `YOUR_API_KEY_HERE`, `null`, `""`, `None`.

---

## Pre-built configs

All configs live in `configs/`. Naming convention:

| Prefix | Description |
|---|---|
| `macos_*` | Used by the stratified campaign runner on Windows/macOS/Linux |
| `nautilus_*` | Used for Kubernetes cluster runs on NRP Nautilus |
| `multiagent_*` | Multi-agent (Planner+Executor) cells for the autogen_multiagent framework |
| `thesis_*` | Legacy configs kept for backward compatibility |
| `example_config.yaml` | Annotated reference config |

The stratified campaign uses the `macos_*` configs exclusively. The `thesis_*` configs are kept for backward compatibility with `run_stratified_experiments.py`.

### Nautilus cluster configs (`nautilus_*`)

Nautilus configs differ from workstation configs in three ways:

- `energy_backend: rapl` — Linux cluster nodes may expose RAPL hardware counters; on GPU-local jobs this combines with `nvidia-smi` when available
- `api_base: http://ollama-service:11434/v1` — points to the in-cluster Ollama `ClusterIP` service for `--local-mode service`
- `num_trials: 3` — cluster throughput is high enough to run 3 trials even for local models

For thesis energy runs, `k8s/submit_jobs.py --local-mode gpu-job` rewrites the cloned config at job start to use `api_base: http://localhost:11434/v1`, because that Job starts Ollama in the same GPU container that runs AgenticBench. This makes the energy profiler's `rapl+nvidia-smi` measurements attributable to the local model inference workload. Service-mode configs are still useful for correctness and throughput checks, but their benchmark-process energy excludes the shared Ollama Deployment's GPU.

```yaml
# nautilus_qwen25_3b_langchain.yaml — qwen2.5:3b via in-cluster Ollama + LangChain
framework: langchain
model: qwen2.5:3b
agent_pattern: react
temperature: 0.0
max_iterations: 6
max_tokens: 4096
timeout: 120
num_trials: 3
energy_backend: rapl
random_seed: 42
task_limit: 20
task_shuffle: true
api_key: ollama
api_base: http://ollama-service:11434/v1
tools:
  - wikipedia_search
  - wikipedia_lookup
  - python_calculator
benchmark_options: {}
```

Current Nautilus configs:

| Config file | Model | Framework |
|---|---|---|
| `nautilus_qwen25_3b_langchain.yaml` | qwen2.5:3b | langchain |
| `nautilus_qwen25_3b_autogen.yaml` | qwen2.5:3b | autogen |
| `nautilus_qwen25_3b_crewai.yaml` | qwen2.5:3b | crewai |
| `nautilus_qwen25_7b_langchain.yaml` | qwen2.5:7b | langchain |
| `nautilus_llama32_3b_langchain.yaml` | llama3.2:3b | langchain |
| `nautilus_llama32_3b_autogen.yaml` | llama3.2:3b | autogen |
| `nautilus_llama32_3b_crewai.yaml` | llama3.2:3b | crewai |
| `nautilus_llama31_8b_langchain.yaml` | llama3.1:8b | langchain |

See [nautilus.md](nautilus.md) for the full cluster setup and job submission workflow.

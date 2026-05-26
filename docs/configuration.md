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
| `macos_*` | Used by the stratified campaign runner |
| `thesis_*` | Used by the legacy thesis runner |
| `example_config.yaml` | Annotated reference config |

The stratified campaign uses the `macos_*` configs exclusively. The `thesis_*` configs are kept for backward compatibility with `run_stratified_experiments.py`.

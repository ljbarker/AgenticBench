# Python API Reference

AgenticBench can be used programmatically without the CLI scripts.

---

## Running an experiment

```python
from utils.config import load_config
from benchmarks import get_benchmark_class
from frameworks import get_framework_class
from core.benchmark_runner import BenchmarkRunner
from utils.database import ResultDatabase

# Load config
config = load_config("configs/macos_gptoss_langchain.yaml")
config.framework = "langchain"  # can override any field

# Load benchmark
benchmark = get_benchmark_class("gsm8k")(
    data_path="./data",
    subset="test",
)

# Initialize adapter
adapter = get_framework_class("langchain")()
adapter.initialize_agent(config.to_dict())

# Run
runner = BenchmarkRunner(config)
result = runner.run_benchmark(benchmark, adapter)

# Save
db = ResultDatabase("results/my_results.db")
db.save_result(result)

print(f"Accuracy: {result.metrics.avg_score:.3f}")
print(f"Energy:   {result.metrics.total_energy_j:.1f} J")
```

---

## Querying results

```python
from utils.database import ResultDatabase

db = ResultDatabase("results/experiments_stratified.db")

# All experiment summaries
summaries = db.get_experiment_summaries()
for s in summaries:
    print(f"{s['model_name']:15s} {s['framework']:10s} {s['benchmark']:12s} "
          f"score={s['avg_score']:.3f} energy={s['total_energy_j']:.0f}J")

# Detailed view of one experiment
detail = db.get_experiment_detail("gsm8k_langchain_gpt-oss_20260519_150000")
print(detail["metrics"])
for task in detail["tasks"]:
    print(f"  {task['task_id']}: score={task['score']} lat={task['latency']:.1f}s")
```

---

## Key classes

### `BenchmarkConfig`

```python
@dataclass
class BenchmarkConfig:
    framework: str
    model: str
    temperature: float = 0.7
    max_iterations: int = 10
    max_tokens: int = 4096
    timeout: int = 300
    num_trials: int = 3
    energy_backend: str = "rapl"
    agent_pattern: str = "default"
    api_key: Optional[str] = None
    api_base: Optional[str] = None
    tools: List[str] = field(default_factory=list)
    random_seed: int = 42
    task_limit: Optional[int] = None
    task_shuffle: bool = False
    benchmark_options: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]: ...
```

### `BenchmarkTask`

```python
@dataclass
class BenchmarkTask:
    id: str
    prompt: str
    ground_truth: Any
    context: Optional[List[Any]] = None
    tools: List[str] = field(default_factory=list)
    difficulty: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
```

### `TaskResult`

```python
@dataclass
class TaskResult:
    task_id: str
    output: str           # raw model output
    success: bool         # score >= success_threshold
    score: float          # 0.0–1.0
    num_turns: int        # number of LLM messages
    trace: List[Dict]     # tool call trace
    latency: float        # wall-clock seconds
    tokens: int           # estimated token count
    tool_calls: int       # number of tool invocations
    normalized_prediction: Optional[Any]  # extracted answer
    error: Optional[str]  # error message if task failed
    metadata: Dict[str, Any]
```

### `BenchmarkMetrics`

```python
@dataclass
class BenchmarkMetrics:
    accuracy: float               # same as avg_score
    avg_score: float              # mean score across tasks
    score_std: float              # standard deviation of scores
    success_rate: float           # fraction of tasks with score >= threshold
    avg_latency: float            # mean task latency in seconds
    latency_std: float
    total_tokens: int
    avg_tokens_per_task: float
    num_tool_calls: int
    avg_tool_calls_per_task: float
    total_energy_j: float         # total energy for the trial/experiment
    energy_std_j: float           # std across trials (0 for single trial)
    energy_per_task: float        # joules per task
    avg_power_w: float            # average power in watts
    energy_per_token: float       # joules per token
    performance_energy_ratio: float  # avg_score / total_energy_j
    completed_tasks: int
    estimated_energy: bool
```

### `EnergyMetrics`

```python
@dataclass
class EnergyMetrics:
    total_energy_j: float
    avg_power_w: float
    peak_power_w: float
    cpu_energy_j: float
    gpu_energy_j: float
    memory_energy_j: float
    backend: str = "unknown"
    is_estimated: bool = False
```

### `SystemInfo`

```python
@dataclass
class SystemInfo:
    os_name: str           # "Darwin", "Windows", "Linux"
    os_version: str        # e.g. "Windows 11"
    cpu_model: str
    cpu_physical_cores: int
    cpu_logical_cores: int
    ram_gb: float
    gpu_model: str         # e.g. "NVIDIA RTX 2060"
    gpu_vram_gb: float
    python_version: str
    ollama_version: str    # "" if not running
    energy_backend_used: str
    energy_is_estimated: bool
```

---

## `ResultDatabase` methods

```python
class ResultDatabase:
    def __init__(self, db_path: str = "results/experiments.db"): ...

    def save_result(self, result: BenchmarkResult) -> None:
        """Save a complete experiment result. Uses INSERT OR REPLACE."""

    def get_experiment_summaries(self) -> List[Dict[str, object]]:
        """Return summary rows for all experiments, newest first."""

    def get_experiment_detail(self, experiment_id: str) -> Dict[str, object]:
        """Return full detail for one experiment including all task results."""

    def close(self) -> None:
        """No-op; connections are opened per-operation."""
```

---

## `BaseBenchmark` methods

```python
class BaseBenchmark:
    def get_tasks(self) -> List[BenchmarkTask]: ...
    def select_tasks(
        self,
        limit: Optional[int] = None,
        shuffle: bool = False,
        seed: Optional[int] = None,
    ) -> List[BenchmarkTask]: ...
    def evaluate_task(self, prediction: str, task: BenchmarkTask) -> Dict[str, Any]: ...
    def metadata(self) -> Dict[str, Any]: ...
```

---

## Entry points

The package registers two CLI entry points:

```bash
agenticbench-run    # equivalent to python scripts/run_experiments.py
agenticbench-analyze  # equivalent to python scripts/analyze_results.py
```

These are available after `pip install -e .`.

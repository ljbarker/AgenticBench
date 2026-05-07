"""Data models for AgenticBench."""
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional


@dataclass
class EnergyMetrics:
    """Energy measurement data."""

    total_energy_j: float
    avg_power_w: float
    peak_power_w: float
    cpu_energy_j: float
    gpu_energy_j: float
    memory_energy_j: float
    backend: str = "unknown"
    is_estimated: bool = False


@dataclass
class TaskResult:
    """Result from a single task execution."""

    task_id: str
    output: str
    success: bool
    score: float
    num_turns: int
    trace: List[Dict[str, Any]]
    latency: float = 0.0
    tokens: int = 0
    tool_calls: int = 0
    normalized_prediction: Optional[Any] = None
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class BenchmarkTask:
    """Single benchmark task."""

    id: str
    prompt: str
    ground_truth: Any
    context: Optional[List[Any]] = None
    tools: List[str] = field(default_factory=list)
    difficulty: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class BenchmarkMetrics:
    """Aggregated benchmark metrics."""

    accuracy: float
    avg_score: float
    score_std: float
    success_rate: float
    avg_latency: float
    latency_std: float
    total_tokens: int
    avg_tokens_per_task: float
    num_tool_calls: int
    avg_tool_calls_per_task: float
    total_energy_j: float
    energy_std_j: float
    energy_per_task: float
    avg_power_w: float
    energy_per_token: float
    performance_energy_ratio: float
    completed_tasks: int
    estimated_energy: bool = False


@dataclass
class TrialResult:
    """A single benchmark trial."""

    trial_index: int
    started_at: datetime
    duration: float
    energy: EnergyMetrics
    task_results: List[TaskResult]
    metrics: BenchmarkMetrics


@dataclass
class BenchmarkResult:
    """Complete benchmark execution result."""

    experiment_id: str
    timestamp: datetime
    framework: str
    agent_pattern: str
    model_name: str
    benchmark_name: str
    config: Dict[str, Any]
    metrics: BenchmarkMetrics
    trial_results: List[TrialResult] = field(default_factory=list)
    benchmark_metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class BenchmarkConfig:
    """Configuration for benchmark execution."""

    framework: str
    model: str
    temperature: float = 0.7
    max_iterations: int = 10
    timeout: int = 300
    num_trials: int = 3
    energy_backend: str = "rapl"
    agent_pattern: str = "default"
    api_key: Optional[str] = None
    api_base: Optional[str] = None  # OpenAI-compatible base URL (e.g. http://localhost:11434/v1)
    tools: List[str] = field(default_factory=list)
    random_seed: int = 42
    task_limit: Optional[int] = None
    task_shuffle: bool = False
    benchmark_options: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Return a serializable dictionary representation."""
        return asdict(self)

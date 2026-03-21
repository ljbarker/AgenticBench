"""Data models for AgenticBench"""
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional
from datetime import datetime

@dataclass
class EnergyMetrics:
    """Energy measurement data"""
    total_energy_j: float
    avg_power_w: float
    peak_power_w: float
    cpu_energy_j: float
    gpu_energy_j: float
    memory_energy_j: float

@dataclass
class TaskResult:
    """Result from a single task execution"""
    output: str
    success: bool
    num_turns: int
    trace: List[Dict]
    latency: float = 0.0
    tokens: int = 0
    tool_calls: int = 0

@dataclass
class BenchmarkTask:
    """Single benchmark task"""
    id: str
    prompt: str
    ground_truth: Any
    context: Optional[List] = None
    tools: List[str] = field(default_factory=list)
    difficulty: Optional[str] = None

@dataclass
class BenchmarkMetrics:
    """Aggregated benchmark metrics"""
    accuracy: float
    avg_latency: float
    total_tokens: int
    num_tool_calls: int
    total_energy_j: float
    energy_per_task: float
    avg_power_w: float
    energy_per_token: float
    performance_energy_ratio: float

@dataclass
class BenchmarkResult:
    """Complete benchmark execution result"""
    experiment_id: str
    timestamp: datetime
    framework: str
    agent_pattern: str
    model_name: str
    benchmark_name: str
    config: Dict[str, Any]
    task_results: List[TaskResult]
    metrics: BenchmarkMetrics
    trial_data: List[Dict] = field(default_factory=list)

@dataclass
class BenchmarkConfig:
    """Configuration for benchmark execution"""
    framework: str
    model: str
    temperature: float = 0.7
    max_iterations: int = 10
    timeout: int = 300
    num_trials: int = 3
    energy_backend: str = 'rapl'
    api_key: Optional[str] = None
    tools: List[str] = field(default_factory=list)

# AgenticBench: Comprehensive Testing Framework

# Implementation Plan and Code Design

**Author:** Logan Barker  
**Advisor:** Dr. Franz Kurfess  
**Department:** Computer Science, Cal Poly San Luis Obispo  
**Last Updated:** January 2026

---

## Executive Summary

This document outlines a comprehensive, low-level implementation plan for AgenticBench, a unified testing framework for evaluating performance and energy consumption of modern agentic AI systems. The framework will integrate with Perun for energy measurement, support popular frameworks (AutoGen, LangChain), and provide modular benchmark suites aligned with the Agentic Benchmark Checklist (ABC) principles.

**Key Objectives:**

- Build production-ready testing infrastructure with energy profiling
- Empirically analyze performance-energy trade-offs
- Identify energy-efficient design patterns
- Create validated educational materials

---

## 1. System Architecture

### 1.1 High-Level Components

```
AgenticBench/
├── core/                    # Core framework logic
│   ├── benchmark_runner.py  # Orchestrates test execution
│   ├── energy_profiler.py   # Perun integration wrapper
│   ├── metrics_collector.py # Performance + energy metrics
│   └── result_analyzer.py   # Statistical analysis
├── frameworks/              # Agent framework adapters
│   ├── autogen_adapter.py
│   ├── langchain_adapter.py
│   └── base_adapter.py      # Abstract interface
├── benchmarks/              # Benchmark suite modules
│   ├── hotpotqa/
│   ├── webshop/
│   ├── math/
│   ├── humaneval/
│   └── base_benchmark.py
├── utils/                   # Utility functions
│   ├── logging.py
│   ├── config.py
│   └── validation.py
├── analysis/                # Post-processing tools
│   ├── visualization.py
│   ├── statistical_tests.py
│   └── report_generator.py
└── tests/                   # Unit + integration tests
```

### 1.2 Data Flow Architecture

1. **Benchmark Loading**: Load task definitions from benchmark modules
2. **Agent Initialization**: Configure agent via framework adapter
3. **Energy Monitoring Start**: Initialize Perun profiling
4. **Task Execution**: Run agent on benchmark tasks
5. **Metrics Collection**: Capture performance + energy data
6. **Result Storage**: Save to structured database (SQLite/PostgreSQL)
7. **Analysis & Reporting**: Generate visualizations and insights

---

## 2. Core Framework Design

### 2.1 Benchmark Runner (`core/benchmark_runner.py`)

**Purpose**: Orchestrate test execution across multiple benchmarks and agents.

**Key Classes:**

```python
class BenchmarkRunner:
    """
    Main orchestrator for running benchmarks with energy profiling.
    """
    def __init__(self, config: BenchmarkConfig):
        self.config = config
        self.energy_profiler = EnergyProfiler()
        self.metrics_collector = MetricsCollector()
        
    def run_benchmark(
        self, 
        benchmark: BaseBenchmark,
        agent_adapter: BaseAdapter,
        num_trials: int = 3
    ) -> BenchmarkResult:
        """
        Execute benchmark with energy profiling.
        
        Args:
            benchmark: Benchmark instance
            agent_adapter: Framework adapter
            num_trials: Number of repetitions for statistical significance
            
        Returns:
            BenchmarkResult with performance + energy metrics
        """
        results = []
        for trial in range(num_trials):
            # Start energy monitoring
            self.energy_profiler.start()
            
            # Execute benchmark
            start_time = time.time()
            task_results = []
            
            for task in benchmark.get_tasks():
                task_result = agent_adapter.execute_task(task)
                task_results.append(task_result)
            
            end_time = time.time()
            
            # Stop energy monitoring
            energy_data = self.energy_profiler.stop()
            
            # Collect metrics
            trial_result = {
                'trial': trial,
                'duration': end_time - start_time,
                'energy': energy_data,
                'task_results': task_results
            }
            results.append(trial_result)
        
        return self._aggregate_results(results)
```

**Implementation Notes:**

- Use context managers for energy profiling to ensure cleanup
- Implement timeout mechanisms for hanging tasks
- Log all intermediate results for debugging
- Support parallel execution for embarrassingly parallel benchmarks

### 2.2 Energy Profiler (`core/energy_profiler.py`)

**Purpose**: Integrate Perun for hardware-agnostic energy measurement.

**Key Classes:**

```python
class EnergyProfiler:
    """
    Wrapper around Perun for energy measurement.
    Leverages: https://github.com/Helmholtz-AI-Energy/perun
    """
    def __init__(self, backend='rapl'):
        """
        Initialize energy profiler.
        
        Args:
            backend: Energy measurement backend
                     ('rapl' for Intel CPUs, 'nvidia-smi' for GPUs)
        """
        self.backend = backend
        self._validate_backend()
        
    def start(self):
        """Start energy monitoring."""
        # Integration with Perun's monitoring API
        import perun
        self.monitor = perun.monitor()
        self.monitor.start()
        
    def stop(self) -> EnergyMetrics:
        """Stop monitoring and return energy data."""
        raw_data = self.monitor.stop()
        return self._parse_energy_data(raw_data)
        
    def _parse_energy_data(self, raw_data) -> EnergyMetrics:
        """
        Parse Perun output into structured metrics.
        
        Returns:
            EnergyMetrics(
                total_energy_j: float,  # Joules
                avg_power_w: float,     # Watts
                peak_power_w: float,
                cpu_energy_j: float,
                gpu_energy_j: float,
                memory_energy_j: float
            )
        """
        # Parse Perun's JSON/CSV output
        pass
```

**Perun Integration Strategy:**

- Use Perun's `@perun.monitor` decorator for function-level profiling
- Configure RAPL (Running Average Power Limit) for CPU energy on Intel
- Use NVIDIA Management Library (NVML) for GPU energy on NVIDIA GPUs
- Fall back to model-based estimation if hardware counters unavailable

**Reference Implementation:**

- Study existing Perun examples: <https://github.com/Helmholtz-AI-Energy/perun/tree/main/examples>
- Adapt measurement modes: `function`, `session`, or `node` level

### 2.3 Framework Adapters

**Purpose**: Provide unified interface for different agentic frameworks.

**Base Adapter Interface (`frameworks/base_adapter.py`):**

```python
from abc import ABC, abstractmethod
from typing import Dict, Any, List

class BaseAdapter(ABC):
    """Abstract base class for agent framework adapters."""
    
    @abstractmethod
    def initialize_agent(self, config: Dict[str, Any]) -> None:
        """Initialize the agent with given configuration."""
        pass
    
    @abstractmethod
    def execute_task(self, task: BenchmarkTask) -> TaskResult:
        """Execute a single benchmark task."""
        pass
    
    @abstractmethod
    def get_trace(self) -> List[Dict]:
        """Return execution trace for analysis."""
        pass
    
    @abstractmethod
    def reset(self) -> None:
        """Reset agent state between tasks."""
        pass
```

**AutoGen Adapter (`frameworks/autogen_adapter.py`):**

```python
import autogen
from autogen import AssistantAgent, UserProxyAgent

class AutoGenAdapter(BaseAdapter):
    """Adapter for Microsoft AutoGen framework."""
    
    def initialize_agent(self, config: Dict[str, Any]):
        llm_config = {
            "model": config.get("model", "gpt-4"),
            "api_key": config["api_key"],
            "temperature": config.get("temperature", 0.7)
        }
        
        self.assistant = AssistantAgent(
            name="assistant",
            llm_config=llm_config
        )
        
        self.user_proxy = UserProxyAgent(
            name="user_proxy",
            human_input_mode="NEVER",
            code_execution_config={"use_docker": False}
        )
        
    def execute_task(self, task: BenchmarkTask) -> TaskResult:
        # Execute task using AutoGen's chat interface
        self.user_proxy.initiate_chat(
            self.assistant,
            message=task.prompt
        )
        
        # Extract results from conversation
        messages = self.user_proxy.chat_messages[self.assistant]
        final_response = messages[-1]["content"]
        
        return TaskResult(
            output=final_response,
            success=task.evaluate(final_response),
            num_turns=len(messages),
            trace=messages
        )
```

**LangChain Adapter (`frameworks/langchain_adapter.py`):**

```python
from langchain.agents import AgentExecutor, create_react_agent
from langchain.tools import Tool
from langchain_openai import ChatOpenAI

class LangChainAdapter(BaseAdapter):
    """Adapter for LangChain framework."""
    
    def initialize_agent(self, config: Dict[str, Any]):
        llm = ChatOpenAI(
            model=config.get("model", "gpt-4"),
            temperature=config.get("temperature", 0.7)
        )
        
        # Configure tools based on benchmark requirements
        tools = self._load_tools(config.get("tools", []))
        
        self.agent = create_react_agent(llm, tools)
        self.executor = AgentExecutor(
            agent=self.agent,
            tools=tools,
            verbose=True,
            max_iterations=config.get("max_iterations", 10)
        )
        
    def execute_task(self, task: BenchmarkTask) -> TaskResult:
        result = self.executor.invoke({"input": task.prompt})
        
        return TaskResult(
            output=result["output"],
            success=task.evaluate(result["output"]),
            num_turns=len(result.get("intermediate_steps", [])),
            trace=result.get("intermediate_steps", [])
        )
```

---

## 3. Benchmark Suite Implementation

### 3.1 Base Benchmark Class

```python
class BaseBenchmark(ABC):
    """Abstract base class for all benchmarks."""
    
    def __init__(self, data_path: str, subset: str = "test"):
        self.data_path = data_path
        self.subset = subset
        self.tasks = self._load_tasks()
        
    @abstractmethod
    def _load_tasks(self) -> List[BenchmarkTask]:
        """Load benchmark tasks from data files."""
        pass
    
    @abstractmethod
    def evaluate(self, prediction: str, ground_truth: Any) -> float:
        """Evaluate prediction against ground truth."""
        pass
    
    def get_tasks(self) -> List[BenchmarkTask]:
        return self.tasks
```

### 3.2 HotpotQA Implementation

**Based on:** arXiv:2509.19185 (An Empirical Study of Testing Practices)

```python
class HotpotQABenchmark(BaseBenchmark):
    """Multi-hop question answering benchmark."""
    
    def _load_tasks(self) -> List[BenchmarkTask]:
        # Load from HotpotQA dataset
        with open(f"{self.data_path}/hotpotqa_{self.subset}.json") as f:
            data = json.load(f)
        
        tasks = []
        for item in data:
            task = BenchmarkTask(
                id=item["_id"],
                prompt=self._format_prompt(item["question"]),
                ground_truth=item["answer"],
                context=item.get("supporting_facts", []),
                tools=["wikipedia_search", "wikipedia_lookup"]
            )
            tasks.append(task)
        
        return tasks
    
    def _format_prompt(self, question: str) -> str:
        return f"""Answer the following multi-hop question using Wikipedia search.
        
Question: {question}
        
You have access to:
- wikipedia_search(query): Search Wikipedia
- wikipedia_lookup(term): Look up specific term in current page
        
Provide your final answer after [ANSWER] tag."""
    
    def evaluate(self, prediction: str, ground_truth: str) -> float:
        # Extract answer after [ANSWER] tag
        import re
        match = re.search(r'\[ANSWER\]\s*(.+)', prediction)
        if not match:
            return 0.0
        
        pred_answer = match.group(1).strip().lower()
        true_answer = ground_truth.strip().lower()
        
        # Use F1 score for partial credit
        return self._compute_f1(pred_answer, true_answer)
```

### 3.3 WebShop Implementation

```python
class WebShopBenchmark(BaseBenchmark):
    """Interactive web shopping benchmark."""
    
    def _load_tasks(self) -> List[BenchmarkTask]:
        # Load WebShop environment and tasks
        tasks = []
        # Implementation details for web navigation
        return tasks
    
    def evaluate(self, prediction: str, ground_truth: Dict) -> float:
        # Check if selected product matches criteria
        # Evaluate based on: price, features, ratings
        pass
```

### 3.4 MATH Benchmark Implementation

```python
class MATHBenchmark(BaseBenchmark):
    """Mathematical reasoning benchmark."""
    
    def _load_tasks(self) -> List[BenchmarkTask]:
        # Load MATH dataset problems
        tasks = []
        with open(f"{self.data_path}/math_{self.subset}.jsonl") as f:
            for line in f:
                item = json.loads(line)
                task = BenchmarkTask(
                    id=item["id"],
                    prompt=item["problem"],
                    ground_truth=item["solution"],
                    difficulty=item.get("level"),
                    tools=["wolfram_alpha", "python_calculator"]
                )
                tasks.append(task)
        return tasks
```

### 3.5 HumanEval Implementation

```python
class HumanEvalBenchmark(BaseBenchmark):
    """Code generation benchmark."""
    
    def _load_tasks(self) -> List[BenchmarkTask]:
        # Load HumanEval coding problems
        tasks = []
        # Each task includes: function signature, docstring, test cases
        return tasks
    
    def evaluate(self, prediction: str, ground_truth: Dict) -> float:
        # Execute generated code against test cases
        # Return pass@k metric
        pass
```

---

## 4. Metrics Collection & Analysis

### 4.1 Metrics Collector

```python
class MetricsCollector:
    """Collect comprehensive performance and energy metrics."""
    
    def collect_metrics(
        self,
        task_results: List[TaskResult],
        energy_data: EnergyMetrics,
        duration: float
    ) -> BenchmarkMetrics:
        
        return BenchmarkMetrics(
            # Performance metrics
            accuracy=self._compute_accuracy(task_results),
            avg_latency=duration / len(task_results),
            total_tokens=self._count_tokens(task_results),
            num_tool_calls=self._count_tool_calls(task_results),
            
            # Energy metrics
            total_energy_j=energy_data.total_energy_j,
            energy_per_task=energy_data.total_energy_j / len(task_results),
            avg_power_w=energy_data.avg_power_w,
            
            # Efficiency metrics
            energy_per_token=energy_data.total_energy_j / self._count_tokens(task_results),
            performance_energy_ratio=self._compute_accuracy(task_results) / energy_data.total_energy_j
        )
```

### 4.2 Statistical Analysis

**Key analyses from infrastructure paper (arXiv:2506.04301):**

```python
class StatisticalAnalyzer:
    """Perform statistical analysis on benchmark results."""
    
    def analyze_tradeoffs(self, results: List[BenchmarkMetrics]):
        """
        Analyze performance-energy trade-offs.
        
        Implements findings from "The Cost of Dynamic Reasoning":
        - Diminishing returns analysis
        - Pareto frontier identification
        - Cost-efficiency ratios
        """
        # Compute accuracy vs. latency curves
        # Compute accuracy vs. energy curves
        # Identify Pareto-optimal configurations
        pass
    
    def test_significance(self, baseline: BenchmarkMetrics, 
                         treatment: BenchmarkMetrics) -> Dict:
        """Perform statistical significance tests."""
        # Use t-tests for comparing means
        # Use Mann-Whitney U for non-parametric comparison
        pass
```

---

## 5. Integration with Existing Research

### 5.1 Leveraging Existing Codebases

**From SAILResearch/replication-25-agent-testing:**

- Reuse test application repository list (CSV with 225+ repos)
- Adapt testing patterns identified in empirical study
- Reference test categorization framework

**From invariantlabs-ai/testing:**

- Integrate Trace API for agent execution tracking
- Use assertion library for validation
- Adopt localized error reporting patterns

**From uiuc-kang-lab/agentic-benchmarks:**

- Implement ABC (Agentic Benchmark Checklist) validation
- Apply outcome validity checks
- Use task validity assessment framework
- Reference fixes for benchmark issues (Tau-Bench, Kernel-Bench)

### 5.2 Code Reuse Strategy

```python
# Example: Integrating Invariant testing assertions
from invariant_testing.testing import Trace, assert_equals
import invariant_testing.testing.functional as F

class AgenticBenchValidator:
    """Validate agent behavior using Invariant testing patterns."""
    
    def validate_trace(self, agent_trace: List[Dict]):
        trace = Trace(trace=agent_trace)
        
        with trace.as_context():
            # Validate agent followed expected workflow
            actions = trace.messages().extract("actions")
            
            # Check for hallucinations
            assert_equals(
                0,
                F.len(actions.filter(lambda a: a.is_hallucination())),
                "Agent should not hallucinate actions"
            )
```

---

## 6. Data Storage & Analysis Pipeline

### 6.1 Database Schema

```sql
-- Experiments table
CREATE TABLE experiments (
    id INTEGER PRIMARY KEY,
    timestamp DATETIME,
    framework TEXT,  -- 'autogen', 'langchain'
    agent_pattern TEXT,  -- 'react', 'reflexion', 'lats'
    model_name TEXT,
    benchmark TEXT,
    config JSON  -- Full configuration
);

-- Results table
CREATE TABLE results (
    id INTEGER PRIMARY KEY,
    experiment_id INTEGER,
    task_id TEXT,
    accuracy REAL,
    latency REAL,
    total_energy_j REAL,
    cpu_energy_j REAL,
    gpu_energy_j REAL,
    avg_power_w REAL,
    total_tokens INTEGER,
    num_tool_calls INTEGER,
    num_turns INTEGER,
    trace JSON,
    FOREIGN KEY (experiment_id) REFERENCES experiments(id)
);

-- Aggregated metrics table
CREATE TABLE benchmark_metrics (
    id INTEGER PRIMARY KEY,
    experiment_id INTEGER,
    avg_accuracy REAL,
    avg_latency REAL,
    avg_energy_j REAL,
    total_energy_j REAL,
    accuracy_per_joule REAL,
    FOREIGN KEY (experiment_id) REFERENCES experiments(id)
);
```

### 6.2 Visualization Pipeline

```python
class Visualizer:
    """Generate publication-quality visualizations."""
    
    def plot_pareto_frontier(
        self,
        results: List[BenchmarkMetrics],
        x_metric: str = 'energy',
        y_metric: str = 'accuracy'
    ):
        """
        Generate Pareto frontier plot.
        
        Replicates Figure 18 from arXiv:2506.04301
        """
        import matplotlib.pyplot as plt
        
        # Extract metrics
        x_values = [getattr(r, x_metric) for r in results]
        y_values = [getattr(r, y_metric) for r in results]
        
        # Identify Pareto frontier
        pareto_points = self._compute_pareto_frontier(x_values, y_values)
        
        # Plot
        plt.figure(figsize=(10, 6))
        plt.scatter(x_values, y_values, alpha=0.6)
        plt.plot(*zip(*pareto_points), 'r--', linewidth=2, label='Pareto Frontier')
        plt.xlabel(f'{x_metric.replace("_", " ").title()}')
        plt.ylabel(f'{y_metric.replace("_", " ").title()}')
        plt.title('Performance-Energy Trade-off')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig('pareto_frontier.pdf', bbox_inches='tight')
    
    def plot_scaling_behavior(
        self,
        results: Dict[int, BenchmarkMetrics],  # keyed by max_iterations
    ):
        """
        Plot accuracy and latency vs. iteration budget.
        
        Replicates Figure 19 from arXiv:2506.04301
        """
        # Implementation for scaling behavior analysis
        pass
```

---

## 7. Testing & Validation Strategy

### 7.1 Unit Tests

```python
# tests/test_energy_profiler.py
import pytest
from core.energy_profiler import EnergyProfiler

def test_energy_profiler_initialization():
    profiler = EnergyProfiler(backend='rapl')
    assert profiler.backend == 'rapl'

def test_energy_measurement():
    profiler = EnergyProfiler()
    profiler.start()
    
    # Simulate workload
    import time
    time.sleep(1)
    
    metrics = profiler.stop()
    assert metrics.total_energy_j > 0
    assert metrics.avg_power_w > 0

# tests/test_benchmark_runner.py
def test_benchmark_execution():
    runner = BenchmarkRunner(config)
    benchmark = HotpotQABenchmark(data_path='./data')
    adapter = AutoGenAdapter()
    
    results = runner.run_benchmark(benchmark, adapter, num_trials=1)
    assert len(results.task_results) > 0
```

### 7.2 Integration Tests

```python
# tests/integration/test_end_to_end.py
def test_full_pipeline():
    """Test complete pipeline from benchmark loading to result analysis."""
    # Load benchmark
    benchmark = HotpotQABenchmark('./data', subset='dev')
    
    # Initialize agent
    adapter = AutoGenAdapter()
    adapter.initialize_agent(config)
    
    # Run with energy profiling
    runner = BenchmarkRunner(config)
    results = runner.run_benchmark(benchmark, adapter)
    
    # Verify results structure
    assert results.avg_accuracy >= 0 and results.avg_accuracy <= 1
    assert results.total_energy_j > 0
    assert results.accuracy_per_joule > 0
```

### 7.3 Validation Against Published Results

**Validation Strategy:**

1. Reproduce baseline results from ABC paper (arXiv:2507.02825)
2. Verify HotpotQA accuracy matches published benchmarks
3. Compare energy measurements with prior LLM energy studies
4. Validate against findings from infrastructure cost paper

---

## 8. Technical Infrastructure Requirements

### 8.1 Hardware Requirements

**Development & Testing:**

- CPU: Intel Xeon or AMD EPYC with RAPL support
- GPU: NVIDIA A100 40GB (for 8B models) or 8× A100 (for 70B models)
- RAM: 128GB minimum
- Storage: 1TB NVMe SSD for datasets and results

**Energy Measurement:**

- Intel RAPL (Running Average Power Limit) for CPU
- NVIDIA Management Library (NVML) for GPU
- Perun profiler installed with appropriate permissions

### 8.2 Software Dependencies

```python
# requirements.txt
# Core framework
python>=3.10
perun>=0.6.0
pydantic>=2.0.0
sqlalchemy>=2.0.0

# Agent frameworks
autogen>=0.2.0
langchain>=0.1.0
langchain-openai>=0.0.5

# LLM backends
transformers>=4.35.0
torch>=2.1.0
vllm>=0.2.0  # For efficient inference

# Benchmarks
datasets>=2.14.0
numpy>=1.24.0
pandas>=2.0.0

# Analysis
matplotlib>=3.7.0
seaborn>=0.12.0
scipy>=1.11.0
scikit-learn>=1.3.0

# Testing
pytest>=7.4.0
pytest-cov>=4.1.0
```

### 8.3 Repository Structure

```
agenticbench/
├── README.md
├── LICENSE
├── setup.py
├── requirements.txt
├── .gitignore
├── pyproject.toml
├── src/
│   ├── agenticbench/
│   │   ├── __init__.py
│   │   ├── core/
│   │   ├── frameworks/
│   │   ├── benchmarks/
│   │   ├── utils/
│   │   └── analysis/
├── tests/
│   ├── unit/
│   ├── integration/
│   └── fixtures/
├── data/
│   ├── hotpotqa/
│   ├── webshop/
│   ├── math/
│   └── humaneval/
├── configs/
│   ├── autogen_react.yaml
│   ├── langchain_reflexion.yaml
│   └── experiment_config.yaml
├── results/
│   ├── experiments.db
│   ├── plots/
│   └── reports/
├── docs/
│   ├── user_guide.md
│   ├── api_reference.md
│   └── examples/
└── scripts/
    ├── run_experiments.py
    ├── analyze_results.py
    └── generate_report.py
```

---

"""Benchmark execution orchestrator"""
import time
import logging
from typing import List
from datetime import datetime
from .models import BenchmarkConfig, BenchmarkResult, TaskResult
from .energy_profiler import EnergyProfiler
from .metrics_collector import MetricsCollector

logger = logging.getLogger(__name__)

class BenchmarkRunner:
    """Main orchestrator for running benchmarks with energy profiling"""
    
    def __init__(self, config: BenchmarkConfig):
        self.config = config
        self.energy_profiler = EnergyProfiler(backend=config.energy_backend)
        self.metrics_collector = MetricsCollector()
    
    def run_benchmark(self, benchmark, agent_adapter, num_trials: int = None) -> BenchmarkResult:
        """Execute benchmark with energy profiling"""
        num_trials = num_trials or self.config.num_trials
        results = []
        
        for trial in range(num_trials):
            logger.info(f"Starting trial {trial + 1}/{num_trials}")
            trial_result = self._run_single_trial(benchmark, agent_adapter, trial)
            results.append(trial_result)
        
        return self._aggregate_results(benchmark, agent_adapter, results)
    
    def _run_single_trial(self, benchmark, agent_adapter, trial: int) -> dict:
        """Execute a single trial"""
        self.energy_profiler.start()
        start_time = time.time()
        
        task_results = []
        for task in benchmark.get_tasks():
            try:
                task_result = agent_adapter.execute_task(task)
                task_results.append(task_result)
            except Exception as e:
                logger.error(f"Task {task.id} failed: {e}")
                task_results.append(TaskResult(
                    output="",
                    success=False,
                    num_turns=0,
                    trace=[],
                    latency=0.0
                ))
        
        end_time = time.time()
        energy_data = self.energy_profiler.stop()
        
        return {
            'trial': trial,
            'duration': end_time - start_time,
            'energy': energy_data,
            'task_results': task_results
        }
    
    def _aggregate_results(self, benchmark, agent_adapter, results: List[dict]) -> BenchmarkResult:
        """Aggregate results from multiple trials"""
        # Use results from first trial for simplicity
        trial_data = results[0]
        
        metrics = self.metrics_collector.collect_metrics(
            trial_data['task_results'],
            trial_data['energy'],
            trial_data['duration']
        )
        
        return BenchmarkResult(
            experiment_id=f"{benchmark.__class__.__name__}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            timestamp=datetime.now(),
            framework=self.config.framework,
            agent_pattern="default",
            model_name=self.config.model,
            benchmark_name=benchmark.__class__.__name__,
            config=self.config.__dict__,
            task_results=trial_data['task_results'],
            metrics=metrics,
            trial_data=results
        )

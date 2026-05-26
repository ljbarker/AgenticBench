"""Benchmark execution orchestrator."""
from __future__ import annotations

import logging
import time
from dataclasses import replace
from datetime import datetime
from typing import List

from .energy_profiler import EnergyProfiler
from .metrics_collector import MetricsCollector
from .models import BenchmarkConfig, BenchmarkResult, TaskResult, TrialResult

logger = logging.getLogger(__name__)


class BenchmarkRunner:
    """Main orchestrator for running benchmarks with energy profiling."""

    def __init__(self, config: BenchmarkConfig):
        self.config = config
        self.energy_profiler = EnergyProfiler(backend=config.energy_backend)
        self.metrics_collector = MetricsCollector()

    def run_benchmark(self, benchmark, agent_adapter, num_trials: int | None = None) -> BenchmarkResult:
        """Execute benchmark with energy profiling and task-level evaluation."""
        num_trials = num_trials or self.config.num_trials
        selected_tasks = benchmark.select_tasks(
            limit=self.config.task_limit,
            shuffle=self.config.task_shuffle,
            seed=self.config.random_seed,
        )
        logger.info("Selected %s tasks for benchmark '%s'", len(selected_tasks), benchmark.benchmark_name)

        experiment_id = (
            f"{benchmark.benchmark_name}_{self.config.framework}_{self.config.model.replace('/', '_')}"
            f"_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        )

        trial_results: List[TrialResult] = []
        for trial_index in range(num_trials):
            logger.info("Starting trial %s/%s", trial_index + 1, num_trials)
            # Re-initialize the adapter before each trial so that teardown()
            # at the end of the previous trial does not leave it in a broken
            # state for subsequent trials.
            if trial_index > 0:
                agent_adapter.initialize_agent(self.config.to_dict())
            trial_results.append(self._run_single_trial(benchmark, agent_adapter, selected_tasks, trial_index))

        aggregate_metrics = self.metrics_collector.aggregate_trial_metrics(trial_results)

        # Collect system info once after all trials complete (energy backend
        # state is now known from the profiler).
        system_info = self._collect_system_info(aggregate_metrics.estimated_energy)

        return BenchmarkResult(
            experiment_id=experiment_id,
            timestamp=datetime.now(),
            framework=self.config.framework,
            agent_pattern=self.config.agent_pattern,
            model_name=self.config.model,
            benchmark_name=benchmark.benchmark_name,
            config=self.config.to_dict(),
            metrics=aggregate_metrics,
            trial_results=trial_results,
            benchmark_metadata=benchmark.metadata(),
            system_info=system_info,
        )

    def _collect_system_info(self, energy_is_estimated: bool):
        """Collect system info, failing gracefully if unavailable."""
        try:
            from utils.system_info import collect_system_info
            backend = self.energy_profiler.last_backend_used
            return collect_system_info(
                energy_backend_used=backend,
                energy_is_estimated=energy_is_estimated,
            )
        except Exception as exc:
            logger.warning("System info collection failed: %s", exc)
            return None

    def _run_single_trial(self, benchmark, agent_adapter, tasks, trial_index: int) -> TrialResult:
        started_at = datetime.now()
        start_time = time.time()
        self.energy_profiler.start()

        task_results: List[TaskResult] = []
        for task in tasks:
            agent_adapter.reset()
            task_result = self._execute_task(benchmark, agent_adapter, task)
            task_results.append(task_result)

        duration = time.time() - start_time
        energy_data = self.energy_profiler.stop()
        agent_adapter.teardown()
        metrics = self.metrics_collector.collect_metrics(task_results, energy_data, duration)
        return TrialResult(
            trial_index=trial_index,
            started_at=started_at,
            duration=duration,
            energy=energy_data,
            task_results=task_results,
            metrics=metrics,
        )

    def _execute_task(self, benchmark, agent_adapter, task) -> TaskResult:
        try:
            raw_result = agent_adapter.execute_task(task)
        except Exception as exc:
            logger.exception("Task %s failed during adapter execution", task.id)
            raw_result = TaskResult(
                task_id=task.id,
                output="",
                success=False,
                score=0.0,
                num_turns=0,
                trace=[],
                error=str(exc),
            )

        try:
            evaluation = benchmark.evaluate_task(raw_result.output, task)
        except Exception as exc:
            logger.exception("Benchmark evaluation failed for task %s", task.id)
            evaluation = {
                "score": 0.0,
                "success": False,
                "normalized_prediction": None,
                "metadata": {"evaluation_error": str(exc)},
            }

        merged_metadata = dict(raw_result.metadata)
        merged_metadata.update(evaluation.get("metadata", {}))
        return replace(
            raw_result,
            task_id=task.id,
            success=evaluation["success"],
            score=evaluation["score"],
            normalized_prediction=evaluation.get("normalized_prediction"),
            metadata=merged_metadata,
        )

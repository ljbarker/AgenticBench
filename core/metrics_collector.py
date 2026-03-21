"""Metrics collection and aggregation."""
from __future__ import annotations

from statistics import mean, pstdev
from typing import Iterable, List

from .models import BenchmarkMetrics, EnergyMetrics, TaskResult, TrialResult


class MetricsCollector:
    """Collect comprehensive performance and energy metrics."""

    def collect_metrics(
        self,
        task_results: List[TaskResult],
        energy_data: EnergyMetrics,
        duration: float,
    ) -> BenchmarkMetrics:
        completed_tasks = len(task_results)
        scores = [result.score for result in task_results]
        latencies = [result.latency for result in task_results]
        total_tokens = sum(result.tokens for result in task_results)
        total_tool_calls = sum(result.tool_calls for result in task_results)
        successful = sum(1 for result in task_results if result.success)

        avg_score = mean(scores) if scores else 0.0
        score_std = pstdev(scores) if len(scores) > 1 else 0.0
        avg_latency = mean(latencies) if latencies else (duration / completed_tasks if completed_tasks else 0.0)
        latency_std = pstdev(latencies) if len(latencies) > 1 else 0.0
        energy_per_task = energy_data.total_energy_j / completed_tasks if completed_tasks else 0.0
        energy_per_token = energy_data.total_energy_j / total_tokens if total_tokens else 0.0

        return BenchmarkMetrics(
            accuracy=avg_score,
            avg_score=avg_score,
            score_std=score_std,
            success_rate=successful / completed_tasks if completed_tasks else 0.0,
            avg_latency=avg_latency,
            latency_std=latency_std,
            total_tokens=total_tokens,
            avg_tokens_per_task=total_tokens / completed_tasks if completed_tasks else 0.0,
            num_tool_calls=total_tool_calls,
            avg_tool_calls_per_task=total_tool_calls / completed_tasks if completed_tasks else 0.0,
            total_energy_j=energy_data.total_energy_j,
            energy_std_j=0.0,
            energy_per_task=energy_per_task,
            avg_power_w=energy_data.avg_power_w,
            energy_per_token=energy_per_token,
            performance_energy_ratio=avg_score / energy_data.total_energy_j if energy_data.total_energy_j else 0.0,
            completed_tasks=completed_tasks,
            estimated_energy=energy_data.is_estimated,
        )

    def aggregate_trial_metrics(self, trial_results: Iterable[TrialResult]) -> BenchmarkMetrics:
        trials = list(trial_results)
        if not trials:
            return self.collect_metrics([], EnergyMetrics(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, is_estimated=True), 0.0)

        accuracies = [trial.metrics.avg_score for trial in trials]
        success_rates = [trial.metrics.success_rate for trial in trials]
        latencies = [trial.metrics.avg_latency for trial in trials]
        energies = [trial.metrics.total_energy_j for trial in trials]
        avg_powers = [trial.metrics.avg_power_w for trial in trials]
        token_totals = [trial.metrics.total_tokens for trial in trials]
        tool_calls = [trial.metrics.num_tool_calls for trial in trials]
        completed_tasks = [trial.metrics.completed_tasks for trial in trials]

        avg_accuracy = mean(accuracies)
        avg_total_tokens = mean(token_totals)
        avg_tool_calls = mean(tool_calls)
        avg_completed_tasks = mean(completed_tasks)
        avg_energy = mean(energies)

        return BenchmarkMetrics(
            accuracy=avg_accuracy,
            avg_score=avg_accuracy,
            score_std=pstdev(accuracies) if len(accuracies) > 1 else 0.0,
            success_rate=mean(success_rates),
            avg_latency=mean(latencies),
            latency_std=pstdev(latencies) if len(latencies) > 1 else 0.0,
            total_tokens=int(round(avg_total_tokens)),
            avg_tokens_per_task=(avg_total_tokens / avg_completed_tasks) if avg_completed_tasks else 0.0,
            num_tool_calls=int(round(avg_tool_calls)),
            avg_tool_calls_per_task=(avg_tool_calls / avg_completed_tasks) if avg_completed_tasks else 0.0,
            total_energy_j=avg_energy,
            energy_std_j=pstdev(energies) if len(energies) > 1 else 0.0,
            energy_per_task=(avg_energy / avg_completed_tasks) if avg_completed_tasks else 0.0,
            avg_power_w=mean(avg_powers),
            energy_per_token=(avg_energy / avg_total_tokens) if avg_total_tokens else 0.0,
            performance_energy_ratio=avg_accuracy / avg_energy if avg_energy else 0.0,
            completed_tasks=int(round(avg_completed_tasks)),
            estimated_energy=any(trial.metrics.estimated_energy for trial in trials),
        )

"""Statistical analysis of benchmark results."""
from __future__ import annotations

from statistics import mean, pstdev
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy import stats

from .models import BenchmarkMetrics, BenchmarkResult, TrialResult


class ResultAnalyzer:
    """Perform statistical analysis on benchmark results."""

    def analyze_tradeoffs(self, results: Sequence[BenchmarkMetrics]) -> Dict[str, object]:
        if not results:
            return {
                "pareto_frontier": [],
                "accuracy_energy_correlation": None,
                "accuracy_latency_correlation": None,
                "efficiency_scores": [],
            }

        accuracies = [result.avg_score for result in results]
        energies = [result.total_energy_j for result in results]
        latencies = [result.avg_latency for result in results]

        return {
            "pareto_frontier": self._compute_pareto_frontier(energies, accuracies),
            "accuracy_energy_correlation": self._safe_correlation(accuracies, energies),
            "accuracy_latency_correlation": self._safe_correlation(accuracies, latencies),
            "efficiency_scores": [result.performance_energy_ratio for result in results],
        }

    def compare_results(self, baseline: BenchmarkResult, treatment: BenchmarkResult) -> Dict[str, object]:
        baseline_scores = [trial.metrics.avg_score for trial in baseline.trial_results]
        treatment_scores = [trial.metrics.avg_score for trial in treatment.trial_results]
        baseline_energy = [trial.metrics.total_energy_j for trial in baseline.trial_results]
        treatment_energy = [trial.metrics.total_energy_j for trial in treatment.trial_results]

        return {
            "accuracy_diff": treatment.metrics.avg_score - baseline.metrics.avg_score,
            "energy_diff": treatment.metrics.total_energy_j - baseline.metrics.total_energy_j,
            "latency_diff": treatment.metrics.avg_latency - baseline.metrics.avg_latency,
            "score_t_test_pvalue": self._t_test_pvalue(baseline_scores, treatment_scores),
            "energy_t_test_pvalue": self._t_test_pvalue(baseline_energy, treatment_energy),
        }

    def compute_summary_statistics(self, results: Sequence[BenchmarkResult]) -> Dict[str, Dict[str, float]]:
        if not results:
            return {}

        accuracies = [result.metrics.avg_score for result in results]
        energies = [result.metrics.total_energy_j for result in results]
        latencies = [result.metrics.avg_latency for result in results]

        return {
            "accuracy": self._summary(accuracies),
            "energy": self._summary(energies),
            "latency": self._summary(latencies),
        }

    def _compute_pareto_frontier(self, x_values: Sequence[float], y_values: Sequence[float]) -> List[Tuple[float, float]]:
        points = sorted(zip(x_values, y_values), key=lambda item: item[0])
        frontier: List[Tuple[float, float]] = []
        best_y = float("-inf")
        for x_value, y_value in points:
            if y_value > best_y:
                frontier.append((x_value, y_value))
                best_y = y_value
        return frontier

    def _safe_correlation(self, xs: Sequence[float], ys: Sequence[float]) -> float | None:
        if len(xs) < 2 or len(ys) < 2:
            return None
        if len(set(xs)) == 1 or len(set(ys)) == 1:
            return None
        return float(np.corrcoef(xs, ys)[0, 1])

    def _t_test_pvalue(self, xs: Sequence[float], ys: Sequence[float]) -> float | None:
        if len(xs) < 2 or len(ys) < 2:
            return None
        return float(stats.ttest_ind(xs, ys, equal_var=False).pvalue)

    def _summary(self, values: Sequence[float]) -> Dict[str, float]:
        return {
            "mean": mean(values),
            "std": pstdev(values) if len(values) > 1 else 0.0,
            "min": min(values),
            "max": max(values),
        }

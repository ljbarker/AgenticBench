"""Visualization tools for benchmark results."""
from __future__ import annotations

import matplotlib
matplotlib.use('Agg')

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import seaborn as sns

from core.models import BenchmarkMetrics, BenchmarkResult

_PLOTS_DIR = Path("results") / "plots"


class Visualizer:
    """Generate publication-quality visualizations."""

    def __init__(self, style: str = "seaborn-v0_8"):
        # "seaborn-v0_8" was introduced in matplotlib 3.6; fall back gracefully
        # on older installs so the class is usable on all platforms.
        try:
            plt.style.use(style)
        except OSError:
            try:
                plt.style.use("seaborn")
            except OSError:
                pass  # use matplotlib defaults
        sns.set_palette("deep")

    def plot_pareto_frontier(
        self,
        results: List[BenchmarkMetrics],
        x_metric: str = "total_energy_j",
        y_metric: str = "avg_score",
        output_path: str = str(_PLOTS_DIR / "pareto_frontier.png"),
        labels: Optional[List[str]] = None,
    ) -> None:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)

        x_values = [getattr(result, x_metric) for result in results]
        y_values = [getattr(result, y_metric) for result in results]
        pareto_points = self._compute_pareto_frontier(x_values, y_values)

        plt.figure(figsize=(10, 6))
        plt.scatter(x_values, y_values, alpha=0.7, s=90)

        if labels is not None:
            for x_val, y_val, label in zip(x_values, y_values, labels):
                plt.annotate(
                    label,
                    (x_val, y_val),
                    textcoords="offset points",
                    xytext=(5, 5),
                    fontsize=8,
                )

        if pareto_points:
            pareto_x, pareto_y = zip(*pareto_points)
            plt.plot(pareto_x, pareto_y, "r--", linewidth=2, label="Pareto frontier")
            plt.legend()

        plt.xlabel(x_metric.replace("_", " ").title())
        plt.ylabel(y_metric.replace("_", " ").title())
        plt.title("Performance vs. Energy")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(output, bbox_inches="tight", dpi=300)
        plt.close()

    def plot_comparison(
        self,
        results: List[BenchmarkResult],
        metric: str = "avg_score",
        output_path: str = str(_PLOTS_DIR / "comparison.png"),
    ) -> None:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)

        labels = [f"{result.framework}:{result.model_name}" for result in results]
        values = [getattr(result.metrics, metric) for result in results]

        plt.figure(figsize=(10, 6))
        plt.bar(range(len(labels)), values, alpha=0.8)
        plt.xticks(range(len(labels)), labels, rotation=30, ha="right")
        plt.ylabel(metric.replace("_", " ").title())
        plt.title(f"{metric.replace('_', ' ').title()} comparison")
        plt.grid(True, alpha=0.2, axis="y")
        plt.tight_layout()
        plt.savefig(output, bbox_inches="tight", dpi=300)
        plt.close()

    def plot_scaling_behavior(
        self,
        results: Dict[int, BenchmarkMetrics],
        output_path: str = str(_PLOTS_DIR / "scaling_behavior.png"),
    ) -> None:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)

        iterations = sorted(results)
        scores = [results[iteration].avg_score for iteration in iterations]
        energies = [results[iteration].total_energy_j for iteration in iterations]

        fig, (score_axis, energy_axis) = plt.subplots(1, 2, figsize=(14, 5))
        score_axis.plot(iterations, scores, marker="o", linewidth=2)
        energy_axis.plot(iterations, energies, marker="s", linewidth=2, color="orange")

        score_axis.set_xlabel("Max iterations")
        score_axis.set_ylabel("Average score")
        score_axis.set_title("Score vs. iteration budget")
        score_axis.grid(True, alpha=0.3)

        energy_axis.set_xlabel("Max iterations")
        energy_axis.set_ylabel("Total energy (J)")
        energy_axis.set_title("Energy vs. iteration budget")
        energy_axis.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(output, bbox_inches="tight", dpi=300)
        plt.close()

    def _compute_pareto_frontier(self, x_values: List[float], y_values: List[float]) -> List[tuple]:
        points = sorted(zip(x_values, y_values), key=lambda item: item[0])
        frontier = []
        best_y = float("-inf")
        for x_value, y_value in points:
            if y_value > best_y:
                frontier.append((x_value, y_value))
                best_y = y_value
        return frontier

"""Unit tests for analysis/visualization.py — Agg backend and labeling (Requirement 11.5)."""
from pathlib import Path

from core.models import BenchmarkMetrics


def _make_metrics(avg_score: float, total_energy_j: float) -> BenchmarkMetrics:
    return BenchmarkMetrics(
        accuracy=avg_score,
        avg_score=avg_score,
        score_std=0.0,
        success_rate=avg_score,
        avg_latency=1.0,
        latency_std=0.0,
        total_tokens=10,
        avg_tokens_per_task=10.0,
        num_tool_calls=0,
        avg_tool_calls_per_task=0.0,
        total_energy_j=total_energy_j,
        energy_std_j=0.0,
        energy_per_task=total_energy_j,
        avg_power_w=10.0,
        energy_per_token=total_energy_j / 10,
        performance_energy_ratio=avg_score / total_energy_j if total_energy_j else 0.0,
        completed_tasks=1,
        estimated_energy=True,
    )


class TestVisualizerAggBackend:
    """Importing analysis.visualization must not raise even without a display server."""

    def test_import_does_not_raise(self):
        # If Agg is set before pyplot import, this should never raise
        import analysis.visualization  # noqa: F401

    def test_matplotlib_backend_is_agg(self):
        import matplotlib
        assert matplotlib.get_backend().lower() == "agg"


class TestVisualizerParetoFrontier:
    """plot_pareto_frontier must write a PNG file."""

    def test_writes_png_file(self, tmp_path: Path):
        from analysis.visualization import Visualizer

        metrics = [
            _make_metrics(0.8, 100.0),
            _make_metrics(0.5, 50.0),
        ]
        output_path = str(tmp_path / "pareto.png")
        viz = Visualizer()
        viz.plot_pareto_frontier(metrics, output_path=output_path)
        assert Path(output_path).exists()
        assert Path(output_path).stat().st_size > 0

    def test_writes_png_with_labels(self, tmp_path: Path):
        from analysis.visualization import Visualizer

        metrics = [
            _make_metrics(0.8, 100.0),
            _make_metrics(0.5, 50.0),
        ]
        labels = ["autogen:gpt-4o", "langchain:gpt-3.5"]
        output_path = str(tmp_path / "pareto_labeled.png")
        viz = Visualizer()
        viz.plot_pareto_frontier(metrics, output_path=output_path, labels=labels)
        assert Path(output_path).exists()

    def test_single_point_does_not_raise(self, tmp_path: Path):
        from analysis.visualization import Visualizer

        metrics = [_make_metrics(0.7, 80.0)]
        output_path = str(tmp_path / "single.png")
        viz = Visualizer()
        viz.plot_pareto_frontier(metrics, output_path=output_path)
        assert Path(output_path).exists()

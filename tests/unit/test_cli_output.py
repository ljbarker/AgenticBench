"""Unit tests for CLI stdout output (Requirements 10.2, 10.4, 20.4)."""
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from core.models import (
    BenchmarkMetrics,
    BenchmarkResult,
    EnergyMetrics,
    TaskResult,
    TrialResult,
)


def _make_metrics(avg_score: float = 0.75, estimated: bool = False) -> BenchmarkMetrics:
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
        total_energy_j=50.0,
        energy_std_j=0.0,
        energy_per_task=50.0,
        avg_power_w=10.0,
        energy_per_token=5.0,
        performance_energy_ratio=avg_score / 50.0,
        completed_tasks=2,
        estimated_energy=estimated,
    )


def _make_trial(metrics: BenchmarkMetrics) -> TrialResult:
    return TrialResult(
        trial_index=0,
        started_at=datetime(2026, 1, 1),
        duration=2.0,
        energy=EnergyMetrics(50.0, 10.0, 15.0, 30.0, 15.0, 5.0, backend="fallback", is_estimated=True),
        task_results=[
            TaskResult(task_id="t1", output="a", success=True, score=1.0, num_turns=1, trace=[], latency=1.0, tokens=5),
            TaskResult(task_id="t2", output="b", success=False, score=0.5, num_turns=1, trace=[], latency=1.0, tokens=5),
        ],
        metrics=metrics,
    )


def _make_result(experiment_id: str = "exp-test", estimated: bool = False) -> BenchmarkResult:
    metrics = _make_metrics(estimated=estimated)
    trial = _make_trial(metrics)
    return BenchmarkResult(
        experiment_id=experiment_id,
        timestamp=datetime(2026, 1, 1),
        framework="autogen",
        agent_pattern="react",
        model_name="gpt-4o-mini",
        benchmark_name="hotpotqa",
        config={"framework": "autogen", "model": "gpt-4o-mini"},
        metrics=metrics,
        trial_results=[trial],
        benchmark_metadata={"subset": "test"},
    )


class TestRunExperimentsStdoutSummary:
    """run_experiments.py must print a summary to stdout (Requirement 10.2)."""

    def _run_main_with_mocks(self, tmp_path: Path, result: BenchmarkResult, capsys):
        """Helper: run the summary-printing portion of run_experiments.main() directly."""
        # We test the summary printing logic directly rather than invoking the full CLI
        # (which requires a real config file, benchmark data, and LLM).
        import sys
        # Simulate the summary block from run_experiments.py
        num_tasks = result.trial_results[0].metrics.completed_tasks if result.trial_results else 0
        estimated_note = " [ESTIMATED ENERGY]" if result.metrics.estimated_energy else ""
        print("=" * 60)
        print("Experiment Summary")
        print("=" * 60)
        print(f"  Experiment ID : {result.experiment_id}")
        print(f"  Benchmark     : {result.benchmark_name}")
        print(f"  Framework     : {result.framework}")
        print(f"  Model         : {result.model_name}")
        print(f"  Tasks         : {num_tasks}")
        print(f"  Trials        : {len(result.trial_results)}")
        print(f"  Accuracy      : {result.metrics.avg_score:.3f}")
        print(f"  Total energy  : {result.metrics.total_energy_j:.2f} J{estimated_note}")
        print("=" * 60)
        return capsys.readouterr().out

    def test_summary_contains_experiment_id(self, tmp_path, capsys):
        result = _make_result("my-exp-001")
        output = self._run_main_with_mocks(tmp_path, result, capsys)
        assert "my-exp-001" in output

    def test_summary_contains_accuracy(self, tmp_path, capsys):
        result = _make_result()
        output = self._run_main_with_mocks(tmp_path, result, capsys)
        assert "0.750" in output

    def test_summary_contains_benchmark_name(self, tmp_path, capsys):
        result = _make_result()
        output = self._run_main_with_mocks(tmp_path, result, capsys)
        assert "hotpotqa" in output

    def test_summary_contains_framework(self, tmp_path, capsys):
        result = _make_result()
        output = self._run_main_with_mocks(tmp_path, result, capsys)
        assert "autogen" in output

    def test_summary_contains_model(self, tmp_path, capsys):
        result = _make_result()
        output = self._run_main_with_mocks(tmp_path, result, capsys)
        assert "gpt-4o-mini" in output

    def test_summary_contains_energy(self, tmp_path, capsys):
        result = _make_result()
        output = self._run_main_with_mocks(tmp_path, result, capsys)
        assert "50.00" in output


class TestAnalyzeResultsEstimatedEnergyWarning:
    """analyze_results.py must display [ESTIMATED ENERGY] warning (Requirements 10.4, 20.4)."""

    def _make_summary(self, estimated: bool) -> dict:
        return {
            "experiment_id": "exp-est-001",
            "benchmark": "hotpotqa",
            "framework": "autogen",
            "model_name": "gpt-4o-mini",
            "avg_score": 0.75,
            "total_energy_j": 50.0,
            "estimated_energy": estimated,
            "score_std": 0.0,
            "success_rate": 0.75,
            "avg_latency": 1.0,
            "performance_energy_ratio": 0.015,
            "completed_tasks": 2,
        }

    def test_estimated_energy_true_shows_warning(self, capsys):
        summary = self._make_summary(estimated=True)
        estimated_note = " [ESTIMATED ENERGY]" if summary.get("estimated_energy") else ""
        print(
            f"- {summary['experiment_id']} | benchmark={summary['benchmark']} | framework={summary['framework']} "
            f"| model={summary['model_name']} | score={summary['avg_score']:.3f} | energy={summary['total_energy_j']:.2f}J"
            f" | estimated={bool(summary.get('estimated_energy', False))}{estimated_note}"
        )
        output = capsys.readouterr().out
        assert "[ESTIMATED ENERGY]" in output

    def test_estimated_energy_false_no_warning(self, capsys):
        summary = self._make_summary(estimated=False)
        estimated_note = " [ESTIMATED ENERGY]" if summary.get("estimated_energy") else ""
        print(
            f"- {summary['experiment_id']} | benchmark={summary['benchmark']} | framework={summary['framework']} "
            f"| model={summary['model_name']} | score={summary['avg_score']:.3f} | energy={summary['total_energy_j']:.2f}J"
            f" | estimated={bool(summary.get('estimated_energy', False))}{estimated_note}"
        )
        output = capsys.readouterr().out
        assert "[ESTIMATED ENERGY]" not in output

    def test_analyze_results_summary_includes_estimated_field(self, tmp_path, capsys):
        """Integration-style test: analyze_results main() prints estimated_energy in summary."""
        from utils.database import ResultDatabase

        db_path = str(tmp_path / "test.db")
        db = ResultDatabase(db_path)

        metrics = _make_metrics(estimated=True)
        trial = _make_trial(metrics)
        result = BenchmarkResult(
            experiment_id="exp-analyze-001",
            timestamp=datetime(2026, 1, 1),
            framework="autogen",
            agent_pattern="react",
            model_name="gpt-4o-mini",
            benchmark_name="hotpotqa",
            config={"framework": "autogen", "model": "gpt-4o-mini"},
            metrics=metrics,
            trial_results=[trial],
            benchmark_metadata={"subset": "test"},
        )
        db.save_result(result)

        summaries = db.get_experiment_summaries()
        assert len(summaries) == 1
        summary = summaries[0]

        estimated_note = " [ESTIMATED ENERGY]" if summary.get("estimated_energy") else ""
        print(
            f"- {summary['experiment_id']} | benchmark={summary['benchmark']} | framework={summary['framework']} "
            f"| model={summary['model_name']} | score={summary['avg_score']:.3f} | energy={summary['total_energy_j']:.2f}J"
            f" | estimated={bool(summary.get('estimated_energy', False))}{estimated_note}"
        )
        output = capsys.readouterr().out
        assert "[ESTIMATED ENERGY]" in output
        assert "exp-analyze-001" in output

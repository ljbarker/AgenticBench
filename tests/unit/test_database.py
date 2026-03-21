from pathlib import Path

from core.models import BenchmarkMetrics, BenchmarkResult, EnergyMetrics, TaskResult, TrialResult
from utils.database import ResultDatabase
from datetime import datetime


def test_database_round_trip(tmp_path: Path):
    db = ResultDatabase(str(tmp_path / "experiments.db"))
    metrics = BenchmarkMetrics(
        accuracy=1.0,
        avg_score=1.0,
        score_std=0.0,
        success_rate=1.0,
        avg_latency=1.5,
        latency_std=0.0,
        total_tokens=12,
        avg_tokens_per_task=12.0,
        num_tool_calls=1,
        avg_tool_calls_per_task=1.0,
        total_energy_j=9.0,
        energy_std_j=0.0,
        energy_per_task=9.0,
        avg_power_w=6.0,
        energy_per_token=0.75,
        performance_energy_ratio=1.0 / 9.0,
        completed_tasks=1,
        estimated_energy=True,
    )
    trial = TrialResult(
        trial_index=0,
        started_at=datetime(2026, 1, 1, 0, 0, 0),
        duration=1.5,
        energy=EnergyMetrics(9.0, 6.0, 7.0, 5.0, 3.0, 1.0, backend="fallback", is_estimated=True),
        task_results=[
            TaskResult(
                task_id="task-1",
                output="answer",
                success=True,
                score=1.0,
                num_turns=2,
                trace=[{"role": "assistant", "content": "answer"}],
                latency=1.5,
                tokens=12,
                tool_calls=1,
            )
        ],
        metrics=metrics,
    )
    result = BenchmarkResult(
        experiment_id="exp-1",
        timestamp=datetime(2026, 1, 1, 0, 0, 0),
        framework="autogen",
        agent_pattern="react",
        model_name="gpt-test",
        benchmark_name="hotpotqa",
        config={"framework": "autogen"},
        metrics=metrics,
        trial_results=[trial],
        benchmark_metadata={"subset": "test"},
    )

    db.save_result(result)

    summaries = db.get_experiment_summaries()
    assert len(summaries) == 1
    assert summaries[0]["experiment_id"] == "exp-1"

    detail = db.get_experiment_detail("exp-1")
    assert detail["metrics"]["avg_score"] == 1.0
    assert len(detail["tasks"]) == 1

from core.metrics_collector import MetricsCollector
from core.models import EnergyMetrics, TaskResult


def test_collect_metrics_aggregates_scores_and_usage():
    collector = MetricsCollector()
    energy = EnergyMetrics(
        total_energy_j=20.0,
        avg_power_w=10.0,
        peak_power_w=12.0,
        cpu_energy_j=10.0,
        gpu_energy_j=8.0,
        memory_energy_j=2.0,
        backend="fallback",
        is_estimated=True,
    )
    task_results = [
        TaskResult(task_id="1", output="a", success=True, score=1.0, num_turns=2, trace=[], latency=1.0, tokens=40, tool_calls=1),
        TaskResult(task_id="2", output="b", success=False, score=0.0, num_turns=1, trace=[], latency=3.0, tokens=20, tool_calls=0),
    ]

    metrics = collector.collect_metrics(task_results, energy, duration=4.0)

    assert metrics.avg_score == 0.5
    assert metrics.success_rate == 0.5
    assert metrics.avg_latency == 2.0
    assert metrics.total_tokens == 60
    assert metrics.num_tool_calls == 1
    assert metrics.energy_per_task == 10.0
    assert metrics.estimated_energy is True

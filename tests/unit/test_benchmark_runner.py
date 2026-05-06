"""Unit tests for BenchmarkRunner exception handling (Requirement 5.3)."""
from unittest.mock import MagicMock

import pytest

from benchmarks.hotpotqa import HotpotQABenchmark
from core.benchmark_runner import BenchmarkRunner
from core.models import BenchmarkConfig, BenchmarkTask, TaskResult


def _make_config() -> BenchmarkConfig:
    return BenchmarkConfig(
        framework="autogen",
        model="gpt-test",
        num_trials=1,
        task_limit=None,
        task_shuffle=False,
        random_seed=42,
        energy_backend="rapl",
    )


def _make_tasks(n: int = 3):
    return [
        BenchmarkTask(id=f"task-{i}", prompt=f"question {i}", ground_truth=f"answer {i}")
        for i in range(n)
    ]


def _make_benchmark(tasks):
    bench = object.__new__(HotpotQABenchmark)
    bench.data_path = None
    bench.subset = "test"
    bench.options = {}
    bench.tasks = tasks
    bench.benchmark_name = "hotpotqa"
    bench.success_threshold = 1.0
    return bench


class TestBenchmarkRunnerExceptionHandling:
    """BenchmarkRunner must catch task exceptions and continue (Requirement 5.3)."""

    def test_failing_adapter_produces_task_result_with_success_false(self):
        config = _make_config()
        tasks = _make_tasks(1)
        benchmark = _make_benchmark(tasks)

        adapter = MagicMock()
        adapter.execute_task.side_effect = RuntimeError("adapter exploded")
        adapter.reset.return_value = None

        runner = BenchmarkRunner(config)
        result = runner.run_benchmark(benchmark, adapter, num_trials=1)

        assert len(result.trial_results) == 1
        task_results = result.trial_results[0].task_results
        assert len(task_results) == 1
        assert task_results[0].success is False
        assert task_results[0].score == 0.0

    def test_failing_adapter_records_error_message(self):
        config = _make_config()
        tasks = _make_tasks(1)
        benchmark = _make_benchmark(tasks)

        adapter = MagicMock()
        adapter.execute_task.side_effect = RuntimeError("adapter exploded")
        adapter.reset.return_value = None

        runner = BenchmarkRunner(config)
        result = runner.run_benchmark(benchmark, adapter, num_trials=1)

        task_result = result.trial_results[0].task_results[0]
        assert task_result.error is not None
        assert len(task_result.error) > 0

    def test_failing_adapter_continues_to_next_task(self):
        """When one task fails, the runner must continue and return results for all tasks."""
        config = _make_config()
        tasks = _make_tasks(3)
        benchmark = _make_benchmark(tasks)

        call_count = 0

        def execute_side_effect(task):
            nonlocal call_count
            call_count += 1
            if call_count == 2:
                raise RuntimeError("second task failed")
            return TaskResult(
                task_id=task.id,
                output="[ANSWER] answer",
                success=False,
                score=0.0,
                num_turns=1,
                trace=[],
                latency=0.1,
                tokens=5,
            )

        adapter = MagicMock()
        adapter.execute_task.side_effect = execute_side_effect
        adapter.reset.return_value = None

        runner = BenchmarkRunner(config)
        result = runner.run_benchmark(benchmark, adapter, num_trials=1)

        task_results = result.trial_results[0].task_results
        assert len(task_results) == 3  # all 3 tasks returned, not just the failing one

    def test_failing_task_does_not_abort_trial(self):
        """A task exception must not abort the trial — remaining tasks still run."""
        config = _make_config()
        tasks = _make_tasks(3)
        benchmark = _make_benchmark(tasks)

        adapter = MagicMock()
        # First task raises, second and third succeed
        adapter.execute_task.side_effect = [
            RuntimeError("first task failed"),
            TaskResult(task_id="task-1", output="[ANSWER] answer 1", success=False, score=0.0, num_turns=1, trace=[], latency=0.1, tokens=5),
            TaskResult(task_id="task-2", output="[ANSWER] answer 2", success=False, score=0.0, num_turns=1, trace=[], latency=0.1, tokens=5),
        ]
        adapter.reset.return_value = None

        runner = BenchmarkRunner(config)
        result = runner.run_benchmark(benchmark, adapter, num_trials=1)

        task_results = result.trial_results[0].task_results
        assert len(task_results) == 3
        assert task_results[0].success is False
        assert task_results[0].score == 0.0

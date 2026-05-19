"""Property-based tests for AgenticBench using hypothesis.

Each test is tagged with the design property number it validates.
All tests use @settings(max_examples=100).
"""
from __future__ import annotations

import os
import tempfile
from datetime import datetime
from statistics import mean
from typing import List
from unittest.mock import patch

import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from hypothesis.strategies import composite

from benchmarks.base_benchmark import BaseBenchmark
from benchmarks.hotpotqa import HotpotQABenchmark
from benchmarks.humaneval import HumanEvalBenchmark
from benchmarks.math import MATHBenchmark
from core.energy_profiler import FallbackMonitor
from core.metrics_collector import MetricsCollector
from core.models import (
    BenchmarkMetrics,
    BenchmarkResult,
    BenchmarkTask,
    EnergyMetrics,
    TaskResult,
    TrialResult,
)
from utils.database import ResultDatabase
from utils.tool_registry import _safe_eval


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _make_benchmark_instance(cls):
    """Instantiate a benchmark subclass without loading any data files."""
    bench = object.__new__(cls)
    bench.data_path = None
    bench.subset = "test"
    bench.options = {}
    bench.tasks = []
    bench.success_threshold = 1.0
    return bench


def _make_task_list(texts: List[str]) -> List[BenchmarkTask]:
    return [
        BenchmarkTask(id=str(i), prompt=text, ground_truth=text)
        for i, text in enumerate(texts)
    ]


# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------

@composite
def task_result_strategy(draw) -> TaskResult:
    score = draw(st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False))
    latency = draw(st.floats(min_value=0.0, max_value=100.0, allow_nan=False, allow_infinity=False))
    tokens = draw(st.integers(min_value=0, max_value=10000))
    tool_calls = draw(st.integers(min_value=0, max_value=50))
    success = draw(st.booleans())
    task_id = draw(st.text(min_size=1, max_size=20))
    return TaskResult(
        task_id=task_id,
        output="output",
        success=success,
        score=score,
        num_turns=1,
        trace=[],
        latency=latency,
        tokens=tokens,
        tool_calls=tool_calls,
    )


@composite
def energy_metrics_strategy(draw) -> EnergyMetrics:
    total = draw(st.floats(min_value=0.0, max_value=10000.0, allow_nan=False, allow_infinity=False))
    return EnergyMetrics(
        total_energy_j=total,
        avg_power_w=draw(st.floats(min_value=0.0, max_value=1000.0, allow_nan=False, allow_infinity=False)),
        peak_power_w=draw(st.floats(min_value=0.0, max_value=2000.0, allow_nan=False, allow_infinity=False)),
        cpu_energy_j=total * 0.6,
        gpu_energy_j=total * 0.3,
        memory_energy_j=total * 0.1,
        backend="fallback",
        is_estimated=draw(st.booleans()),
    )


@composite
def benchmark_metrics_strategy(draw) -> BenchmarkMetrics:
    avg_score = draw(st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False))
    success_rate = draw(st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False))
    avg_latency = draw(st.floats(min_value=0.0, max_value=100.0, allow_nan=False, allow_infinity=False))
    total_energy = draw(st.floats(min_value=0.0, max_value=10000.0, allow_nan=False, allow_infinity=False))
    estimated = draw(st.booleans())
    return BenchmarkMetrics(
        accuracy=avg_score,
        avg_score=avg_score,
        score_std=0.0,
        success_rate=success_rate,
        avg_latency=avg_latency,
        latency_std=0.0,
        total_tokens=draw(st.integers(min_value=0, max_value=100000)),
        avg_tokens_per_task=0.0,
        num_tool_calls=draw(st.integers(min_value=0, max_value=1000)),
        avg_tool_calls_per_task=0.0,
        total_energy_j=total_energy,
        energy_std_j=0.0,
        energy_per_task=0.0,
        avg_power_w=0.0,
        energy_per_token=0.0,
        performance_energy_ratio=0.0,
        completed_tasks=draw(st.integers(min_value=1, max_value=100)),
        estimated_energy=estimated,
    )


@composite
def trial_result_strategy(draw) -> TrialResult:
    metrics = draw(benchmark_metrics_strategy())
    energy = draw(energy_metrics_strategy())
    return TrialResult(
        trial_index=draw(st.integers(min_value=0, max_value=100)),
        started_at=datetime(2026, 1, 1),
        duration=draw(st.floats(min_value=0.0, max_value=3600.0, allow_nan=False, allow_infinity=False)),
        energy=energy,
        task_results=[],
        metrics=metrics,
    )


@composite
def benchmark_result_strategy(draw) -> BenchmarkResult:
    experiment_id = draw(st.text(min_size=1, max_size=50, alphabet=st.characters(whitelist_categories=("Lu", "Ll", "Nd"), whitelist_characters="-_")))
    framework = draw(st.sampled_from(["autogen", "langchain"]))
    model_name = draw(st.text(min_size=1, max_size=30, alphabet=st.characters(whitelist_categories=("Lu", "Ll", "Nd"), whitelist_characters="-_.")))
    benchmark_name = draw(st.sampled_from(["hotpotqa", "math", "humaneval"]))
    avg_score = draw(st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False))
    total_energy = draw(st.floats(min_value=0.0, max_value=10000.0, allow_nan=False, allow_infinity=False))

    metrics = BenchmarkMetrics(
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
        total_energy_j=total_energy,
        energy_std_j=0.0,
        energy_per_task=total_energy,
        avg_power_w=10.0,
        energy_per_token=0.0,
        performance_energy_ratio=0.0,
        completed_tasks=1,
        estimated_energy=False,
    )
    return BenchmarkResult(
        experiment_id=experiment_id,
        timestamp=datetime(2026, 1, 1),
        framework=framework,
        agent_pattern="react",
        model_name=model_name,
        benchmark_name=benchmark_name,
        config={"framework": framework, "model": model_name},
        metrics=metrics,
        trial_results=[],
        benchmark_metadata={"subset": "test"},
    )


# ---------------------------------------------------------------------------
# Property 1: Task selection determinism
# Feature: agentic-bench, Property 1: Task selection determinism
# ---------------------------------------------------------------------------

@given(
    texts=st.lists(st.text(min_size=1), min_size=1, max_size=50),
    seed=st.integers(),
    limit=st.integers(min_value=1, max_value=100),
)
@settings(max_examples=100)
def test_property_1_task_selection_determinism(texts, seed, limit):
    """Property 1: Calling select_tasks twice with the same seed returns identical results.
    Validates: Requirements 1.4, 2.7, 15.1
    """
    tasks = _make_task_list(texts)

    bench = _make_benchmark_instance(HotpotQABenchmark)
    bench.tasks = tasks

    result_a = bench.select_tasks(limit=limit, shuffle=True, seed=seed)
    result_b = bench.select_tasks(limit=limit, shuffle=True, seed=seed)

    assert [t.id for t in result_a] == [t.id for t in result_b]


# ---------------------------------------------------------------------------
# Property 2: Task limit is respected
# Feature: agentic-bench, Property 2: Task limit is respected
# ---------------------------------------------------------------------------

@given(
    texts=st.lists(st.text(min_size=1), min_size=0, max_size=50),
    limit=st.integers(min_value=0, max_value=100),
)
@settings(max_examples=100)
def test_property_2_task_limit_respected(texts, limit):
    """Property 2: len(select_tasks(limit=L)) == min(L, len(tasks)).
    Validates: Requirements 2.6
    """
    tasks = _make_task_list(texts)

    bench = _make_benchmark_instance(HotpotQABenchmark)
    bench.tasks = tasks

    result = bench.select_tasks(limit=limit)
    assert len(result) == min(limit, len(tasks))


# ---------------------------------------------------------------------------
# Property 3: Benchmark score is always in [0.0, 1.0]
# Feature: agentic-bench, Property 3: Benchmark score is always in [0.0, 1.0]
# ---------------------------------------------------------------------------

@given(prediction=st.text())
@settings(max_examples=100)
def test_property_3_hotpotqa_score_bounds(prediction):
    """Property 3 (HotpotQA): evaluate_task score is always in [0.0, 1.0].
    Validates: Requirements 6.1, 6.2
    """
    bench = _make_benchmark_instance(HotpotQABenchmark)
    task = BenchmarkTask(id="t1", prompt="q", ground_truth="Paris")
    result = bench.evaluate_task(prediction, task)
    assert 0.0 <= result["score"] <= 1.0


@given(prediction=st.text())
@settings(max_examples=100)
def test_property_3_math_score_bounds(prediction):
    """Property 3 (MATH): evaluate_task score is always in [0.0, 1.0].
    Validates: Requirements 6.1, 6.2
    """
    bench = _make_benchmark_instance(MATHBenchmark)
    task = BenchmarkTask(id="t1", prompt="q", ground_truth="42")
    result = bench.evaluate_task(prediction, task)
    assert 0.0 <= result["score"] <= 1.0


@given(prediction=st.text())
@settings(max_examples=100)
def test_property_3_humaneval_score_bounds(prediction):
    """Property 3 (HumanEval): evaluate_task score is always in [0.0, 1.0].
    Validates: Requirements 6.1, 6.2
    """
    bench = _make_benchmark_instance(HumanEvalBenchmark)
    task = BenchmarkTask(
        id="t1",
        prompt="implement add",
        ground_truth={"test": "assert True", "entry_point": "add"},
    )
    result = bench.evaluate_task(prediction, task)
    assert 0.0 <= result["score"] <= 1.0


# ---------------------------------------------------------------------------
# Property 4: Benchmark evaluate is a pure function
# Feature: agentic-bench, Property 4: Benchmark evaluate is a pure function
# ---------------------------------------------------------------------------

@given(prediction=st.text(), ground_truth=st.text())
@settings(max_examples=100)
def test_property_4_hotpotqa_evaluate_pure(prediction, ground_truth):
    """Property 4 (HotpotQA): evaluate returns the same value on repeated calls.
    Validates: Requirements 19.5
    """
    bench = _make_benchmark_instance(HotpotQABenchmark)
    score_a = bench.evaluate(prediction, ground_truth)
    score_b = bench.evaluate(prediction, ground_truth)
    assert score_a == score_b


@given(prediction=st.text(), ground_truth=st.text())
@settings(max_examples=100)
def test_property_4_math_evaluate_pure(prediction, ground_truth):
    """Property 4 (MATH): evaluate returns the same value on repeated calls.
    Validates: Requirements 19.5
    """
    bench = _make_benchmark_instance(MATHBenchmark)
    score_a = bench.evaluate(prediction, ground_truth)
    score_b = bench.evaluate(prediction, ground_truth)
    assert score_a == score_b


@given(prediction=st.text())
@settings(max_examples=100)
def test_property_4_humaneval_evaluate_pure(prediction):
    """Property 4 (HumanEval): evaluate returns the same value on repeated calls.
    Validates: Requirements 19.5
    """
    bench = _make_benchmark_instance(HumanEvalBenchmark)
    ground_truth = {"test": "assert True", "entry_point": "add"}
    score_a = bench.evaluate(prediction, ground_truth)
    score_b = bench.evaluate(prediction, ground_truth)
    assert score_a == score_b


# ---------------------------------------------------------------------------
# Property 5: Normalize-then-evaluate round trip
# Feature: agentic-bench, Property 5: Normalize-then-evaluate round trip
# ---------------------------------------------------------------------------

@given(
    ground_truth=st.text(
        min_size=1,
        alphabet=st.characters(blacklist_categories=("Cs",), blacklist_characters="\n\r"),
    )
)
@settings(max_examples=100)
def test_property_5_hotpotqa_round_trip(ground_truth):
    """Property 5 (HotpotQA): wrapping ground truth in [ANSWER] tag and normalizing recovers score=1.0.
    Validates: Requirements 19.4
    """
    bench = _make_benchmark_instance(HotpotQABenchmark)
    formatted = f"[ANSWER] {ground_truth}"
    normalized = bench.normalize_prediction(formatted)
    score = bench.evaluate(str(normalized), ground_truth)
    assert score == 1.0


@given(
    ground_truth=st.text(
        min_size=1,
        alphabet=st.characters(
            blacklist_categories=("Cs", "Cc"),  # exclude surrogates AND control chars
            blacklist_characters="\n\r$\\=",    # also exclude = (not a valid standalone answer)
        ),
    )
)
@settings(max_examples=100)
def test_property_5_math_round_trip(ground_truth):
    """Property 5 (MATH): wrapping ground truth in [ANSWER] tag and normalizing recovers score=1.0.
    Validates: Requirements 19.4
    """
    bench = _make_benchmark_instance(MATHBenchmark)
    formatted = f"[ANSWER] {ground_truth}"
    normalized = bench.normalize_prediction(formatted)
    score = bench.evaluate(str(normalized), ground_truth)
    assert score == 1.0


def test_property_5_humaneval_round_trip():
    """Property 5 (HumanEval): wrapping a valid function in [CODE] tag recovers score=1.0.
    Validates: Requirements 19.4
    """
    bench = _make_benchmark_instance(HumanEvalBenchmark)
    code = "def add(a, b):\n    return a + b"
    test_code = "assert add(1, 2) == 3\nassert add(0, 0) == 0\n"
    ground_truth = {"test": test_code, "entry_point": "add"}

    formatted = f"[CODE]\n```python\n{code}\n```"
    normalized = bench.normalize_prediction(formatted)
    score = bench.evaluate(str(normalized), ground_truth)
    assert score == 1.0


# ---------------------------------------------------------------------------
# Property 6: Metrics computation correctness
# Feature: agentic-bench, Property 6: Metrics computation correctness
# ---------------------------------------------------------------------------

@given(
    task_results=st.lists(task_result_strategy(), min_size=1, max_size=50),
    energy=energy_metrics_strategy(),
)
@settings(max_examples=100)
def test_property_6_metrics_computation_correctness(task_results, energy):
    """Property 6: MetricsCollector.collect_metrics satisfies all six sub-properties.
    Validates: Requirements 8.1, 8.2, 8.3
    """
    collector = MetricsCollector()
    metrics = collector.collect_metrics(task_results, energy, duration=1.0)

    n = len(task_results)
    scores = [r.score for r in task_results]
    tokens = [r.tokens for r in task_results]
    successes = [r.success for r in task_results]

    # avg_score == mean of scores
    assert abs(metrics.avg_score - mean(scores)) < 1e-9

    # success_rate == fraction of successes
    expected_success_rate = sum(successes) / n
    assert abs(metrics.success_rate - expected_success_rate) < 1e-9

    # total_tokens == sum of tokens
    assert metrics.total_tokens == sum(tokens)

    # energy_per_task == total_energy_j / n
    assert abs(metrics.energy_per_task - energy.total_energy_j / n) < 1e-9

    # performance_energy_ratio
    if energy.total_energy_j > 0:
        expected_ratio = metrics.avg_score / energy.total_energy_j
        # Guard against subnormal floats producing inf/nan
        if not (expected_ratio != expected_ratio) and expected_ratio != float("inf"):
            assert abs(metrics.performance_energy_ratio - expected_ratio) < 1e-9
    else:
        assert metrics.performance_energy_ratio == 0.0

    # energy_per_token
    total_tokens = sum(tokens)
    if total_tokens > 0:
        expected_ept = energy.total_energy_j / total_tokens
        assert abs(metrics.energy_per_token - expected_ept) < 1e-9
    else:
        assert metrics.energy_per_token == 0.0


# ---------------------------------------------------------------------------
# Property 7: Aggregate metrics are means of per-trial metrics
# Feature: agentic-bench, Property 7: Aggregate metrics are means of per-trial metrics
# ---------------------------------------------------------------------------

@given(trials=st.lists(trial_result_strategy(), min_size=1, max_size=20))
@settings(max_examples=100)
def test_property_7_aggregate_metrics_are_means(trials):
    """Property 7: aggregate_trial_metrics produces means of per-trial values.
    Validates: Requirements 8.4
    """
    collector = MetricsCollector()
    aggregate = collector.aggregate_trial_metrics(trials)

    expected_avg_score = mean(t.metrics.avg_score for t in trials)
    expected_success_rate = mean(t.metrics.success_rate for t in trials)
    expected_avg_latency = mean(t.metrics.avg_latency for t in trials)
    expected_total_energy = mean(t.metrics.total_energy_j for t in trials)

    assert abs(aggregate.avg_score - expected_avg_score) < 1e-9
    assert abs(aggregate.success_rate - expected_success_rate) < 1e-9
    assert abs(aggregate.avg_latency - expected_avg_latency) < 1e-9
    assert abs(aggregate.total_energy_j - expected_total_energy) < 1e-9


# ---------------------------------------------------------------------------
# Property 8: Database round trip
# Feature: agentic-bench, Property 8: Database round trip
# ---------------------------------------------------------------------------

@given(result=benchmark_result_strategy())
@settings(max_examples=100, deadline=None)
def test_property_8_database_round_trip(result):
    """Property 8: save_result then get_experiment_detail recovers all key fields.
    Validates: Requirements 9.2
    """
    # On Windows, SQLite holds a file lock until the connection is released.
    # We call db.close() explicitly before the TemporaryDirectory context exits
    # so the cleanup can delete the .db file on all platforms.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        db_path = os.path.join(tmpdir, "test.db")
        db = ResultDatabase(db_path)
        try:
            db.save_result(result)

            detail = db.get_experiment_detail(result.experiment_id)

            assert detail["experiment"]["experiment_id"] == result.experiment_id
            assert detail["experiment"]["framework"] == result.framework
            assert detail["experiment"]["model_name"] == result.model_name
            assert detail["experiment"]["benchmark"] == result.benchmark_name
            assert abs(detail["metrics"]["avg_score"] - result.metrics.avg_score) < 1e-9
            assert abs(detail["metrics"]["total_energy_j"] - result.metrics.total_energy_j) < 1e-9
        finally:
            db.close()


# ---------------------------------------------------------------------------
# Property 9: FallbackMonitor energy estimate
# Feature: agentic-bench, Property 9: FallbackMonitor energy estimate
# ---------------------------------------------------------------------------

@given(duration=st.floats(min_value=0.1, max_value=60.0, allow_nan=False, allow_infinity=False))
@settings(max_examples=20, deadline=None)
def test_property_9_fallback_monitor_energy_estimate(duration):
    """Property 9: FallbackMonitor.stop() returns non-negative energy and is_estimated=True.

    The FallbackMonitor now uses real psutil CPU sampling rather than a flat
    100 W estimate, so we only assert the invariants that must always hold:
    - total_energy >= 0
    - is_estimated is True
    - backend key is present

    Validates: Requirements 7.6
    """
    monitor = FallbackMonitor(backend="rapl")
    monitor.start()
    import time as _time
    _time.sleep(min(duration, 0.1))  # cap sleep to keep tests fast
    result = monitor.stop()

    assert result["total_energy"] >= 0.0
    assert result["is_estimated"] is True
    assert "backend" in result


# ---------------------------------------------------------------------------
# Property 10: Safe calculator correctness
# Feature: agentic-bench, Property 10: Safe calculator correctness
# ---------------------------------------------------------------------------

@given(
    a=st.integers(min_value=-1000, max_value=1000),
    b=st.integers(min_value=-1000, max_value=1000),
    op=st.sampled_from(["+", "-", "*"]),
)
@settings(max_examples=100)
def test_property_10_safe_calculator_add_sub_mul(a, b, op):
    """Property 10 (add/sub/mul): _safe_eval matches Python eval for integer expressions.
    Validates: Requirements 4.4
    """
    expr = f"{a} {op} {b}"
    assert _safe_eval(expr) == str(eval(expr))


@given(
    a=st.integers(min_value=-1000, max_value=1000),
    b=st.integers(min_value=1, max_value=1000),  # b != 0 for division
    op=st.sampled_from(["//", "%"]),
)
@settings(max_examples=100)
def test_property_10_safe_calculator_floor_div_mod(a, b, op):
    """Property 10 (floor div/mod): _safe_eval matches Python eval for integer expressions.
    Validates: Requirements 4.4
    """
    expr = f"{a} {op} {b}"
    assert _safe_eval(expr) == str(eval(expr))

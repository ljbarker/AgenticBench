"""Unit tests for HotpotQA benchmark scoring (Requirements 6.3, 12.4)."""
import pytest

from benchmarks.hotpotqa import HotpotQABenchmark
from core.models import BenchmarkTask


def _make_benchmark() -> HotpotQABenchmark:
    """Return a HotpotQA benchmark with no data loaded (empty task list)."""
    bench = object.__new__(HotpotQABenchmark)
    bench.data_path = None
    bench.subset = "test"
    bench.options = {}
    bench.tasks = []
    return bench


def _make_task(ground_truth: str) -> BenchmarkTask:
    return BenchmarkTask(id="t1", prompt="question", ground_truth=ground_truth)


class TestHotpotQAEvaluate:
    """HotpotQABenchmark.evaluate() scoring."""

    def test_exact_match_returns_1_0(self):
        bench = _make_benchmark()
        score = bench.evaluate("paris", "paris")
        assert score == 1.0

    def test_exact_match_case_insensitive(self):
        bench = _make_benchmark()
        score = bench.evaluate("Paris", "paris")
        assert score == 1.0

    def test_partial_token_overlap_returns_positive_f1(self):
        bench = _make_benchmark()
        # "the eiffel tower" vs "eiffel tower paris" — shares "eiffel tower"
        score = bench.evaluate("the eiffel tower", "eiffel tower paris")
        assert 0.0 < score < 1.0

    def test_no_token_overlap_returns_0_0(self):
        bench = _make_benchmark()
        score = bench.evaluate("london", "paris")
        assert score == 0.0

    def test_empty_prediction_returns_0_0(self):
        bench = _make_benchmark()
        score = bench.evaluate("", "paris")
        assert score == 0.0

    def test_empty_ground_truth_returns_0_0(self):
        bench = _make_benchmark()
        score = bench.evaluate("paris", "")
        assert score == 0.0


class TestHotpotQANormalizePrediction:
    """HotpotQABenchmark.normalize_prediction() extracts text after [ANSWER] tag."""

    def test_extracts_answer_after_tag(self):
        bench = _make_benchmark()
        result = bench.normalize_prediction("Some reasoning. [ANSWER] Paris")
        assert result == "Paris"

    def test_case_insensitive_tag(self):
        bench = _make_benchmark()
        result = bench.normalize_prediction("[answer] London")
        assert result == "London"

    def test_strips_whitespace(self):
        bench = _make_benchmark()
        result = bench.normalize_prediction("[ANSWER]   Berlin   ")
        assert result == "Berlin"

    def test_no_tag_returns_last_nonempty_line(self):
        bench = _make_benchmark()
        result = bench.normalize_prediction("line one\nline two\nfinal answer")
        assert result == "final answer"

    def test_empty_string_returns_empty(self):
        bench = _make_benchmark()
        result = bench.normalize_prediction("")
        assert result == ""


class TestHotpotQAEvaluateTask:
    """HotpotQABenchmark.evaluate_task() end-to-end."""

    def test_evaluate_task_exact_match(self):
        bench = _make_benchmark()
        task = _make_task("Paris")
        result = bench.evaluate_task("[ANSWER] Paris", task)
        assert result["score"] == 1.0
        assert result["success"] is True

    def test_evaluate_task_no_match(self):
        bench = _make_benchmark()
        task = _make_task("Paris")
        result = bench.evaluate_task("[ANSWER] London", task)
        assert result["score"] == 0.0
        assert result["success"] is False

    def test_evaluate_task_score_clamped_to_0_1(self):
        bench = _make_benchmark()
        task = _make_task("Paris")
        result = bench.evaluate_task("[ANSWER] Paris", task)
        assert 0.0 <= result["score"] <= 1.0

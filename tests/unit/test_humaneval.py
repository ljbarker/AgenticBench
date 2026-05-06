"""Unit tests for HumanEval benchmark evaluation (Requirements 6.5, 14.4, 14.5)."""
from benchmarks.humaneval import HumanEvalBenchmark
from core.models import BenchmarkTask


def _make_benchmark() -> HumanEvalBenchmark:
    """Return a HumanEval benchmark with no data loaded."""
    bench = object.__new__(HumanEvalBenchmark)
    bench.data_path = None
    bench.subset = "test"
    bench.options = {}
    bench.tasks = []
    return bench


def _make_task(test_code: str, entry_point: str = "add") -> BenchmarkTask:
    return BenchmarkTask(
        id="t1",
        prompt="implement add",
        ground_truth={"test": test_code, "entry_point": entry_point},
    )


_CORRECT_ADD = "def add(a, b):\n    return a + b"
_BROKEN_ADD = "def add(a, b):\n    return a - b"  # wrong logic — test will fail
_SYNTAX_ERROR = "def add(a, b)\n    return a + b"  # syntax error

_ADD_TEST = (
    "assert add(1, 2) == 3\n"
    "assert add(0, 0) == 0\n"
    "assert add(-1, 1) == 0\n"
)


class TestHumanEvalEvaluate:
    """HumanEvalBenchmark.evaluate() pass/fail scoring."""

    def test_correct_implementation_returns_1_0(self):
        bench = _make_benchmark()
        score = bench.evaluate(_CORRECT_ADD, {"test": _ADD_TEST, "entry_point": "add"})
        assert score == 1.0

    def test_broken_implementation_returns_0_0(self):
        bench = _make_benchmark()
        score = bench.evaluate(_BROKEN_ADD, {"test": _ADD_TEST, "entry_point": "add"})
        assert score == 0.0

    def test_syntax_error_returns_0_0(self):
        bench = _make_benchmark()
        score = bench.evaluate(_SYNTAX_ERROR, {"test": _ADD_TEST, "entry_point": "add"})
        assert score == 0.0

    def test_empty_prediction_returns_0_0(self):
        bench = _make_benchmark()
        score = bench.evaluate("", {"test": _ADD_TEST, "entry_point": "add"})
        assert score == 0.0

    def test_exception_in_code_returns_0_0(self):
        bench = _make_benchmark()
        raising_code = "def add(a, b):\n    raise ValueError('oops')"
        score = bench.evaluate(raising_code, {"test": _ADD_TEST, "entry_point": "add"})
        assert score == 0.0


class TestHumanEvalNormalizePrediction:
    """HumanEvalBenchmark.normalize_prediction() extracts code after [CODE] tag."""

    def test_extracts_code_after_code_tag_with_fence(self):
        bench = _make_benchmark()
        prediction = "[CODE]\n```python\ndef add(a, b):\n    return a + b\n```"
        result = bench.normalize_prediction(prediction)
        assert "def add" in result
        assert "return a + b" in result

    def test_extracts_fenced_code_without_tag(self):
        bench = _make_benchmark()
        prediction = "```python\ndef add(a, b):\n    return a + b\n```"
        result = bench.normalize_prediction(prediction)
        assert "def add" in result

    def test_returns_stripped_prediction_when_no_tag_or_fence(self):
        bench = _make_benchmark()
        prediction = "  def add(a, b):\n    return a + b  "
        result = bench.normalize_prediction(prediction)
        assert result == "def add(a, b):\n    return a + b"


class TestHumanEvalEvaluateTask:
    """HumanEvalBenchmark.evaluate_task() end-to-end."""

    def test_correct_code_via_evaluate_task(self):
        bench = _make_benchmark()
        task = _make_task(_ADD_TEST)
        prediction = "[CODE]\n```python\n" + _CORRECT_ADD + "\n```"
        result = bench.evaluate_task(prediction, task)
        assert result["score"] == 1.0
        assert result["success"] is True

    def test_broken_code_via_evaluate_task(self):
        bench = _make_benchmark()
        task = _make_task(_ADD_TEST)
        prediction = "[CODE]\n```python\n" + _BROKEN_ADD + "\n```"
        result = bench.evaluate_task(prediction, task)
        assert result["score"] == 0.0
        assert result["success"] is False

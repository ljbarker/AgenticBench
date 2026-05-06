"""Unit tests for benchmark and framework registry error paths (Requirements 2.3, 3.3)."""
import pytest

from benchmarks import get_benchmark_class
from frameworks import get_framework_class


class TestBenchmarkRegistry:
    """get_benchmark_class raises ValueError with available names for unknown benchmarks."""

    def test_known_benchmark_hotpotqa_returns_class(self):
        cls = get_benchmark_class("hotpotqa")
        assert cls is not None

    def test_known_benchmark_math_returns_class(self):
        cls = get_benchmark_class("math")
        assert cls is not None

    def test_known_benchmark_humaneval_returns_class(self):
        cls = get_benchmark_class("humaneval")
        assert cls is not None

    def test_unknown_benchmark_raises_value_error(self):
        with pytest.raises(ValueError):
            get_benchmark_class("unknown")

    def test_unknown_benchmark_error_lists_available_names(self):
        with pytest.raises(ValueError, match="hotpotqa"):
            get_benchmark_class("unknown")

    def test_unknown_benchmark_error_names_the_bad_key(self):
        with pytest.raises(ValueError, match="unknown"):
            get_benchmark_class("unknown")

    def test_raises_value_error_not_key_error(self):
        with pytest.raises(ValueError):
            get_benchmark_class("nonexistent_benchmark")


class TestFrameworkRegistry:
    """get_framework_class raises ValueError with available names for unknown frameworks."""

    def test_known_framework_autogen_returns_class(self):
        cls = get_framework_class("autogen")
        assert cls is not None

    def test_known_framework_langchain_returns_class(self):
        cls = get_framework_class("langchain")
        assert cls is not None

    def test_unknown_framework_raises_value_error(self):
        with pytest.raises(ValueError):
            get_framework_class("unknown")

    def test_unknown_framework_error_lists_available_names(self):
        with pytest.raises(ValueError, match="autogen"):
            get_framework_class("unknown")

    def test_unknown_framework_error_names_the_bad_key(self):
        with pytest.raises(ValueError, match="unknown"):
            get_framework_class("unknown")

    def test_raises_value_error_not_key_error(self):
        with pytest.raises(ValueError):
            get_framework_class("nonexistent_framework")

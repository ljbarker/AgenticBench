"""Unit tests for frameworks/langchain_adapter.py — reset() and teardown() (Requirement 3.6)."""
from frameworks.langchain_adapter import LangChainAdapter


class TestLangChainAdapterReset:
    """LangChainAdapter.reset() must clear trace but preserve executor and agent."""

    def _make_adapter_with_state(self):
        adapter = LangChainAdapter()
        adapter.trace = [{"tool": "wikipedia_search", "observation": "result"}]
        adapter.agent = object()    # sentinel non-None value
        adapter.executor = object() # sentinel non-None value
        return adapter

    def test_reset_clears_trace(self):
        adapter = self._make_adapter_with_state()
        adapter.reset()
        assert adapter.trace == []

    def test_reset_preserves_executor(self):
        adapter = self._make_adapter_with_state()
        original_executor = adapter.executor
        adapter.reset()
        assert adapter.executor is original_executor

    def test_reset_preserves_agent(self):
        adapter = self._make_adapter_with_state()
        original_agent = adapter.agent
        adapter.reset()
        assert adapter.agent is original_agent

    def test_reset_on_fresh_adapter_is_idempotent(self):
        adapter = LangChainAdapter()
        adapter.reset()
        assert adapter.trace == []
        assert adapter.executor is None
        assert adapter.agent is None

    def test_execute_task_raises_after_teardown(self):
        """execute_task must raise RuntimeError when executor is None (post-teardown)."""
        import pytest
        from core.models import BenchmarkTask

        adapter = self._make_adapter_with_state()
        adapter.teardown()
        task = BenchmarkTask(id="t1", prompt="test", ground_truth="answer")
        with pytest.raises(RuntimeError):
            adapter.execute_task(task)


class TestLangChainAdapterTeardown:
    """LangChainAdapter.teardown() must clear trace, agent, and executor."""

    def _make_adapter_with_state(self):
        adapter = LangChainAdapter()
        adapter.trace = [{"tool": "wikipedia_search", "observation": "result"}]
        adapter.agent = object()
        adapter.executor = object()
        return adapter

    def test_teardown_clears_trace(self):
        adapter = self._make_adapter_with_state()
        adapter.teardown()
        assert adapter.trace == []

    def test_teardown_clears_executor(self):
        adapter = self._make_adapter_with_state()
        adapter.teardown()
        assert adapter.executor is None

    def test_teardown_clears_agent(self):
        adapter = self._make_adapter_with_state()
        adapter.teardown()
        assert adapter.agent is None

    def test_teardown_clears_all_three_fields(self):
        adapter = self._make_adapter_with_state()
        adapter.teardown()
        assert adapter.trace == []
        assert adapter.executor is None
        assert adapter.agent is None

    def test_teardown_on_fresh_adapter_is_idempotent(self):
        adapter = LangChainAdapter()
        adapter.teardown()
        assert adapter.trace == []
        assert adapter.executor is None
        assert adapter.agent is None

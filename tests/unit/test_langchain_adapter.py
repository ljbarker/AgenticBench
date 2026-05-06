"""Unit tests for frameworks/langchain_adapter.py — reset() clears all state (Requirement 3.6)."""
from frameworks.langchain_adapter import LangChainAdapter


class TestLangChainAdapterReset:
    """LangChainAdapter.reset() must clear trace, agent, and executor."""

    def _make_adapter_with_state(self):
        adapter = LangChainAdapter()
        # Manually set sentinel values to simulate post-initialization state
        adapter.trace = [{"tool": "wikipedia_search", "observation": "result"}]
        adapter.agent = object()   # sentinel non-None value
        adapter.executor = object()  # sentinel non-None value
        return adapter

    def test_reset_clears_trace(self):
        adapter = self._make_adapter_with_state()
        adapter.reset()
        assert adapter.trace == []

    def test_reset_clears_executor(self):
        adapter = self._make_adapter_with_state()
        adapter.reset()
        assert adapter.executor is None

    def test_reset_clears_agent(self):
        adapter = self._make_adapter_with_state()
        adapter.reset()
        assert adapter.agent is None

    def test_reset_clears_all_three_fields(self):
        adapter = self._make_adapter_with_state()
        adapter.reset()
        assert adapter.trace == []
        assert adapter.executor is None
        assert adapter.agent is None

    def test_reset_on_fresh_adapter_is_idempotent(self):
        adapter = LangChainAdapter()
        adapter.reset()
        assert adapter.trace == []
        assert adapter.executor is None
        assert adapter.agent is None

    def test_execute_task_raises_after_reset(self):
        """execute_task must raise RuntimeError when executor is None (post-reset)."""
        import pytest
        from core.models import BenchmarkTask

        adapter = self._make_adapter_with_state()
        adapter.reset()
        task = BenchmarkTask(id="t1", prompt="test", ground_truth="answer")
        with pytest.raises(RuntimeError):
            adapter.execute_task(task)

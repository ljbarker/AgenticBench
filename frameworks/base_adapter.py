"""Base adapter interface for agent frameworks."""
from abc import ABC, abstractmethod
from typing import Any, Dict, List

from core.models import BenchmarkTask, TaskResult


class BaseAdapter(ABC):
    """Abstract base class for agent framework adapters."""

    @abstractmethod
    def initialize_agent(self, config: Dict[str, Any]) -> None:
        """Initialize the agent with given configuration."""

    @abstractmethod
    def execute_task(self, task: BenchmarkTask) -> TaskResult:
        """Execute a single benchmark task."""

    @abstractmethod
    def get_trace(self) -> List[Dict[str, Any]]:
        """Return execution trace for analysis."""

    @abstractmethod
    def reset(self) -> None:
        """Clear per-task state (trace, message history) between tasks.

        Must NOT destroy the agent or executor — those are reused across tasks
        within a trial.  Use teardown() to release them at the end of a trial.
        """

    def teardown(self) -> None:
        """Release agent resources at the end of a trial.

        Default implementation is a no-op.  Subclasses that hold expensive
        resources (LLM connections, executor threads, etc.) should override.
        """

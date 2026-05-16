"""Trivial baseline adapters for benchmark validity checking.

Per Zhu et al. (2025) "Best Practices for Agentic Benchmarks", every
benchmark should be validated against trivial baselines to confirm that
non-trivial performance is required to achieve high scores.

Three baselines:
- ``empty``: always returns empty string (tests floor performance)
- ``random``: returns a random plausible-looking answer
- ``constant``: always returns a fixed string (tests label bias)
"""
from __future__ import annotations

import random
import time
from typing import Any, Dict, List

from .base_adapter import BaseAdapter
from core.models import BenchmarkTask, TaskResult


class EmptyBaselineAdapter(BaseAdapter):
    """Always returns an empty string. Tests benchmark floor."""

    def __init__(self) -> None:
        self._config: Dict[str, Any] = {}

    def initialize_agent(self, config: Dict[str, Any]) -> None:
        self._config = config

    def execute_task(self, task: BenchmarkTask) -> TaskResult:
        return TaskResult(
            task_id=task.id,
            output="",
            success=False,
            score=0.0,
            num_turns=1,
            trace=[],
            latency=0.001,
            tokens=0,
            tool_calls=0,
        )

    def get_trace(self) -> List[Dict[str, Any]]:
        return []

    def reset(self) -> None:
        pass

    def teardown(self) -> None:
        pass


class RandomBaselineAdapter(BaseAdapter):
    """Returns a random plausible-looking answer. Tests chance performance."""

    _MATH_ANSWERS = [
        "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10",
        "1/2", "1/3", "2/3", "1/4", "3/4", "pi", "e",
        "-1", "-2", "100", "42", "12", "24",
    ]
    _QA_ANSWERS = [
        "yes", "no", "1", "2", "3", "United States", "France", "Germany",
        "London", "Paris", "New York", "1990", "2000", "2010",
    ]

    def __init__(self, seed: int = 42) -> None:
        self._rng = random.Random(seed)
        self._config: Dict[str, Any] = {}

    def initialize_agent(self, config: Dict[str, Any]) -> None:
        self._config = config

    def execute_task(self, task: BenchmarkTask) -> TaskResult:
        # Pick a random answer pool based on benchmark type
        if any(kw in task.prompt.lower() for kw in ["math", "solve", "calculate", "equation"]):
            answer = self._rng.choice(self._MATH_ANSWERS)
            output = f"[ANSWER] {answer}"
        elif "code" in task.prompt.lower() or "function" in task.prompt.lower():
            output = "```python\n    return None\n```"
        else:
            answer = self._rng.choice(self._QA_ANSWERS)
            output = f"[ANSWER] {answer}"

        return TaskResult(
            task_id=task.id,
            output=output,
            success=False,
            score=0.0,
            num_turns=1,
            trace=[],
            latency=0.001,
            tokens=len(output) // 4,
            tool_calls=0,
        )

    def get_trace(self) -> List[Dict[str, Any]]:
        return []

    def reset(self) -> None:
        pass

    def teardown(self) -> None:
        pass

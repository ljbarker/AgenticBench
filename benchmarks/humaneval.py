"""HumanEval code generation benchmark."""
from __future__ import annotations

import json
import re
import textwrap
import threading
from typing import Any, List, Optional

from .base_benchmark import BaseBenchmark
from core.models import BenchmarkTask

_EXEC_TIMEOUT_SECONDS = 15


def _exec_with_timeout(code: str, test: str, timeout: int = _EXEC_TIMEOUT_SECONDS) -> tuple[bool, Optional[str]]:
    """Execute *code* then *test* in a shared namespace, with a timeout.

    Returns (passed, error_message).
    Uses a daemon thread so it works on all platforms (no SIGALRM on Windows).
    """
    result: list = [False, None]

    def _run() -> None:
        try:
            ns: dict = {}
            exec(code, ns)   # noqa: S102
            exec(test, ns)   # noqa: S102
            result[0] = True
        except Exception as exc:
            result[1] = str(exc)

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    t.join(timeout)
    if t.is_alive():
        return False, "Execution timed out"
    return result[0], result[1]


class HumanEvalBenchmark(BaseBenchmark):
    """Code generation benchmark (Chen et al. 2021)."""

    benchmark_name = "humaneval"

    def _load_tasks(self) -> List[BenchmarkTask]:
        tasks: List[BenchmarkTask] = []
        try:
            data_file = self.resolve_data_file(
                f"humaneval_{self.subset}.jsonl",
                "humaneval_test.jsonl",
                "HumanEval.jsonl",
            )
        except FileNotFoundError:
            return tasks

        with data_file.open("r", encoding="utf-8") as handle:
            for index, line in enumerate(handle):
                item = json.loads(line)
                tasks.append(
                    BenchmarkTask(
                        id=item.get("task_id", str(index)),
                        prompt=self._format_prompt(item),
                        ground_truth={
                            "test": item.get("test", ""),
                            "entry_point": item.get("entry_point"),
                            "prompt": item.get("prompt", ""),
                        },
                        tools=[],  # No tools needed for code generation
                        metadata={"source": "HumanEval"},
                    )
                )
        return tasks

    def _format_prompt(self, item: dict) -> str:
        func_prompt = item.get("prompt", "")
        return (
            "Complete the following Python function. "
            "Return ONLY the implementation (no explanation needed).\n\n"
            f"```python\n{func_prompt}```\n\n"
            "Provide your complete implementation in a Python code block:\n"
            "```python\n<your implementation here>\n```"
        )

    def normalize_prediction(self, prediction: str) -> str:
        """Extract Python code from model output."""
        # 1. [CODE] tag followed by fenced block
        match = re.search(
            r"\[CODE\]\s*```python\s*(.+?)```",
            prediction, re.DOTALL | re.IGNORECASE
        )
        if match:
            return self._clean_code(match.group(1))

        # 2. Any fenced python block
        fenced = re.findall(r"```python\s*(.+?)```", prediction, re.DOTALL | re.IGNORECASE)
        if fenced:
            # Take the longest block (most likely the full implementation)
            return self._clean_code(max(fenced, key=len))

        # 3. Any fenced block (no language tag)
        fenced_any = re.findall(r"```\s*(.+?)```", prediction, re.DOTALL)
        if fenced_any:
            return self._clean_code(max(fenced_any, key=len))

        # 4. Raw code — strip prose and return what looks like Python
        return self._clean_code(prediction)

    def _clean_code(self, code: str) -> str:
        """Clean extracted code: dedent, strip markdown artifacts."""
        code = code.strip()
        # Remove leading/trailing markdown fences if any slipped through
        code = re.sub(r"^```\w*\n?", "", code)
        code = re.sub(r"\n?```$", "", code)
        # Dedent
        code = textwrap.dedent(code)
        return code.strip()

    def evaluate(self, prediction: str, ground_truth: dict) -> float:
        """Execute the predicted code against the test suite."""
        test_code = ground_truth.get("test", "")
        entry_point = ground_truth.get("entry_point", "")
        func_prompt = ground_truth.get("prompt", "")

        if not test_code:
            return 0.0

        # Build the full code to execute:
        # function_prompt (signature + docstring) + prediction (body) + tests
        # If prediction already contains the full function definition, use it directly.
        if re.search(r"^\s*def\s+", prediction, re.MULTILINE):
            full_code = prediction
        else:
            # Prediction is just the body — prepend the prompt
            full_code = func_prompt + "\n" + prediction

        passed, error = _exec_with_timeout(full_code, test_code, timeout=_EXEC_TIMEOUT_SECONDS)
        return 1.0 if passed else 0.0

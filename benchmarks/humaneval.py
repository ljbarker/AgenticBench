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

    Each invocation gets its own isolated namespace so concurrent calls (e.g.
    from multiple tasks running in the same process) cannot interfere.
    """
    # Use a list so the inner function can write to it from a different thread.
    result: list = [False, None]

    def _run() -> None:
        try:
            ns: dict = {}
            exec(compile(code, "<solution>", "exec"), ns)   # noqa: S102
            exec(compile(test, "<tests>", "exec"), ns)      # noqa: S102
            result[0] = True
        except Exception as exc:
            result[1] = str(exc)

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    t.join(timeout)
    if t.is_alive():
        # Thread is still running (infinite loop, very slow code, etc.).
        # We cannot kill it, but daemon=True ensures it won't block process exit.
        # Return failure immediately — do NOT read result[] as the thread may
        # still be writing to it.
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
            "Return ONLY the complete function implementation.\n\n"
            f"```python\n{func_prompt}```\n\n"
            "Provide your complete implementation after the [CODE] tag:\n\n"
            "[CODE]\n"
            "```python\n"
            "# your implementation here\n"
            "```\n\n"
            "Important: your code block must contain the complete function definition "
            "(starting with `def`). Do not include test cases or example usage."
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

        # Guard: empty or whitespace-only prediction is always 0.0
        if not prediction or not prediction.strip():
            return 0.0

        # Guard: prediction must contain a function definition to be valid.
        # A response with no `def` keyword cannot implement the required function.
        if not re.search(r"^\s*def\s+", prediction, re.MULTILINE):
            # Try prepending the prompt signature — but only if prediction has
            # actual code content (not just whitespace/comments)
            code_content = re.sub(r"#[^\n]*", "", prediction).strip()
            if not code_content:
                return 0.0
            full_code = func_prompt + "\n" + prediction
        else:
            full_code = prediction

        # Guard: the function being tested must actually be defined in the code.
        # This catches cases where the model returns unrelated code.
        if entry_point and not re.search(
            rf"def\s+{re.escape(entry_point)}\s*\(", full_code
        ):
            return 0.0

        passed, error = _exec_with_timeout(full_code, test_code, timeout=_EXEC_TIMEOUT_SECONDS)
        return 1.0 if passed else 0.0

"""HumanEval code generation benchmark."""
import json
import re
import threading
from typing import Any, List

from .base_benchmark import BaseBenchmark
from core.models import BenchmarkTask

_EXEC_TIMEOUT_SECONDS = 10


def _exec_with_timeout(code: str, test: str, timeout: int = _EXEC_TIMEOUT_SECONDS) -> bool:
    """Execute *code* then *test* in a shared namespace, with a timeout.

    Returns True if both execute without raising, False otherwise.
    Uses a daemon thread so it works on all platforms (no SIGALRM on Windows).
    """
    result: List[Any] = [False, None]  # [success, exception]

    def _run() -> None:
        try:
            ns: dict = {}
            exec(code, ns)   # noqa: S102
            exec(test, ns)   # noqa: S102
            result[0] = True
        except Exception as exc:
            result[1] = exc

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    t.join(timeout)
    if t.is_alive():
        # Thread is still running — timed out
        return False
    return result[0]


class HumanEvalBenchmark(BaseBenchmark):
    """Code generation benchmark."""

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
                        },
                        tools=["python_executor"],
                        metadata={"source": "HumanEval"},
                    )
                )
        return tasks

    def _format_prompt(self, item: dict) -> str:
        return (
            "Complete the following Python function.\n\n"
            f"{item.get('prompt', '')}\n\n"
            "Return only the implementation and finish with a fenced Python block after '[CODE]'."
        )

    def normalize_prediction(self, prediction: str) -> str:
        match = re.search(r"\[CODE\]\s*```python\s*(.+?)```", prediction, re.DOTALL | re.IGNORECASE)
        if match:
            return match.group(1).strip()
        fenced = re.search(r"```python\s*(.+?)```", prediction, re.DOTALL | re.IGNORECASE)
        if fenced:
            return fenced.group(1).strip()
        return prediction.strip()

    def evaluate(self, prediction: str, ground_truth: dict) -> float:
        try:
            passed = _exec_with_timeout(
                prediction,
                ground_truth.get("test", ""),
                timeout=_EXEC_TIMEOUT_SECONDS,
            )
            return 1.0 if passed else 0.0
        except Exception:
            return 0.0

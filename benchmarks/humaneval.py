"""HumanEval code generation benchmark."""
import json
import re
from typing import List

from .base_benchmark import BaseBenchmark
from core.models import BenchmarkTask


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
            exec_globals = {}
            exec(prediction, exec_globals)
            exec(ground_truth.get("test", ""), exec_globals)
            return 1.0
        except Exception:
            return 0.0

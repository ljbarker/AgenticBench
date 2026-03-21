"""MATH mathematical reasoning benchmark."""
import json
import re
from typing import List

from .base_benchmark import BaseBenchmark
from core.models import BenchmarkTask


class MATHBenchmark(BaseBenchmark):
    """Mathematical reasoning benchmark."""

    benchmark_name = "math"

    def _load_tasks(self) -> List[BenchmarkTask]:
        tasks: List[BenchmarkTask] = []
        try:
            data_file = self.resolve_data_file(
                f"math_{self.subset}.jsonl",
                "math_test.jsonl",
            )
        except FileNotFoundError:
            return tasks

        with data_file.open("r", encoding="utf-8") as handle:
            for index, line in enumerate(handle):
                item = json.loads(line)
                tasks.append(
                    BenchmarkTask(
                        id=item.get("id", str(index)),
                        prompt=self._format_prompt(item["problem"]),
                        ground_truth=item["solution"],
                        difficulty=item.get("level"),
                        tools=["python_calculator"],
                        metadata={"source": "MATH"},
                    )
                )
        return tasks

    def _format_prompt(self, problem: str) -> str:
        return (
            "Solve the following mathematical reasoning problem.\n\n"
            f"{problem}\n\n"
            "Show your reasoning if needed and finish with '[ANSWER] <final answer>'."
        )

    def normalize_prediction(self, prediction: str) -> str:
        match = re.search(r"\[ANSWER\]\s*(.+)", prediction, re.IGNORECASE | re.DOTALL)
        if match:
            prediction = match.group(1)
        return self._normalize_answer(prediction)

    def evaluate(self, prediction: str, ground_truth: str) -> float:
        return 1.0 if prediction == self._normalize_answer(ground_truth) else 0.0

    def _normalize_answer(self, answer: str) -> str:
        return answer.replace(" ", "").replace("$", "").strip().lower()

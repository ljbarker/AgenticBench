"""HotpotQA multi-hop question answering benchmark."""
import json
import re
from typing import List

from .base_benchmark import BaseBenchmark
from core.models import BenchmarkTask


class HotpotQABenchmark(BaseBenchmark):
    """Multi-hop question answering benchmark."""

    benchmark_name = "hotpotqa"

    def _load_tasks(self) -> List[BenchmarkTask]:
        tasks: List[BenchmarkTask] = []
        try:
            data_file = self.resolve_data_file(
                f"hotpotqa_{self.subset}.json",
                "hotpotqa_test.json",
                "hotpot_dev_distractor_v1.json",
            )
            with data_file.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
        except FileNotFoundError:
            return tasks

        for index, item in enumerate(data):
            tasks.append(
                BenchmarkTask(
                    id=item.get("_id", str(index)),
                    prompt=self._format_prompt(item["question"]),
                    ground_truth=item["answer"],
                    context=item.get("supporting_facts", []),
                    tools=["wikipedia_search", "wikipedia_lookup"],
                    metadata={"source": "HotpotQA"},
                )
            )
        return tasks

    def _format_prompt(self, question: str) -> str:
        return (
            "Answer the following multi-hop question.\n\n"
            f"Question: {question}\n\n"
            "If you use tools, explain briefly and finish with '[ANSWER] <final answer>'."
        )

    def normalize_prediction(self, prediction: str) -> str:
        match = re.search(r"\[ANSWER\]\s*(.+)", prediction, re.IGNORECASE | re.DOTALL)
        if match:
            return match.group(1).strip()
        lines = [line.strip() for line in prediction.splitlines() if line.strip()]
        return lines[-1] if lines else ""

    def evaluate(self, prediction: str, ground_truth: str) -> float:
        pred_answer = prediction.lower().strip()
        truth_answer = ground_truth.lower().strip()
        if pred_answer == truth_answer:
            return 1.0
        return self._compute_f1(pred_answer, truth_answer)

    def _compute_f1(self, prediction: str, ground_truth: str) -> float:
        pred_tokens = prediction.split()
        truth_tokens = ground_truth.split()
        if not pred_tokens or not truth_tokens:
            return 0.0

        pred_counts = {}
        for token in pred_tokens:
            pred_counts[token] = pred_counts.get(token, 0) + 1

        truth_counts = {}
        for token in truth_tokens:
            truth_counts[token] = truth_counts.get(token, 0) + 1

        common = 0
        for token, count in pred_counts.items():
            common += min(count, truth_counts.get(token, 0))

        if common == 0:
            return 0.0

        precision = common / len(pred_tokens)
        recall = common / len(truth_tokens)
        return 2 * precision * recall / (precision + recall)

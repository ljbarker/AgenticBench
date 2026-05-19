"""2WikiMultihopQA multi-hop question answering benchmark."""
from __future__ import annotations

import json
import re
import string
from typing import Any, List

from .base_benchmark import BaseBenchmark
from core.models import BenchmarkTask


class TwoWikiMultihopQABenchmark(BaseBenchmark):
    """Multi-hop QA benchmark (Ho et al. 2020).

    Requires chaining information across multiple Wikipedia articles to answer
    bridge, comparison, inference, and compositional questions.
    """

    benchmark_name = "2wikimultihop"

    def _load_tasks(self) -> List[BenchmarkTask]:
        tasks: List[BenchmarkTask] = []
        try:
            data_file = self.resolve_data_file(
                f"2wikimultihop_{self.subset}.json",
                "2wikimultihop_test.json",
                f"2wikimultihopqa_{self.subset}.json",
                "2wikimultihopqa_test.json",
            )
        except FileNotFoundError:
            return tasks

        with data_file.open("r", encoding="utf-8") as handle:
            data = json.load(handle)

        for index, item in enumerate(data):
            tasks.append(
                BenchmarkTask(
                    id=item.get("_id", str(index)),
                    prompt=self._format_prompt(item["question"]),
                    ground_truth=item["answer"],
                    tools=["wikipedia_search", "wikipedia_lookup"],
                    metadata={
                        "source": "2WikiMultihopQA",
                        "type": item.get("type", ""),
                    },
                )
            )
        return tasks

    # ------------------------------------------------------------------
    # Prompt
    # ------------------------------------------------------------------

    def _format_prompt(self, question: str) -> str:
        return (
            "Answer the following multi-hop question by searching Wikipedia.\n\n"
            f"Question: {question}\n\n"
            "Strategy:\n"
            "1. Identify the key entities in the question.\n"
            "2. Use wikipedia_search to find information about each entity.\n"
            "3. Use wikipedia_lookup for specific article titles you identify.\n"
            "4. Chain the information to answer the question.\n"
            "5. End your response with exactly:\n"
            "   [ANSWER] <your concise answer>\n\n"
            "Your answer should be a specific word, name, date, or short phrase — "
            "not a full sentence. Examples:\n"
            "  [ANSWER] 1969\n"
            "  [ANSWER] Albert Einstein\n"
            "  [ANSWER] yes\n"
            "  [ANSWER] Harvard University"
        )

    # ------------------------------------------------------------------
    # Normalisation
    # ------------------------------------------------------------------

    def normalize_prediction(self, prediction: str) -> str:
        """Extract the answer from model output (same logic as HotpotQA)."""
        # 1. [ANSWER] tag
        match = re.search(r"\[ANSWER\]\s*(.+?)(?:\n|$)", prediction, re.IGNORECASE)
        if match:
            return match.group(1).strip()

        # 2. "the answer is X" pattern
        ans_match = re.search(
            r"(?:the\s+)?(?:final\s+)?answer\s+is\s*[:\s]\s*(.+?)(?:\.|$)",
            prediction, re.IGNORECASE,
        )
        if ans_match:
            return ans_match.group(1).strip()

        # 3. Last non-empty line — only if it looks like a short factual answer
        lines = [line.strip() for line in prediction.splitlines() if line.strip()]
        if lines:
            last = lines[-1]
            _PROSE_ENDINGS = re.compile(
                r'\b(hope|help|know|need|information|question|please|sorry|unfortunately|however|therefore|thus|hence)\b',
                re.I
            )
            if len(last) < 80 and not last.endswith("?") and not _PROSE_ENDINGS.search(last):
                return last
        return ""

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def _normalize_answer(self, s: str) -> str:
        """Lowercase, strip punctuation and articles (SQuAD-style)."""
        s = s.lower().strip()
        s = re.sub(r"\b(a|an|the)\b", " ", s)
        s = s.translate(str.maketrans("", "", string.punctuation))
        s = " ".join(s.split())
        return s

    def _token_f1(self, prediction: str, ground_truth: str) -> float:
        """Compute token-level F1 between prediction and ground truth."""
        pred_tokens = prediction.split()
        gt_tokens = ground_truth.split()

        if not pred_tokens or not gt_tokens:
            return 0.0

        pred_counts: dict[str, int] = {}
        for t in pred_tokens:
            pred_counts[t] = pred_counts.get(t, 0) + 1

        gt_counts: dict[str, int] = {}
        for t in gt_tokens:
            gt_counts[t] = gt_counts.get(t, 0) + 1

        common = sum(min(pred_counts.get(t, 0), gt_counts[t]) for t in gt_counts)

        if common == 0:
            return 0.0

        precision = common / len(pred_tokens)
        recall = common / len(gt_tokens)
        return 2 * precision * recall / (precision + recall)

    def evaluate(self, prediction: str, ground_truth: Any) -> float:
        """Compute exact match and token-level F1 (SQuAD-style)."""
        pred = self._normalize_answer(str(prediction))
        gt = self._normalize_answer(str(ground_truth))

        if pred == gt:
            return 1.0

        return self._token_f1(pred, gt)

"""HotpotQA multi-hop question answering benchmark."""
from __future__ import annotations

import json
import re
import string
from typing import List

from .base_benchmark import BaseBenchmark
from core.models import BenchmarkTask


class HotpotQABenchmark(BaseBenchmark):
    """Multi-hop question answering benchmark (Yang et al. 2018)."""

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
                    metadata={
                        "source": "HotpotQA",
                        "type": item.get("type", ""),
                        "level": item.get("level", ""),
                    },
                )
            )
        return tasks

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

    def normalize_prediction(self, prediction: str) -> str:
        """Extract the answer from model output (preserves original case)."""
        # 1. [ANSWER] tag
        match = re.search(r"\[ANSWER\]\s*(.+?)(?:\n|$)", prediction, re.IGNORECASE)
        if match:
            return match.group(1).strip()

        # 2. "the answer is X" pattern
        ans_match = re.search(
            r"(?:the\s+)?(?:final\s+)?answer\s+is\s*[:\s]\s*(.+?)(?:\.|$)",
            prediction, re.IGNORECASE
        )
        if ans_match:
            return ans_match.group(1).strip()

        # 3. Last non-empty line — only if it looks like a short factual answer,
        # not a prose sentence. Prose endings like "I hope this helps!" or
        # "Let me know if you need more information." should not be used.
        lines = [l.strip() for l in prediction.splitlines() if l.strip()]
        if lines:
            last = lines[-1]
            # Accept as answer only if: short (< 80 chars) and doesn't end with
            # a question mark or look like a full sentence with a verb.
            _PROSE_ENDINGS = re.compile(
                r'\b(hope|help|know|need|information|question|please|sorry|unfortunately|however|therefore|thus|hence)\b',
                re.I
            )
            if len(last) < 80 and not last.endswith("?") and not _PROSE_ENDINGS.search(last):
                return last
        return ""

    def _normalize_answer(self, s: str) -> str:
        """Lowercase, strip punctuation and articles (SQuAD-style normalization).
        Used internally by evaluate() only.
        """
        s = s.lower().strip()
        # Remove articles
        s = re.sub(r"\b(a|an|the)\b", " ", s)
        # Remove punctuation
        s = s.translate(str.maketrans("", "", string.punctuation))
        # Collapse whitespace
        s = " ".join(s.split())
        return s

    def evaluate(self, prediction: str, ground_truth: str) -> float:
        """Compute exact match and token-level F1 (SQuAD-style)."""
        pred = self._normalize_answer(prediction)
        gt = self._normalize_answer(ground_truth)

        # Exact match
        if pred == gt:
            return 1.0

        # Token F1
        return self._token_f1(pred, gt)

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

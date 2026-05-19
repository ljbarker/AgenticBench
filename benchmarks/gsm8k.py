"""GSM8K grade-school math benchmark (Cobbe et al. 2021).

Tests multi-step arithmetic reasoning. Each problem requires 2-8 reasoning
steps and produces a numeric answer. Ground truth answers are integers.
"""
from __future__ import annotations

import json
import re
from fractions import Fraction
from typing import List, Optional

from .base_benchmark import BaseBenchmark
from core.models import BenchmarkTask


class GSM8KBenchmark(BaseBenchmark):
    """Grade-school math benchmark (Cobbe et al. 2021).

    Data format: JSONL with fields ``question`` and ``answer``.
    The answer field contains a chain-of-thought solution ending with
    ``#### <integer>`` — we extract the integer as ground truth.
    """

    benchmark_name = "gsm8k"

    def _load_tasks(self) -> List[BenchmarkTask]:
        tasks: List[BenchmarkTask] = []
        try:
            data_file = self.resolve_data_file(
                f"gsm8k_{self.subset}.jsonl",
                "gsm8k_test.jsonl",
                "test.jsonl",
            )
        except FileNotFoundError:
            return tasks

        with data_file.open("r", encoding="utf-8") as handle:
            for index, line in enumerate(handle):
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                question = item.get("question", "")
                answer_raw = item.get("answer", "")
                # Extract the numeric answer after ####
                gt = self._extract_gt(answer_raw)
                tasks.append(
                    BenchmarkTask(
                        id=item.get("id", str(index)),
                        prompt=self._format_prompt(question),
                        ground_truth=gt,
                        tools=["python_calculator"],
                        metadata={"source": "GSM8K", "answer_raw": answer_raw},
                    )
                )
        return tasks

    def _extract_gt(self, answer_raw: str) -> str:
        """Extract the numeric answer after #### in the solution string."""
        m = re.search(r"####\s*([\d,\-\.]+)", answer_raw)
        if m:
            return m.group(1).replace(",", "").strip()
        # Fallback: last number in the string
        nums = re.findall(r"-?\d+(?:\.\d+)?", answer_raw)
        return nums[-1] if nums else answer_raw.strip()

    def _format_prompt(self, question: str) -> str:
        return (
            "Solve the following math word problem step by step.\n\n"
            f"Problem: {question}\n\n"
            "Work through the problem carefully, showing each step.\n"
            "Use the python_calculator tool for arithmetic if needed.\n"
            "On the LAST LINE write ONLY:\n"
            "[ANSWER] <your numeric answer>\n\n"
            "Example: [ANSWER] 42"
        )

    def normalize_prediction(self, prediction: str) -> str:
        """Extract and normalize the numeric answer."""
        if not prediction or not prediction.strip():
            return ""

        # 1. [ANSWER] tag — accept digits, commas, decimals, fractions, dollar signs
        m = re.search(r"\[ANSWER\]\s*\$?([\d,\-\.\s/]+)", prediction, re.IGNORECASE)
        if m:
            return self._normalize_number(m.group(1))

        # 2. "the answer is X" / "= X"
        m2 = re.search(
            r"(?:the\s+)?(?:final\s+)?answer\s+is\s*[:\s=]\s*\$?([\d,\-\.]+)",
            prediction, re.IGNORECASE
        )
        if m2:
            return self._normalize_number(m2.group(1))

        # 3. #### pattern (model may mimic training format)
        m3 = re.search(r"####\s*\$?([\d,\-\.]+)", prediction)
        if m3:
            return self._normalize_number(m3.group(1))

        # 4. Last number in the response (last resort — avoids picking up
        # intermediate calculation numbers by taking the final one)
        nums = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", prediction)
        if nums:
            return self._normalize_number(nums[-1])

        return ""

    def _normalize_number(self, s: str) -> str:
        """Normalize a number string: remove commas, strip whitespace."""
        s = s.strip().replace(",", "")
        # Try to convert to int if it's a whole number
        try:
            f = float(s)
            if f == int(f):
                return str(int(f))
            return str(f)
        except (ValueError, OverflowError):
            return s

    def evaluate(self, prediction: str, ground_truth: str) -> float:
        """Exact numeric match (GSM8K answers are always integers)."""
        pred = self._normalize_number(prediction)
        gt = self._normalize_number(ground_truth)

        if pred == gt:
            return 1.0

        # Numeric comparison with tolerance
        try:
            pred_f = float(pred)
            gt_f = float(gt)
            if gt_f == 0:
                return 1.0 if abs(pred_f) < 1e-9 else 0.0
            return 1.0 if abs(pred_f - gt_f) / (abs(gt_f) + 1e-12) < 1e-6 else 0.0
        except (ValueError, TypeError):
            return 0.0

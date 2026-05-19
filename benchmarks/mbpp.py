"""MBPP (Mostly Basic Python Problems) code generation benchmark."""
from __future__ import annotations

import json
import re
import textwrap
from typing import Any, List

from .base_benchmark import BaseBenchmark
from .humaneval import _exec_with_timeout
from core.models import BenchmarkTask


class MBPPBenchmark(BaseBenchmark):
    """Code generation benchmark from Google Research (Austin et al. 2021).

    Each task provides a natural-language problem description and a set of
    assert-based test cases.  The model must produce a Python function that
    passes all tests.
    """

    benchmark_name = "mbpp"

    def _load_tasks(self) -> List[BenchmarkTask]:
        tasks: List[BenchmarkTask] = []
        try:
            data_file = self.resolve_data_file(
                f"mbpp_{self.subset}.jsonl",
                "mbpp_test.jsonl",
            )
        except FileNotFoundError:
            return tasks

        with data_file.open("r", encoding="utf-8") as handle:
            for index, line in enumerate(handle):
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                tasks.append(
                    BenchmarkTask(
                        id=str(item.get("task_id", index)),
                        prompt=self._format_prompt(item),
                        ground_truth=self._build_ground_truth(item),
                        tools=[],
                        metadata={"source": "MBPP"},
                    )
                )
        return tasks

    # ------------------------------------------------------------------
    # Prompt
    # ------------------------------------------------------------------

    def _format_prompt(self, item: dict) -> str:
        text = item.get("text", "")
        test_list: list[str] = item.get("test_list", [])
        tests_block = "\n".join(test_list)
        return (
            "Implement the following Python function.\n\n"
            f"Problem: {text}\n\n"
            "Your function must pass these test cases:\n"
            f"```python\n{tests_block}\n```\n\n"
            "Provide your complete implementation after the [CODE] tag:\n\n"
            "[CODE]\n"
            "```python\n"
            "# your implementation here\n"
            "```\n\n"
            "Important: your code block must contain the complete function definition "
            "(starting with `def`). Do not include test cases or example usage."
        )

    # ------------------------------------------------------------------
    # Ground truth
    # ------------------------------------------------------------------

    def _build_ground_truth(self, item: dict) -> dict:
        code = item.get("code", "")
        test_list: list[str] = item.get("test_list", [])

        # Extract the primary function name from the reference solution
        entry_point: str = ""
        match = re.search(r"def\s+(\w+)\s*\(", code)
        if match:
            entry_point = match.group(1)

        return {
            "code": code,
            "test_list": test_list,
            "entry_point": entry_point,
        }

    # ------------------------------------------------------------------
    # Normalisation
    # ------------------------------------------------------------------

    def normalize_prediction(self, prediction: str) -> str:
        """Extract Python code from model output (same logic as HumanEval)."""
        # 1. [CODE] tag followed by fenced block
        match = re.search(
            r"\[CODE\]\s*```python\s*(.+?)```",
            prediction, re.DOTALL | re.IGNORECASE,
        )
        if match:
            return self._clean_code(match.group(1))

        # 2. Any fenced python block
        fenced = re.findall(r"```python\s*(.+?)```", prediction, re.DOTALL | re.IGNORECASE)
        if fenced:
            return self._clean_code(max(fenced, key=len))

        # 3. Any fenced block (no language tag)
        fenced_any = re.findall(r"```\s*(.+?)```", prediction, re.DOTALL)
        if fenced_any:
            return self._clean_code(max(fenced_any, key=len))

        # 4. Raw text fallback
        return self._clean_code(prediction)

    def _clean_code(self, code: str) -> str:
        code = code.strip()
        code = re.sub(r"^```\w*\n?", "", code)
        code = re.sub(r"\n?```$", "", code)
        code = textwrap.dedent(code)
        return code.strip()

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate(self, prediction: str, ground_truth: Any) -> float:
        """Execute prediction against all test_list assert statements."""
        if not isinstance(ground_truth, dict):
            return 0.0

        test_list: list[str] = ground_truth.get("test_list", [])
        if not test_list:
            return 0.0

        # Guard: empty prediction
        if not prediction or not prediction.strip():
            return 0.0

        # Guard: prediction must contain a function definition
        if not re.search(r"^\s*def\s+", prediction, re.MULTILINE):
            return 0.0

        # Guard: the expected function must be defined (same as HumanEval).
        # Prevents a model from defining an unrelated function that happens to
        # satisfy the asserts by side-effect.
        entry_point = ground_truth.get("entry_point", "")
        if entry_point and not re.search(
            rf"def\s+{re.escape(entry_point)}\s*\(", prediction
        ):
            return 0.0

        # Join all assert statements into a single test block
        test_code = "\n".join(test_list)

        passed, _error = _exec_with_timeout(prediction, test_code)
        return 1.0 if passed else 0.0

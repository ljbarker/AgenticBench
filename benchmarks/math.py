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
        """Extract and normalize the predicted answer."""
        match = re.search(r"\[ANSWER\]\s*(.+)", prediction, re.IGNORECASE | re.DOTALL)
        if match:
            prediction = match.group(1)
        return self._normalize_answer(prediction)

    def evaluate(self, prediction: str, ground_truth: str) -> float:
        """Compare normalized prediction against the ground-truth answer.

        The ground_truth field in the MATH dataset is the full solution string
        (e.g. "The answer is $\\frac{3}{4}$").  We extract the final answer
        from it (preferring \\boxed{} notation) before comparing.

        If no structured answer can be extracted (e.g. the ground truth is
        already a bare answer string), we fall back to normalizing it directly.
        """
        normalized_pred = self._normalize_answer(prediction)

        # Try to extract a structured answer from the solution
        extracted = self._extract_answer_from_solution(ground_truth)
        normalized_gt_extracted = self._normalize_answer(extracted)
        if normalized_pred == normalized_gt_extracted:
            return 1.0

        # Also try comparing directly against the normalized ground truth
        # (handles cases where ground_truth is already a bare answer)
        normalized_gt_direct = self._normalize_answer(ground_truth)
        if normalized_pred == normalized_gt_direct:
            return 1.0

        return 0.0

    # ---------------------------------------------------------------------- #
    # Helpers                                                                  #
    # ---------------------------------------------------------------------- #

    def _extract_answer_from_solution(self, solution: str) -> str:
        r"""Extract the final answer from a MATH solution string.

        Tries, in order:
        1. Last ``\boxed{...}`` expression (standard MATH format)
        2. Text after the last ``=`` on the last non-empty line
        3. The full solution string (fallback — will rarely match)
        """
        # 1. \boxed{...} — handles nested braces
        boxed = self._extract_boxed(solution)
        if boxed is not None:
            return boxed

        # 2. Last line, text after final "="
        lines = [l.strip() for l in solution.splitlines() if l.strip()]
        if lines:
            last = lines[-1]
            if "=" in last:
                return last.split("=")[-1].strip()
            return last

        return solution

    def _extract_boxed(self, text: str) -> str | None:
        r"""Return the content of the last ``\boxed{...}`` in *text*, or None."""
        # Find all \boxed{ occurrences and extract the matching braced content
        results = []
        for m in re.finditer(r"\\boxed\{", text):
            start = m.end()
            depth = 1
            i = start
            while i < len(text) and depth > 0:
                if text[i] == "{":
                    depth += 1
                elif text[i] == "}":
                    depth -= 1
                i += 1
            if depth == 0:
                results.append(text[start : i - 1])
        return results[-1] if results else None

    def _normalize_answer(self, answer: str) -> str:
        """Normalize an answer string for comparison.

        Strips:
        - All Unicode whitespace (spaces, tabs, newlines, form-feeds, etc.)
        - Dollar signs (LaTeX math delimiters)
        - ASCII control characters (0x00–0x1F, 0x7F) that are not meaningful
          in mathematical answers
        Then lowercases the result.
        """
        import re as _re
        # Remove ASCII control characters (except those already caught by \s)
        answer = _re.sub(r"[\x00-\x1f\x7f]", "", answer)
        # Remove all remaining whitespace and dollar signs
        answer = _re.sub(r"\s+", "", answer).replace("$", "")
        return answer.strip().lower()

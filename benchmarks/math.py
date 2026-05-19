"""MATH mathematical reasoning benchmark."""
from __future__ import annotations

import json
import re
from fractions import Fraction
from typing import List, Optional

from .base_benchmark import BaseBenchmark
from core.models import BenchmarkTask


class MATHBenchmark(BaseBenchmark):
    """Mathematical reasoning benchmark (Hendrycks et al. 2021)."""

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
                        metadata={"source": "MATH", "type": item.get("type", "")},
                    )
                )
        return tasks

    def _format_prompt(self, problem: str) -> str:
        return (
            "Solve the following math problem. Show your work step by step.\n\n"
            f"Problem: {problem}\n\n"
            "Instructions:\n"
            "1. Work through the problem carefully.\n"
            "2. On the LAST LINE of your response, write ONLY:\n"
            "   [ANSWER] <your final answer>\n\n"
            "Examples of valid final lines:\n"
            "  [ANSWER] 42\n"
            "  [ANSWER] -3/4\n"
            "  [ANSWER] \\frac{3}{4}\n"
            "  [ANSWER] 2\\sqrt{3}\n"
            "  [ANSWER] \\frac{1}{2}\n\n"
            "Do NOT include units, explanations, or extra text after [ANSWER]."
        )

    def normalize_prediction(self, prediction: str) -> str:
        """Extract and normalize the predicted answer from model output.

        Tries multiple extraction strategies in priority order so that models
        which don't follow the [ANSWER] format exactly still get credit.
        """
        if not prediction or not prediction.strip():
            return ""

        # 1. [ANSWER] tag (preferred format)
        match = re.search(r"\[ANSWER\]\s*(.+?)(?:\n|$)", prediction, re.IGNORECASE)
        if match:
            return self._normalize_math(match.group(1).strip())

        # 2. \boxed{} in the output (model used LaTeX answer format)
        boxed = self._extract_boxed(prediction)
        if boxed:
            return self._normalize_math(boxed)

        # 3. "the answer is X" / "= X" at end of sentence
        ans_match = re.search(
            r"(?:the\s+)?(?:final\s+)?answer\s+is\s*[:\s=]\s*\$?([^$\n.]+)\$?",
            prediction, re.IGNORECASE
        )
        if ans_match:
            return self._normalize_math(ans_match.group(1).strip())

        # 4. "= X" at the end of the last math line (e.g. "... = 42")
        eq_match = re.search(r"=\s*\$?([^$\n=]+)\$?\s*$", prediction, re.MULTILINE)
        if eq_match:
            candidate = eq_match.group(1).strip()
            # Only use if it looks like a math answer (not a full sentence)
            if len(candidate) < 50 and not re.search(r'\b(the|is|are|was|were)\b', candidate, re.I):
                return self._normalize_math(candidate)

        # 5. Last non-empty line (last resort — only if it looks like a math expression)
        lines = [l.strip() for l in prediction.splitlines() if l.strip()]
        if lines:
            last = lines[-1]
            # Only use the last line if it looks like a math expression:
            # - short enough to be an answer (< 60 chars)
            # - doesn't look like prose (no common sentence words)
            # - contains at least one digit or math symbol
            _PROSE_WORDS = re.compile(r'\b(the|is|are|was|were|therefore|thus|so|hence|answer|result|equals|gives|yields|we|get|have|can|will|should|must|note|since|because|if|then|let|assume|given|find|solve|calculate|compute|show|prove|check|verify)\b', re.I)
            _HAS_MATH = re.compile(r'[\d\+\-\*/\^\\=\(\)\[\]\{\}]')
            if (len(last) < 60
                    and not _PROSE_WORDS.search(last)
                    and _HAS_MATH.search(last)):
                return self._normalize_math(last)
            # Try to extract a number/expression from the last line as a last resort
            num_match = re.search(r'(?<![a-zA-Z])(-?\d+(?:[./]\d+)?(?:\s*[+\-*/]\s*\d+)*)', last)
            if num_match:
                return self._normalize_math(num_match.group(0))

        return ""

    def evaluate(self, prediction: str, ground_truth: str) -> float:
        """Compare normalized prediction against the ground-truth answer."""
        # prediction is already normalized by normalize_prediction
        norm_pred = prediction  # already normalized by evaluate_task pipeline

        # Extract answer from the full solution string
        gt_answer = self._extract_answer_from_solution(ground_truth)
        norm_gt = self._normalize_math(gt_answer)

        if self._answers_equal(norm_pred, norm_gt):
            return 1.0

        return 0.0

    # ---------------------------------------------------------------------- #
    # Answer extraction                                                        #
    # ---------------------------------------------------------------------- #

    def _extract_answer_from_solution(self, solution: str) -> str:
        r"""Extract the final answer from a MATH solution string.

        Priority:
        1. Last ``\boxed{...}`` expression
        2. Text after the last ``=`` on the last non-empty line
        3. The full solution string (stripped of control characters)
        """
        boxed = self._extract_boxed(solution)
        if boxed is not None:
            return boxed

        # Strip control characters before splitting — form-feed (\x0c) and
        # other non-printable chars can create spurious empty "lines".
        clean = re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", " ", solution)
        lines = [l.strip() for l in clean.splitlines() if l.strip()]
        if lines:
            last = lines[-1]
            if "=" in last:
                return last.split("=")[-1].strip()
            return last

        return solution.strip()

    def _extract_boxed(self, text: str) -> Optional[str]:
        r"""Return the content of the last ``\boxed{...}`` in *text*, or None."""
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
                results.append(text[start: i - 1])
        return results[-1] if results else None

    # ---------------------------------------------------------------------- #
    # Normalisation and comparison                                             #
    # ---------------------------------------------------------------------- #

    def _normalize_math(self, answer: str) -> str:
        """Normalize a math answer string for robust comparison.

        Handles:
        - LaTeX fractions: \\frac{a}{b} → a/b
        - LaTeX sqrt: \\sqrt{x} → sqrt(x)
        - Whitespace, dollar signs, control chars
        - Trailing punctuation
        """
        s = answer.strip()

        # Remove surrounding $...$ or $$...$$
        s = re.sub(r"^\$\$(.+)\$\$$", r"\1", s, flags=re.DOTALL)
        s = re.sub(r"^\$(.+)\$$", r"\1", s, flags=re.DOTALL)

        # Convert \frac{a}{b} and \dfrac{a}{b} → (a)/(b)
        s = s.replace(r"\dfrac", r"\frac")
        s = s.replace(r"\tfrac", r"\frac")
        s = self._expand_fracs(s)

        # Convert \sqrt{x} → sqrt(x), \sqrt[n]{x} → x^(1/n)
        s = re.sub(r"\\sqrt\[(\d+)\]\{([^}]+)\}", r"(\2)^(1/\1)", s)
        s = re.sub(r"\\sqrt\{([^}]+)\}", r"sqrt(\1)", s)
        s = re.sub(r"\\sqrt\s+(\S+)", r"sqrt(\1)", s)

        # Preserve common math constants before stripping LaTeX commands
        s = s.replace(r"\pi", "pi")
        s = s.replace(r"\infty", "inf")
        s = s.replace(r"\alpha", "alpha")
        s = s.replace(r"\beta", "beta")
        s = s.replace(r"\gamma", "gamma")
        s = s.replace(r"\theta", "theta")
        s = s.replace(r"\phi", "phi")
        s = s.replace(r"\psi", "psi")
        s = s.replace(r"\omega", "omega")
        s = s.replace(r"\sigma", "sigma")
        s = s.replace(r"\mu", "mu")
        s = s.replace(r"\lambda", "lambda")
        s = s.replace(r"\epsilon", "epsilon")
        s = s.replace(r"\delta", "delta")

        # Remove LaTeX text commands: \text{...}, \mathrm{...}, etc.
        s = re.sub(r"\\(?:text|mathrm|mathbf|mathit|operatorname)\{([^}]*)\}", r"\1", s)

        # Remove remaining LaTeX commands (e.g. \cdot → *, \times → *)
        s = s.replace(r"\cdot", "*").replace(r"\times", "*")
        s = s.replace(r"\div", "/")
        # \pm is ambiguous — strip it so "±3" and "3" can match
        s = s.replace(r"\pm", "").replace("±", "")
        s = re.sub(r"\\[a-zA-Z]+", "", s)

        # Remove control chars, dollar signs, braces
        s = re.sub(r"[\x00-\x1f\x7f]", "", s)
        s = s.replace("$", "").replace("{", "").replace("}", "")

        # Collapse whitespace
        s = re.sub(r"\s+", "", s)

        # Remove trailing punctuation
        s = s.rstrip(".,;:")

        return s.lower()

    def _expand_fracs(self, s: str) -> str:
        r"""Recursively expand \frac{a}{b} → (a)/(b)."""
        pattern = re.compile(r"\\frac\{")
        while pattern.search(s):
            m = pattern.search(s)
            if not m:
                break
            # Extract numerator
            start = m.end()
            num, end_num = self._extract_braced(s, start)
            if end_num is None:
                break
            # Extract denominator
            if end_num >= len(s) or s[end_num] != "{":
                break
            den, end_den = self._extract_braced(s, end_num + 1)
            if end_den is None:
                break
            replacement = f"({num})/({den})"
            s = s[: m.start()] + replacement + s[end_den:]
        return s

    def _extract_braced(self, s: str, start: int):
        """Extract content of a {...} block starting at *start* (after the opening brace)."""
        depth = 1
        i = start
        while i < len(s) and depth > 0:
            if s[i] == "{":
                depth += 1
            elif s[i] == "}":
                depth -= 1
            i += 1
        if depth == 0:
            return s[start: i - 1], i
        return s[start:], None

    def _answers_equal(self, pred: str, gt: str) -> bool:
        """Return True if pred and gt represent the same mathematical value."""
        if pred == gt:
            return True
        if not pred or not gt:
            return False

        # Normalize spaces for comparison
        pred_ns = pred.replace(" ", "")
        gt_ns = gt.replace(" ", "")
        if pred_ns == gt_ns:
            return True

        # Try numeric comparison
        pred_num = self._to_number(pred_ns)
        gt_num = self._to_number(gt_ns)
        if pred_num is not None and gt_num is not None:
            if gt_num == 0:
                return abs(pred_num) < 1e-9
            return abs(pred_num - gt_num) / (abs(gt_num) + 1e-12) < 1e-6

        # Try fraction comparison
        pred_frac = self._to_fraction(pred_ns)
        gt_frac = self._to_fraction(gt_ns)
        if pred_frac is not None and gt_frac is not None:
            return pred_frac == gt_frac

        # Try evaluating symbolic expressions with math constants
        pred_eval = self._try_eval_symbolic(pred_ns)
        gt_eval = self._try_eval_symbolic(gt_ns)
        if pred_eval is not None and gt_eval is not None:
            if gt_eval == 0:
                return abs(pred_eval) < 1e-9
            return abs(pred_eval - gt_eval) / (abs(gt_eval) + 1e-12) < 1e-4

        return False

    def _try_eval_symbolic(self, s: str) -> float | None:
        """Try to evaluate a symbolic math expression like 'pi-2' or 'sqrt(3)/2'."""
        import math as _math
        _SAFE_NAMES = {
            "pi": _math.pi, "e": _math.e, "inf": _math.inf,
            "sqrt": _math.sqrt, "sin": _math.sin, "cos": _math.cos,
            "tan": _math.tan, "log": _math.log, "abs": abs,
            "floor": _math.floor, "ceil": _math.ceil,
        }
        try:
            # Replace ^ with ** for exponentiation
            expr = s.replace("^", "**")
            result = eval(expr, {"__builtins__": {}}, _SAFE_NAMES)  # noqa: S307
            return float(result)
        except Exception:
            return None

    def _to_number(self, s: str) -> Optional[float]:
        """Try to parse s as a float."""
        try:
            return float(s)
        except (ValueError, TypeError):
            pass
        # Handle expressions like "1/2", "3/4"
        if "/" in s and s.count("/") == 1:
            parts = s.split("/")
            try:
                return float(parts[0]) / float(parts[1])
            except (ValueError, ZeroDivisionError):
                pass
        return None

    def _to_fraction(self, s: str) -> Optional[Fraction]:
        """Try to parse s as an exact Fraction."""
        try:
            return Fraction(s)
        except (ValueError, ZeroDivisionError):
            pass
        # Handle (a)/(b) form from _normalize_math
        m = re.match(r"^\(([^)]+)\)/\(([^)]+)\)$", s)
        if m:
            try:
                return Fraction(m.group(1)) / Fraction(m.group(2))
            except (ValueError, ZeroDivisionError):
                pass
        return None

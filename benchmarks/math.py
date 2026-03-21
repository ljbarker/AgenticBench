"""MATH mathematical reasoning benchmark"""
import json
from typing import List
from .base_benchmark import BaseBenchmark
from core.models import BenchmarkTask

class MATHBenchmark(BaseBenchmark):
    """Mathematical reasoning benchmark"""
    
    def _load_tasks(self) -> List[BenchmarkTask]:
        """Load MATH dataset problems"""
        tasks = []
        
        try:
            with open(f"{self.data_path}/math_{self.subset}.jsonl", 'r') as f:
                for line in f:
                    item = json.loads(line)
                    task = BenchmarkTask(
                        id=item.get("id", str(len(tasks))),
                        prompt=self._format_prompt(item["problem"]),
                        ground_truth=item["solution"],
                        difficulty=item.get("level"),
                        tools=["python_calculator", "wolfram_alpha"]
                    )
                    tasks.append(task)
        except FileNotFoundError:
            print(f"Warning: MATH data file not found at {self.data_path}")
        
        return tasks
    
    def _format_prompt(self, problem: str) -> str:
        """Format problem as agent prompt"""
        return f"""Solve the following mathematical problem:

{problem}

You have access to:
- python_calculator(expression): Evaluate mathematical expressions
- wolfram_alpha(query): Query Wolfram Alpha

Provide your final answer after [ANSWER] tag."""
    
    def evaluate(self, prediction: str, ground_truth: str) -> float:
        """Evaluate mathematical answer"""
        import re
        
        # Extract answer from prediction
        match = re.search(r'\[ANSWER\]\s*(.+)', prediction, re.IGNORECASE)
        if match:
            pred_answer = match.group(1).strip()
        else:
            pred_answer = prediction.strip()
        
        # Normalize answers
        pred_normalized = self._normalize_answer(pred_answer)
        truth_normalized = self._normalize_answer(ground_truth)
        
        return 1.0 if pred_normalized == truth_normalized else 0.0
    
    def _normalize_answer(self, answer: str) -> str:
        """Normalize mathematical answer"""
        # Remove whitespace and common formatting
        answer = answer.replace(" ", "").replace("$", "").lower()
        return answer

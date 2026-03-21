"""HotpotQA multi-hop question answering benchmark"""
import json
import re
from typing import List
from .base_benchmark import BaseBenchmark
from core.models import BenchmarkTask

class HotpotQABenchmark(BaseBenchmark):
    """Multi-hop question answering benchmark"""
    
    def _load_tasks(self) -> List[BenchmarkTask]:
        """Load HotpotQA tasks from JSON file"""
        tasks = []
        
        try:
            with open(f"{self.data_path}/hotpotqa_{self.subset}.json", 'r') as f:
                data = json.load(f)
            
            for item in data:
                task = BenchmarkTask(
                    id=item.get("_id", str(len(tasks))),
                    prompt=self._format_prompt(item["question"]),
                    ground_truth=item["answer"],
                    context=item.get("supporting_facts", []),
                    tools=["wikipedia_search", "wikipedia_lookup"]
                )
                tasks.append(task)
        except FileNotFoundError:
            print(f"Warning: HotpotQA data file not found at {self.data_path}")
        
        return tasks
    
    def _format_prompt(self, question: str) -> str:
        """Format question as agent prompt"""
        return f"""Answer the following multi-hop question using Wikipedia search.

Question: {question}

You have access to:
- wikipedia_search(query): Search Wikipedia
- wikipedia_lookup(term): Look up specific term in current page

Provide your final answer after [ANSWER] tag."""
    
    def evaluate(self, prediction: str, ground_truth: str) -> float:
        """Evaluate prediction using F1 score"""
        match = re.search(r'\[ANSWER\]\s*(.+)', prediction, re.IGNORECASE)
        if not match:
            # Try to extract last line as answer
            lines = prediction.strip().split('\n')
            pred_answer = lines[-1] if lines else ""
        else:
            pred_answer = match.group(1).strip()
        
        return self._compute_f1(pred_answer.lower(), ground_truth.lower())
    
    def _compute_f1(self, prediction: str, ground_truth: str) -> float:
        """Compute F1 score between prediction and ground truth"""
        pred_tokens = set(prediction.split())
        truth_tokens = set(ground_truth.split())
        
        if not pred_tokens or not truth_tokens:
            return 0.0
        
        common = pred_tokens & truth_tokens
        
        if not common:
            return 0.0
        
        precision = len(common) / len(pred_tokens)
        recall = len(common) / len(truth_tokens)
        
        f1 = 2 * (precision * recall) / (precision + recall)
        return f1

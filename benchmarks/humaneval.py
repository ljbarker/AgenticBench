"""HumanEval code generation benchmark"""
import json
from typing import List
from .base_benchmark import BaseBenchmark
from core.models import BenchmarkTask

class HumanEvalBenchmark(BaseBenchmark):
    """Code generation benchmark"""
    
    def _load_tasks(self) -> List[BenchmarkTask]:
        """Load HumanEval coding problems"""
        tasks = []
        
        try:
            with open(f"{self.data_path}/humaneval_{self.subset}.jsonl", 'r') as f:
                for line in f:
                    item = json.loads(line)
                    task = BenchmarkTask(
                        id=item.get("task_id", str(len(tasks))),
                        prompt=self._format_prompt(item),
                        ground_truth={
                            "test": item.get("test"),
                            "entry_point": item.get("entry_point")
                        },
                        tools=["python_executor"]
                    )
                    tasks.append(task)
        except FileNotFoundError:
            print(f"Warning: HumanEval data file not found at {self.data_path}")
        
        return tasks
    
    def _format_prompt(self, item: dict) -> str:
        """Format coding problem as agent prompt"""
        return f"""Complete the following Python function:

{item.get('prompt', '')}

Provide your implementation after [CODE] tag."""
    
    def evaluate(self, prediction: str, ground_truth: dict) -> float:
        """Execute generated code against test cases"""
        import re
        
        # Extract code from prediction
        match = re.search(r'\[CODE\]\s*```python\s*(.+?)```', prediction, re.DOTALL | re.IGNORECASE)
        if match:
            code = match.group(1).strip()
        else:
            code = prediction
        
        try:
            # Execute code with test cases
            exec_globals = {}
            exec(code, exec_globals)
            exec(ground_truth.get("test", ""), exec_globals)
            return 1.0
        except Exception:
            return 0.0

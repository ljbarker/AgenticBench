"""Base benchmark class"""
from abc import ABC, abstractmethod
from typing import List, Any
from core.models import BenchmarkTask

class BaseBenchmark(ABC):
    """Abstract base class for all benchmarks"""
    
    def __init__(self, data_path: str, subset: str = "test"):
        self.data_path = data_path
        self.subset = subset
        self.tasks = self._load_tasks()
    
    @abstractmethod
    def _load_tasks(self) -> List[BenchmarkTask]:
        """Load benchmark tasks from data files"""
        pass
    
    @abstractmethod
    def evaluate(self, prediction: str, ground_truth: Any) -> float:
        """Evaluate prediction against ground truth"""
        pass
    
    def get_tasks(self) -> List[BenchmarkTask]:
        """Return list of benchmark tasks"""
        return self.tasks

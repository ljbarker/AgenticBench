"""Base benchmark class."""
from __future__ import annotations

import random
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List

from core.models import BenchmarkTask


class BaseBenchmark(ABC):
    """Abstract base class for all benchmarks."""

    benchmark_name = "base"
    success_threshold = 1.0

    def __init__(self, data_path: str, subset: str = "test", options: Dict[str, Any] | None = None):
        self.data_path = Path(data_path)
        self.subset = subset
        self.options = options or {}
        self.tasks = self._load_tasks()

    @abstractmethod
    def _load_tasks(self) -> List[BenchmarkTask]:
        """Load benchmark tasks from data files."""

    @abstractmethod
    def evaluate(self, prediction: str, ground_truth: Any) -> float:
        """Evaluate prediction against ground truth."""

    def normalize_prediction(self, prediction: str) -> Any:
        """Normalize raw model output before evaluation."""
        return prediction.strip()

    def evaluate_task(self, prediction: str, task: BenchmarkTask) -> Dict[str, Any]:
        """Return normalized evaluation artifacts for a task."""
        normalized_prediction = self.normalize_prediction(prediction)
        score = float(self.evaluate(str(normalized_prediction), task.ground_truth))
        score = max(0.0, min(1.0, score))
        return {
            "score": score,
            "success": score >= self.success_threshold,
            "normalized_prediction": normalized_prediction,
        }

    def get_tasks(self) -> List[BenchmarkTask]:
        """Return all benchmark tasks."""
        return list(self.tasks)

    def select_tasks(self, limit: int | None = None, shuffle: bool = False, seed: int | None = None) -> List[BenchmarkTask]:
        """Return a deterministic task subset for an experiment."""
        tasks = list(self.tasks)
        if shuffle:
            random.Random(seed).shuffle(tasks)
        if limit is not None:
            tasks = tasks[:limit]
        return tasks

    def resolve_data_file(self, *candidates: str) -> Path:
        """Resolve a benchmark data file from candidate names."""
        search_roots = [self.data_path]
        benchmark_subdir = self.data_path / self.benchmark_name
        if benchmark_subdir != self.data_path:
            search_roots.append(benchmark_subdir)

        for root in search_roots:
            for candidate in candidates:
                path = root / candidate
                if path.exists():
                    return path

        raise FileNotFoundError(
            f"None of the expected files were found for benchmark '{self.benchmark_name}' in "
            f"{[str(root) for root in search_roots]}: {candidates}"
        )

    def metadata(self) -> Dict[str, Any]:
        """Return benchmark metadata useful for result reporting."""
        return {
            "benchmark_name": self.benchmark_name,
            "subset": self.subset,
            "num_tasks": len(self.tasks),
            "options": self.options,
        }

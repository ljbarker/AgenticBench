"""Metrics collection and aggregation"""
from typing import List
from .models import TaskResult, EnergyMetrics, BenchmarkMetrics

class MetricsCollector:
    """Collect comprehensive performance and energy metrics"""
    
    def collect_metrics(
        self,
        task_results: List[TaskResult],
        energy_data: EnergyMetrics,
        duration: float
    ) -> BenchmarkMetrics:
        """Aggregate metrics from task results and energy data"""
        
        accuracy = self._compute_accuracy(task_results)
        total_tokens = self._count_tokens(task_results)
        num_tool_calls = self._count_tool_calls(task_results)
        num_tasks = len(task_results)
        
        energy_per_token = energy_data.total_energy_j / total_tokens if total_tokens > 0 else 0
        performance_energy_ratio = accuracy / energy_data.total_energy_j if energy_data.total_energy_j > 0 else 0
        
        return BenchmarkMetrics(
            accuracy=accuracy,
            avg_latency=duration / num_tasks if num_tasks > 0 else 0,
            total_tokens=total_tokens,
            num_tool_calls=num_tool_calls,
            total_energy_j=energy_data.total_energy_j,
            energy_per_task=energy_data.total_energy_j / num_tasks if num_tasks > 0 else 0,
            avg_power_w=energy_data.avg_power_w,
            energy_per_token=energy_per_token,
            performance_energy_ratio=performance_energy_ratio
        )
    
    def _compute_accuracy(self, task_results: List[TaskResult]) -> float:
        """Compute overall accuracy"""
        if not task_results:
            return 0.0
        successful = sum(1 for r in task_results if r.success)
        return successful / len(task_results)
    
    def _count_tokens(self, task_results: List[TaskResult]) -> int:
        """Count total tokens used"""
        return sum(r.tokens for r in task_results)
    
    def _count_tool_calls(self, task_results: List[TaskResult]) -> int:
        """Count total tool calls"""
        return sum(r.tool_calls for r in task_results)

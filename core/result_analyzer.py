"""Statistical analysis of benchmark results"""
from typing import List, Dict, Tuple
import numpy as np
from scipy import stats
from .models import BenchmarkMetrics, BenchmarkResult

class ResultAnalyzer:
    """Perform statistical analysis on benchmark results"""
    
    def analyze_tradeoffs(self, results: List[BenchmarkMetrics]) -> Dict:
        """Analyze performance-energy trade-offs"""
        accuracies = [r.accuracy for r in results]
        energies = [r.total_energy_j for r in results]
        latencies = [r.avg_latency for r in results]
        
        return {
            'pareto_frontier': self._compute_pareto_frontier(energies, accuracies),
            'accuracy_energy_correlation': np.corrcoef(accuracies, energies)[0, 1],
            'accuracy_latency_correlation': np.corrcoef(accuracies, latencies)[0, 1],
            'efficiency_scores': [r.performance_energy_ratio for r in results]
        }
    
    def test_significance(self, baseline: BenchmarkMetrics, treatment: BenchmarkMetrics) -> Dict:
        """Perform statistical significance tests"""
        # Placeholder for actual statistical tests
        return {
            'accuracy_diff': treatment.accuracy - baseline.accuracy,
            'energy_diff': treatment.total_energy_j - baseline.total_energy_j,
            'efficiency_diff': treatment.performance_energy_ratio - baseline.performance_energy_ratio
        }
    
    def _compute_pareto_frontier(self, x_values: List[float], y_values: List[float]) -> List[Tuple[float, float]]:
        """Compute Pareto frontier (minimize x, maximize y)"""
        points = list(zip(x_values, y_values))
        points.sort()
        
        pareto = []
        max_y = float('-inf')
        
        for x, y in points:
            if y > max_y:
                pareto.append((x, y))
                max_y = y
        
        return pareto
    
    def compute_summary_statistics(self, results: List[BenchmarkResult]) -> Dict:
        """Compute summary statistics across multiple experiments"""
        accuracies = [r.metrics.accuracy for r in results]
        energies = [r.metrics.total_energy_j for r in results]
        latencies = [r.metrics.avg_latency for r in results]
        
        return {
            'accuracy': {
                'mean': np.mean(accuracies),
                'std': np.std(accuracies),
                'min': np.min(accuracies),
                'max': np.max(accuracies)
            },
            'energy': {
                'mean': np.mean(energies),
                'std': np.std(energies),
                'min': np.min(energies),
                'max': np.max(energies)
            },
            'latency': {
                'mean': np.mean(latencies),
                'std': np.std(latencies),
                'min': np.min(latencies),
                'max': np.max(latencies)
            }
        }

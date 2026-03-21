"""Visualization tools for benchmark results"""
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict
from core.models import BenchmarkMetrics, BenchmarkResult

class Visualizer:
    """Generate publication-quality visualizations"""
    
    def __init__(self, style: str = 'seaborn-v0_8'):
        plt.style.use('default')
        sns.set_palette("husl")
    
    def plot_pareto_frontier(
        self,
        results: List[BenchmarkMetrics],
        x_metric: str = 'total_energy_j',
        y_metric: str = 'accuracy',
        output_path: str = 'results/plots/pareto_frontier.pdf'
    ):
        """Generate Pareto frontier plot"""
        x_values = [getattr(r, x_metric) for r in results]
        y_values = [getattr(r, y_metric) for r in results]
        
        pareto_points = self._compute_pareto_frontier(x_values, y_values)
        
        plt.figure(figsize=(10, 6))
        plt.scatter(x_values, y_values, alpha=0.6, s=100)
        
        if pareto_points:
            pareto_x, pareto_y = zip(*pareto_points)
            plt.plot(pareto_x, pareto_y, 'r--', linewidth=2, label='Pareto Frontier')
        
        plt.xlabel(f'{x_metric.replace("_", " ").title()}')
        plt.ylabel(f'{y_metric.replace("_", " ").title()}')
        plt.title('Performance-Energy Trade-off')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_path, bbox_inches='tight', dpi=300)
        plt.close()
    
    def plot_scaling_behavior(
        self,
        results: Dict[int, BenchmarkMetrics],
        output_path: str = 'results/plots/scaling_behavior.pdf'
    ):
        """Plot accuracy and latency vs. iteration budget"""
        iterations = sorted(results.keys())
        accuracies = [results[i].accuracy for i in iterations]
        latencies = [results[i].avg_latency for i in iterations]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        ax1.plot(iterations, accuracies, marker='o', linewidth=2)
        ax1.set_xlabel('Max Iterations')
        ax1.set_ylabel('Accuracy')
        ax1.set_title('Accuracy vs. Iteration Budget')
        ax1.grid(True, alpha=0.3)
        
        ax2.plot(iterations, latencies, marker='s', linewidth=2, color='orange')
        ax2.set_xlabel('Max Iterations')
        ax2.set_ylabel('Latency (s)')
        ax2.set_title('Latency vs. Iteration Budget')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_path, bbox_inches='tight', dpi=300)
        plt.close()
    
    def plot_comparison(
        self,
        results: List[BenchmarkResult],
        metric: str = 'accuracy',
        output_path: str = 'results/plots/comparison.pdf'
    ):
        """Compare multiple experiments"""
        labels = [f"{r.framework}_{r.model_name}" for r in results]
        values = [getattr(r.metrics, metric) for r in results]
        
        plt.figure(figsize=(10, 6))
        plt.bar(range(len(labels)), values, alpha=0.7)
        plt.xticks(range(len(labels)), labels, rotation=45, ha='right')
        plt.ylabel(metric.replace('_', ' ').title())
        plt.title(f'{metric.replace("_", " ").title()} Comparison')
        plt.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        plt.savefig(output_path, bbox_inches='tight', dpi=300)
        plt.close()
    
    def _compute_pareto_frontier(self, x_values: List[float], y_values: List[float]) -> List[tuple]:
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

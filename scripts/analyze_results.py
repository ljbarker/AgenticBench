"""Script to analyze and visualize results."""
import argparse
from pathlib import Path

from analysis import Visualizer
from core.models import BenchmarkMetrics
from utils import ResultDatabase

_RESULTS_DIR = Path("results")


def _summary_to_metrics(summary: dict) -> BenchmarkMetrics:
    return BenchmarkMetrics(
        accuracy=summary["avg_score"],
        avg_score=summary["avg_score"],
        score_std=summary["score_std"],
        success_rate=summary["success_rate"],
        avg_latency=summary["avg_latency"],
        latency_std=0.0,
        total_tokens=0,
        avg_tokens_per_task=0.0,
        num_tool_calls=0,
        avg_tool_calls_per_task=0.0,
        total_energy_j=summary["total_energy_j"],
        energy_std_j=0.0,
        energy_per_task=0.0,
        avg_power_w=0.0,
        energy_per_token=0.0,
        performance_energy_ratio=summary["performance_energy_ratio"],
        completed_tasks=summary["completed_tasks"],
        estimated_energy=bool(summary["estimated_energy"]),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze benchmark results")
    parser.add_argument("--db-path", default=str(_RESULTS_DIR / "experiments.db"), help="Path to results database")
    parser.add_argument("--output-dir", default=str(_RESULTS_DIR / "plots"), help="Output directory for plots")
    parser.add_argument("--experiment-id", help="Optional experiment id for detailed inspection")
    args = parser.parse_args()

    database = ResultDatabase(args.db_path)

    if args.experiment_id:
        detail = database.get_experiment_detail(args.experiment_id)
        experiment = detail["experiment"]
        metrics = detail["metrics"]
        estimated = bool(metrics.get("estimated_energy", False))
        print(f"Experiment: {experiment['experiment_id']}")
        print(f"  Benchmark: {experiment['benchmark']}")
        print(f"  Framework: {experiment['framework']}")
        print(f"  Model: {experiment['model_name']}")
        print(f"  Avg score: {metrics['avg_score']:.3f}")
        print(f"  Success rate: {metrics['success_rate']:.3f}")
        print(f"  Avg latency: {metrics['avg_latency']:.3f}s")
        print(f"  Avg energy: {metrics['total_energy_j']:.3f}J")
        print(f"  Estimated energy: {estimated}")
        if estimated:
            print("  WARNING: Energy values are estimated (no hardware-backed measurement)")
        # System info
        si = experiment.get("system_info")
        if si:
            print(f"  --- System ---")
            print(f"  OS:          {si.get('os_name', '')} {si.get('os_version', '')}")
            print(f"  CPU:         {si.get('cpu_model', '')} ({si.get('cpu_physical_cores', 0)}P / {si.get('cpu_logical_cores', 0)}L cores)")
            print(f"  RAM:         {si.get('ram_gb', 0):.1f} GB")
            print(f"  GPU:         {si.get('gpu_model', 'N/A')} ({si.get('gpu_vram_gb', 0):.1f} GB VRAM)")
            print(f"  Python:      {si.get('python_version', '')}")
            if si.get('ollama_version'):
                print(f"  Ollama:      {si.get('ollama_version', '')}")
            print(f"  Energy backend: {si.get('energy_backend_used', '')} (estimated={si.get('energy_is_estimated', True)})")
        print(f"  Trials: {len(detail['trials'])}")
        print(f"  Task rows: {len(detail['tasks'])}")
        return

    summaries = database.get_experiment_summaries()
    print(f"Loaded {len(summaries)} experiment summaries")
    if not summaries:
        return

    for summary in summaries:
        estimated_note = " [ESTIMATED ENERGY]" if summary.get("estimated_energy") else ""
        print(
            f"- {summary['experiment_id']} | benchmark={summary['benchmark']} | framework={summary['framework']} "
            f"| model={summary['model_name']} | score={summary['avg_score']:.3f} | energy={summary['total_energy_j']:.2f}J"
            f" | estimated={bool(summary.get('estimated_energy', False))}{estimated_note}"
        )

    metrics = [_summary_to_metrics(summary) for summary in summaries]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    visualizer = Visualizer()
    if len(metrics) >= 2:
        point_labels = [
            f"{s['framework']}:{s['model_name']}" for s in summaries
        ]
        visualizer.plot_pareto_frontier(
            metrics,
            output_path=str(output_dir / "pareto_frontier.png"),
            labels=point_labels,
        )
        print(f"Pareto plot written to {output_dir / 'pareto_frontier.png'}")


if __name__ == "__main__":
    main()

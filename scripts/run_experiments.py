"""Main script to run benchmark experiments."""
import argparse

from benchmarks import BENCHMARK_REGISTRY, get_benchmark_class
from core.benchmark_runner import BenchmarkRunner
from frameworks import FRAMEWORK_REGISTRY, get_framework_class
from utils import ResultDatabase, load_config, setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AgenticBench experiments")
    parser.add_argument("--config", required=True, help="Path to config file")
    parser.add_argument("--benchmark", required=True, choices=sorted(BENCHMARK_REGISTRY), help="Benchmark to run")
    parser.add_argument("--framework", required=True, choices=sorted(FRAMEWORK_REGISTRY), help="Agent framework to use")
    parser.add_argument("--data-path", default="./data", help="Path to benchmark data root")
    parser.add_argument("--subset", default="test", help="Benchmark subset name")
    parser.add_argument("--db-path", default="results/experiments.db", help="Path to results database")
    parser.add_argument("--log-file", default="results/experiment.log", help="Log file path")
    args = parser.parse_args()

    logger = setup_logging(args.log_file)
    logger.info("Starting experiment: benchmark=%s framework=%s", args.benchmark, args.framework)

    config = load_config(args.config)
    config.framework = args.framework

    benchmark_class = get_benchmark_class(args.benchmark)
    benchmark = benchmark_class(data_path=args.data_path, subset=args.subset, options=config.benchmark_options)
    logger.info("Loaded benchmark '%s' with %s tasks", benchmark.benchmark_name, len(benchmark.get_tasks()))

    adapter_class = get_framework_class(args.framework)
    adapter = adapter_class()
    adapter.initialize_agent(config.to_dict())

    runner = BenchmarkRunner(config)
    result = runner.run_benchmark(benchmark, adapter)

    database = ResultDatabase(args.db_path)
    database.save_result(result)

    logger.info("Experiment completed: %s", result.experiment_id)
    logger.info("Average score: %.3f", result.metrics.avg_score)
    logger.info("Success rate: %.3f", result.metrics.success_rate)
    logger.info("Average energy: %.2f J", result.metrics.total_energy_j)
    logger.info("Estimated energy: %s", result.metrics.estimated_energy)


if __name__ == "__main__":
    main()

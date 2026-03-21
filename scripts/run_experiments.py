"""Main script to run benchmark experiments"""
import argparse
from pathlib import Path
from core.benchmark_runner import BenchmarkRunner
from core.models import BenchmarkConfig
from frameworks import AutoGenAdapter, LangChainAdapter
from benchmarks import HotpotQABenchmark, MATHBenchmark, HumanEvalBenchmark
from utils import setup_logging, load_config, ResultDatabase

def main():
    parser = argparse.ArgumentParser(description='Run AgenticBench experiments')
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    parser.add_argument('--benchmark', type=str, required=True, 
                       choices=['hotpotqa', 'math', 'humaneval'],
                       help='Benchmark to run')
    parser.add_argument('--framework', type=str, required=True,
                       choices=['autogen', 'langchain'],
                       help='Agent framework to use')
    parser.add_argument('--data-path', type=str, default='./data',
                       help='Path to benchmark data')
    parser.add_argument('--log-file', type=str, default='results/experiment.log',
                       help='Log file path')
    
    args = parser.parse_args()
    
    # Setup logging
    logger = setup_logging(args.log_file)
    logger.info(f"Starting experiment: {args.benchmark} with {args.framework}")
    
    # Load configuration
    config = load_config(args.config)
    config.framework = args.framework
    
    # Initialize benchmark
    benchmark_map = {
        'hotpotqa': HotpotQABenchmark,
        'math': MATHBenchmark,
        'humaneval': HumanEvalBenchmark
    }
    benchmark = benchmark_map[args.benchmark](args.data_path)
    logger.info(f"Loaded {len(benchmark.get_tasks())} tasks")
    
    # Initialize agent adapter
    adapter_map = {
        'autogen': AutoGenAdapter,
        'langchain': LangChainAdapter
    }
    adapter = adapter_map[args.framework]()
    adapter.initialize_agent(config.__dict__)
    
    # Run benchmark
    runner = BenchmarkRunner(config)
    result = runner.run_benchmark(benchmark, adapter)
    
    # Save results
    db = ResultDatabase()
    db.save_result(result)
    
    logger.info(f"Experiment completed: {result.experiment_id}")
    logger.info(f"Accuracy: {result.metrics.accuracy:.3f}")
    logger.info(f"Total Energy: {result.metrics.total_energy_j:.2f} J")
    logger.info(f"Efficiency: {result.metrics.performance_energy_ratio:.6f} acc/J")

if __name__ == '__main__':
    main()

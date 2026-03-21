"""Script to analyze and visualize results"""
import argparse
from utils import ResultDatabase
from analysis import Visualizer
from core.result_analyzer import ResultAnalyzer

def main():
    parser = argparse.ArgumentParser(description='Analyze benchmark results')
    parser.add_argument('--db-path', type=str, default='results/experiments.db',
                       help='Path to results database')
    parser.add_argument('--output-dir', type=str, default='results/plots',
                       help='Output directory for plots')
    
    args = parser.parse_args()
    
    # Load results
    db = ResultDatabase(args.db_path)
    results = db.get_results()
    
    print(f"Loaded {len(results)} experiments")
    
    # TODO: Convert database results to BenchmarkResult objects
    # For now, just print summary
    for result in results:
        print(f"Experiment: {result[1]}")
        print(f"  Framework: {result[3]}")
        print(f"  Model: {result[5]}")
        print(f"  Benchmark: {result[6]}")
        print()

if __name__ == '__main__':
    main()

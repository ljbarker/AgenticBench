"""Benchmark suite modules"""
from .base_benchmark import BaseBenchmark
from .hotpotqa import HotpotQABenchmark
from .math import MATHBenchmark
from .humaneval import HumanEvalBenchmark

__all__ = ['BaseBenchmark', 'HotpotQABenchmark', 'MATHBenchmark', 'HumanEvalBenchmark']

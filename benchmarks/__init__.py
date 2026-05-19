"""Benchmark suite modules."""
from typing import Dict, Type

from .base_benchmark import BaseBenchmark
from .gsm8k import GSM8KBenchmark
from .hotpotqa import HotpotQABenchmark
from .humaneval import HumanEvalBenchmark
from .math import MATHBenchmark
from .mbpp import MBPPBenchmark
from .twowiki import TwoWikiMultihopQABenchmark

BENCHMARK_REGISTRY: Dict[str, Type[BaseBenchmark]] = {
    "gsm8k": GSM8KBenchmark,
    "hotpotqa": HotpotQABenchmark,
    "math": MATHBenchmark,
    "humaneval": HumanEvalBenchmark,
    "mbpp": MBPPBenchmark,
    "2wikimultihop": TwoWikiMultihopQABenchmark,
}


def get_benchmark_class(name: str) -> Type[BaseBenchmark]:
    """Return the benchmark class registered for a benchmark name."""
    try:
        return BENCHMARK_REGISTRY[name]
    except KeyError as exc:
        available = ", ".join(sorted(BENCHMARK_REGISTRY))
        raise ValueError(
            f"Unknown benchmark '{name}'. Available benchmarks: {available}"
        ) from exc


__all__ = [
    "BaseBenchmark",
    "GSM8KBenchmark",
    "HotpotQABenchmark",
    "MATHBenchmark",
    "HumanEvalBenchmark",
    "MBPPBenchmark",
    "TwoWikiMultihopQABenchmark",
    "BENCHMARK_REGISTRY",
    "get_benchmark_class",
]

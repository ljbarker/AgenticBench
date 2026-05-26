"""Agent framework adapters."""
from typing import Dict, Type

from .autogen_adapter import AutoGenAdapter
from .autogen_multiagent_adapter import MultiAgentAutoGenAdapter
from .base_adapter import BaseAdapter
from .baseline_adapter import EmptyBaselineAdapter, RandomBaselineAdapter
from .crewai_adapter import CrewAIAdapter
from .langchain_adapter import LangChainAdapter

FRAMEWORK_REGISTRY: Dict[str, Type[BaseAdapter]] = {
    "autogen": AutoGenAdapter,
    "autogen_multiagent": MultiAgentAutoGenAdapter,
    "crewai": CrewAIAdapter,
    "langchain": LangChainAdapter,
    "baseline_empty": EmptyBaselineAdapter,
    "baseline_random": RandomBaselineAdapter,
}


def get_framework_class(name: str) -> Type[BaseAdapter]:
    """Return the adapter class registered for a framework name."""
    try:
        return FRAMEWORK_REGISTRY[name]
    except KeyError as exc:
        available = ", ".join(sorted(FRAMEWORK_REGISTRY))
        raise ValueError(
            f"Unknown framework '{name}'. Available frameworks: {available}"
        ) from exc


__all__ = [
    "BaseAdapter",
    "AutoGenAdapter",
    "CrewAIAdapter",
    "LangChainAdapter",
    "EmptyBaselineAdapter",
    "RandomBaselineAdapter",
    "FRAMEWORK_REGISTRY",
    "get_framework_class",
]

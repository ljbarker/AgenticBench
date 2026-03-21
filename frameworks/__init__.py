"""Agent framework adapters."""
from typing import Dict, Type

from .autogen_adapter import AutoGenAdapter
from .base_adapter import BaseAdapter
from .langchain_adapter import LangChainAdapter

FRAMEWORK_REGISTRY: Dict[str, Type[BaseAdapter]] = {
    "autogen": AutoGenAdapter,
    "langchain": LangChainAdapter,
}


def get_framework_class(name: str) -> Type[BaseAdapter]:
    """Return the adapter class registered for a framework name."""
    try:
        return FRAMEWORK_REGISTRY[name]
    except KeyError as exc:
        available = ", ".join(sorted(FRAMEWORK_REGISTRY))
        raise ValueError(f"Unknown framework '{name}'. Available frameworks: {available}") from exc


__all__ = [
    "BaseAdapter",
    "AutoGenAdapter",
    "LangChainAdapter",
    "FRAMEWORK_REGISTRY",
    "get_framework_class",
]

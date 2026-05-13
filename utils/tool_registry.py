"""Tool registry used by framework adapters."""
from __future__ import annotations

import ast
import math
from dataclasses import dataclass
from typing import Callable, Dict, Iterable


@dataclass(frozen=True)
class ToolSpec:
    """Simple tool specification."""

    name: str
    description: str
    func: Callable[[str], str]


_ALLOWED_AST_NODES = {
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Constant,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Pow,
    ast.Mod,
    ast.USub,
    ast.UAdd,
    ast.FloorDiv,
    ast.Call,
    ast.Load,
    ast.Name,
}

_ALLOWED_NAMES = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sum": sum,
    "pi": math.pi,
    "e": math.e,
    "sqrt": math.sqrt,
}


def _safe_eval(expression: str) -> str:
    """Evaluate a simple mathematical expression safely.

    Returns an error string (never raises) so the agent can recover gracefully
    when the model passes an invalid or unsupported expression.
    """
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        return f"Error: invalid expression — {exc}. Only simple math expressions are supported (e.g. '2 + 3 * 4')."
    try:
        for node in ast.walk(tree):
            if type(node) not in _ALLOWED_AST_NODES:
                return f"Error: unsupported expression node '{type(node).__name__}'. Only arithmetic is allowed."
            if isinstance(node, ast.Name) and node.id not in _ALLOWED_NAMES:
                return f"Error: unsupported name '{node.id}'. Allowed names: {', '.join(sorted(_ALLOWED_NAMES))}."
        result = eval(compile(tree, "<calculator>", "eval"), {"__builtins__": {}}, _ALLOWED_NAMES)
        return str(result)
    except Exception as exc:
        return f"Error: {exc}"


def _wikipedia_search(query: str) -> str:
    return (
        "Wikipedia search is a stub in the local harness. "
        f"Capture the intended query for offline trace analysis: {query.strip()}"
    )


def _wikipedia_lookup(term: str) -> str:
    return (
        "Wikipedia lookup is a stub in the local harness. "
        f"Requested term: {term.strip()}"
    )


def _python_executor(code: str) -> str:
    return "Python executor is intentionally disabled in the default adapter for safety."


TOOL_REGISTRY: Dict[str, ToolSpec] = {
    "wikipedia_search": ToolSpec(
        name="wikipedia_search",
        description=(
            "Search Wikipedia for information about a topic. "
            "Input: a search query string. "
            "Returns a summary of relevant Wikipedia content."
        ),
        func=_wikipedia_search,
    ),
    "wikipedia_lookup": ToolSpec(
        name="wikipedia_lookup",
        description=(
            "Look up a specific Wikipedia article by title or term. "
            "Input: the exact title or term to look up. "
            "Returns the Wikipedia article content."
        ),
        func=_wikipedia_lookup,
    ),
    "python_calculator": ToolSpec(
        name="python_calculator",
        description=(
            "Evaluate a simple arithmetic expression. "
            "Input MUST be a single-line math expression using numbers and operators "
            "(+, -, *, /, **, %). "
            "Supported functions: abs, round, min, max, sum, sqrt. "
            "Constants: pi, e. "
            "Examples: '2 + 3 * 4', 'sqrt(16)', 'round(3.14159, 2)'. "
            "Do NOT pass code, imports, or multi-line statements."
        ),
        func=_safe_eval,
    ),
    "python_executor": ToolSpec(
        name="python_executor",
        description="Placeholder execution tool used for code-generation traces.",
        func=_python_executor,
    ),
}


def resolve_tools(tool_names: Iterable[str]) -> Dict[str, ToolSpec]:
    """Return tool specs for the requested tool names.

    Raises:
        ValueError: If any name in *tool_names* is not registered, naming the
            missing tool and listing all available tool names.
    """
    names = list(tool_names)
    unknown = [name for name in names if name not in TOOL_REGISTRY]
    if unknown:
        available = ", ".join(sorted(TOOL_REGISTRY))
        raise ValueError(
            f"Unknown tool(s): {unknown}. Available tools: {available}"
        )
    return {name: TOOL_REGISTRY[name] for name in names}

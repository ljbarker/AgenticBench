"""Tool registry used by framework adapters."""
from __future__ import annotations

import ast
import logging
import math
from dataclasses import dataclass
from typing import Callable, Dict, Iterable

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ToolSpec:
    """Simple tool specification."""

    name: str
    description: str
    func: Callable[[str], str]


# ---------------------------------------------------------------------------
# Safe arithmetic evaluator
# ---------------------------------------------------------------------------

_ALLOWED_AST_NODES = {
    ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod,
    ast.USub, ast.UAdd, ast.FloorDiv, ast.Call, ast.Load, ast.Name,
}

_ALLOWED_NAMES = {
    "abs": abs, "round": round, "min": min, "max": max, "sum": sum,
    "pi": math.pi, "e": math.e, "sqrt": math.sqrt,
    "log": math.log, "log2": math.log2, "log10": math.log10,
    "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "asin": math.asin, "acos": math.acos, "atan": math.atan, "atan2": math.atan2,
    "sinh": math.sinh, "cosh": math.cosh, "tanh": math.tanh,
    "degrees": math.degrees, "radians": math.radians,
    "floor": math.floor, "ceil": math.ceil, "factorial": math.factorial,
    "gcd": math.gcd, "inf": math.inf, "exp": math.exp,
    "pow": pow, "hypot": math.hypot,
}


def _safe_eval(expression: str) -> str:
    """Evaluate a simple mathematical expression safely.

    Returns an error string (never raises) so the agent can recover gracefully
    when the model passes an invalid or unsupported expression.
    """
    # Strip surrounding whitespace and common LaTeX wrappers
    expression = expression.strip().strip("$").strip()
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        return (
            f"Error: invalid expression — {exc}. "
            "Only simple math expressions are supported (e.g. '2 + 3 * 4', 'sqrt(16)')."
        )
    try:
        for node in ast.walk(tree):
            if type(node) not in _ALLOWED_AST_NODES:
                return (
                    f"Error: unsupported expression node '{type(node).__name__}'. "
                    "Only arithmetic is allowed."
                )
            if isinstance(node, ast.Name) and node.id not in _ALLOWED_NAMES:
                return (
                    f"Error: unsupported name '{node.id}'. "
                    f"Allowed names: {', '.join(sorted(_ALLOWED_NAMES))}."
                )
        result = eval(compile(tree, "<calculator>", "eval"), {"__builtins__": {}}, _ALLOWED_NAMES)
        return str(result)
    except Exception as exc:
        return f"Error: {exc}"


# ---------------------------------------------------------------------------
# Wikipedia tools — real API with graceful fallback
# ---------------------------------------------------------------------------

def _wikipedia_search(query: str) -> str:
    """Search Wikipedia and return a summary of the top result."""
    query = query.strip()
    _TIMEOUT = 8  # hard timeout on every HTTP call
    try:
        import wikipediaapi
        wiki = wikipediaapi.Wikipedia(
            language="en",
            user_agent="AgenticBench/1.0 (research benchmark; contact: agenticbench@research.local)",
        )
        # Try direct page lookup first (faster).
        # wikipediaapi does not expose a per-call timeout, so we wrap in a
        # thread to enforce the same _TIMEOUT used for the MediaWiki API calls.
        import concurrent.futures as _cf
        with _cf.ThreadPoolExecutor(max_workers=1) as _pool:
            _future = _pool.submit(wiki.page, query)
            try:
                page = _future.result(timeout=_TIMEOUT)
            except _cf.TimeoutError:
                return f"Wikipedia search timed out for: {query}"
        if page.exists():
            return _format_wiki_page(page)

        # Fall back to search via the MediaWiki API
        import urllib.request, urllib.parse, json as _json
        params = urllib.parse.urlencode({
            "action": "query",
            "list": "search",
            "srsearch": query,
            "srlimit": 3,
            "format": "json",
        })
        url = f"https://en.wikipedia.org/w/api.php?{params}"
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "AgenticBench/1.0 (research benchmark)"},
        )
        with urllib.request.urlopen(req, timeout=_TIMEOUT) as resp:
            data = _json.loads(resp.read())
        results = data.get("query", {}).get("search", [])
        if not results:
            return f"No Wikipedia results found for: {query}"
        top_title = results[0]["title"]
        page = wiki.page(top_title)
        if page.exists():
            return _format_wiki_page(page)
        return f"Found '{top_title}' but could not retrieve content."
    except ImportError:
        return _wikipedia_search_stub(query)
    except Exception as exc:
        logger.debug("Wikipedia search failed for %r: %s", query, exc)
        return f"Wikipedia search temporarily unavailable. Query was: {query}"


def _wikipedia_lookup(term: str) -> str:
    """Look up a specific Wikipedia article by title."""
    term = term.strip()
    _TIMEOUT = 8
    try:
        import wikipediaapi
        import concurrent.futures as _cf
        wiki = wikipediaapi.Wikipedia(
            language="en",
            user_agent="AgenticBench/1.0 (research benchmark; contact: agenticbench@research.local)",
        )
        with _cf.ThreadPoolExecutor(max_workers=1) as _pool:
            _future = _pool.submit(wiki.page, term)
            try:
                page = _future.result(timeout=_TIMEOUT)
            except _cf.TimeoutError:
                return f"Wikipedia lookup timed out for: {term}"
        if page.exists():
            return _format_wiki_page(page)
        return f"No Wikipedia article found for: {term}"
    except ImportError:
        return _wikipedia_lookup_stub(term)
    except Exception as exc:
        logger.debug("Wikipedia lookup failed for %r: %s", term, exc)
        return f"Wikipedia lookup temporarily unavailable. Term was: {term}"


def _format_wiki_page(page) -> str:
    """Format a Wikipedia page for use as tool output.

    Returns the summary only (up to 2000 chars). Section iteration is
    intentionally omitted — accessing page.sections triggers additional
    HTTP requests per section with no timeout, which can block indefinitely.
    """
    title = page.title
    summary = page.summary or ""
    result = f"[Wikipedia: {title}]\n{summary}"
    return result[:2000] + ("..." if len(result) > 2000 else "")


def _wikipedia_search_stub(query: str) -> str:
    return (
        "Wikipedia search is unavailable (install wikipedia-api: pip install wikipedia-api). "
        f"Query: {query.strip()}"
    )


def _wikipedia_lookup_stub(term: str) -> str:
    return (
        "Wikipedia lookup is unavailable (install wikipedia-api: pip install wikipedia-api). "
        f"Term: {term.strip()}"
    )


# ---------------------------------------------------------------------------
# Python executor (safe stub — HumanEval uses exec directly in the benchmark)
# ---------------------------------------------------------------------------

def _python_executor(code: str) -> str:
    """Execute Python code safely in a restricted namespace."""
    # For HumanEval, the benchmark evaluates code directly.
    # This tool is a stub that signals the agent to return code in the expected format.
    return (
        "Code execution is handled by the benchmark evaluator. "
        "Please return your complete Python implementation in a fenced code block."
    )


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

TOOL_REGISTRY: Dict[str, ToolSpec] = {
    "wikipedia_search": ToolSpec(
        name="wikipedia_search",
        description=(
            "Search Wikipedia for information about a topic. "
            "Input: a search query string (e.g. 'Albert Einstein physicist'). "
            "Returns a summary of the most relevant Wikipedia article. "
            "Use this to look up facts, people, places, events, and concepts."
        ),
        func=_wikipedia_search,
    ),
    "wikipedia_lookup": ToolSpec(
        name="wikipedia_lookup",
        description=(
            "Look up a specific Wikipedia article by its exact title. "
            "Input: the exact Wikipedia article title (e.g. 'Python (programming language)'). "
            "Returns the article summary. Use when you know the exact article name."
        ),
        func=_wikipedia_lookup,
    ),
    "python_calculator": ToolSpec(
        name="python_calculator",
        description=(
            "Evaluate a mathematical expression and return the numeric result. "
            "Input MUST be a single-line arithmetic expression. "
            "Supported: +, -, *, /, **, %, //. "
            "Trig functions use RADIANS: sin, cos, tan, asin, acos, atan, atan2, sinh, cosh, tanh. "
            "Use degrees(x) to convert radians to degrees, radians(x) to convert degrees to radians. "
            "Example: sin(radians(30)) = 0.5, cos(radians(60)) = 0.5. "
            "Other functions: abs, round, sqrt, log, log2, log10, exp, floor, ceil, factorial, gcd, hypot, pow. "
            "Constants: pi, e, inf. "
            "Examples: '2 + 3 * 4', 'sqrt(144)', 'sin(radians(30))', 'factorial(5)', 'round(3.14159, 2)'. "
            "Do NOT pass code, imports, or multi-line statements."
        ),
        func=_safe_eval,
    ),
    "python_executor": ToolSpec(
        name="python_executor",
        description=(
            "Signal that you have completed a Python function implementation. "
            "Return your complete implementation in a fenced ```python``` code block."
        ),
        func=_python_executor,
    ),
}


def resolve_tools(tool_names: Iterable[str]) -> Dict[str, ToolSpec]:
    """Return tool specs for the requested tool names.

    Raises:
        ValueError: If any name in *tool_names* is not registered.
    """
    names = list(tool_names)
    unknown = [name for name in names if name not in TOOL_REGISTRY]
    if unknown:
        available = ", ".join(sorted(TOOL_REGISTRY))
        raise ValueError(
            f"Unknown tool(s): {unknown}. Available tools: {available}"
        )
    return {name: TOOL_REGISTRY[name] for name in names}

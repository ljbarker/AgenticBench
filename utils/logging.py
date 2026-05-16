"""Logging configuration."""
import logging
import sys
import warnings
from pathlib import Path

# Third-party loggers that are too verbose at INFO level
_QUIET_LOGGERS = [
    "autogen_core",
    "autogen_core.events",
    "autogen_agentchat",
    "httpx",
    "httpcore",
    "openai",
    "perun",
    "urllib3",
    "urllib3.connectionpool",
    "wikipediaapi",
    "wikipediaapi._http_client.base_http_client",
]

# Suppress known harmless warnings from third-party libraries
_WARNING_FILTERS = [
    # LangChain 1.x pending deprecation in langgraph
    ("ignore", None, DeprecationWarning, "langgraph", 0),
    ("ignore", "LangChainPendingDeprecationWarning", None, "", 0),
    ("ignore", ".*allowed_objects.*", UserWarning, "langgraph", 0),
    # anyio SyntaxWarning (return in finally block — harmless in Python 3.14)
    ("ignore", ".*'return' in a 'finally' block.*", SyntaxWarning, "anyio", 0),
    # AutoGen model mismatch warning
    ("ignore", ".*Resolved model mismatch.*", UserWarning, "", 0),
]


def setup_logging(log_file: str | None = None, level: int = logging.INFO):
    """Configure logging for AgenticBench."""
    # Apply warning filters
    for action, message, category, module, lineno in _WARNING_FILTERS:
        try:
            warnings.filterwarnings(
                action,
                message=message or "",
                category=category or Warning,
                module=module,
            )
        except Exception:
            pass

    handlers = [logging.StreamHandler(sys.stdout)]
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file))

    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.setLevel(level)
    formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    for handler in handlers:
        handler.setFormatter(formatter)
        root_logger.addHandler(handler)

    # Suppress noisy third-party loggers
    for name in _QUIET_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)

    return logging.getLogger("agenticbench")

"""Logging configuration."""
import logging
import sys
from pathlib import Path

# Third-party loggers that are too verbose at INFO level
_QUIET_LOGGERS = [
    "autogen_core",
    "autogen_core.events",
    "autogen_agentchat",
    "httpx",
    "httpcore",
    "openai",
]


def setup_logging(log_file: str | None = None, level: int = logging.INFO):
    """Configure logging for AgenticBench."""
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

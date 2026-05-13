"""Configuration management."""
import os
from pathlib import Path

import yaml

from core.models import BenchmarkConfig


_PLACEHOLDER_VALUES = {"YOUR_API_KEY_HERE", None, "", "null"}


def _load_dotenv(search_dir: Path | None = None) -> None:
    """Load key=value pairs from a .env file into os.environ.

    Searches ``search_dir`` first, then each parent up to the filesystem root.
    Values already present in the environment are never overwritten.
    Surrounding quotes (single or double) are stripped from values so both
    ``KEY=value`` and ``KEY="value"`` work correctly.
    """
    start = Path(search_dir) if search_dir else Path.cwd()
    for directory in [start, *start.parents]:
        candidate = directory / ".env"
        if candidate.exists():
            for line in candidate.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, value = line.partition("=")
                value = value.strip().strip('"').strip("'")
                os.environ.setdefault(key.strip(), value)
            return  # stop at the first .env found


def _validate_required_fields(config_dict: dict) -> None:
    """Validate that required fields are present and non-empty strings."""
    for field in ("framework", "model"):
        value = config_dict.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Required config field '{field}' is missing or empty")


def load_config(config_path: str) -> BenchmarkConfig:
    """Load configuration from YAML file.

    Automatically loads a ``.env`` file from the config file's directory or
    any parent directory before resolving the API key, so callers do not need
    to pre-populate environment variables manually.
    """
    config_path_obj = Path(config_path)
    _load_dotenv(config_path_obj.parent)

    with open(config_path_obj, "r", encoding="utf-8") as handle:
        config_dict = yaml.safe_load(handle) or {}

    api_key = config_dict.get("api_key")
    if api_key in _PLACEHOLDER_VALUES:
        config_dict["api_key"] = os.getenv("OPENAI_API_KEY")

    _validate_required_fields(config_dict)

    return BenchmarkConfig(**config_dict)


def save_config(config: BenchmarkConfig, config_path: str) -> None:
    """Save configuration to YAML file."""
    config_dict = config.to_dict()
    Path(config_path).parent.mkdir(parents=True, exist_ok=True)
    with open(config_path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(config_dict, handle, sort_keys=False)

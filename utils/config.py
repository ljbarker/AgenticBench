"""Configuration management."""
import os
from pathlib import Path

import yaml

from core.models import BenchmarkConfig


_PLACEHOLDER_VALUES = {"YOUR_API_KEY_HERE", None, "", "null"}


def load_config(config_path: str) -> BenchmarkConfig:
    """Load configuration from YAML file."""
    with open(config_path, "r", encoding="utf-8") as handle:
        config_dict = yaml.safe_load(handle) or {}

    api_key = config_dict.get("api_key")
    if api_key in _PLACEHOLDER_VALUES:
        config_dict["api_key"] = os.getenv("OPENAI_API_KEY")

    return BenchmarkConfig(**config_dict)


def save_config(config: BenchmarkConfig, config_path: str) -> None:
    """Save configuration to YAML file."""
    config_dict = config.to_dict()
    Path(config_path).parent.mkdir(parents=True, exist_ok=True)
    with open(config_path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(config_dict, handle, sort_keys=False)

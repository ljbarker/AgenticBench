"""Configuration management"""
import yaml
from pathlib import Path
from typing import Dict, Any
from core.models import BenchmarkConfig

def load_config(config_path: str) -> BenchmarkConfig:
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config_dict = yaml.safe_load(f)
    
    return BenchmarkConfig(**config_dict)

def save_config(config: BenchmarkConfig, config_path: str):
    """Save configuration to YAML file"""
    config_dict = config.__dict__
    
    Path(config_path).parent.mkdir(parents=True, exist_ok=True)
    
    with open(config_path, 'w') as f:
        yaml.dump(config_dict, f, default_flow_style=False)

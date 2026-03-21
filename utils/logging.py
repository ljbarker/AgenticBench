"""Logging configuration"""
import logging
import sys
from pathlib import Path

def setup_logging(log_file: str = None, level: int = logging.INFO):
    """Configure logging for AgenticBench"""
    
    handlers = [logging.StreamHandler(sys.stdout)]
    
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file))
    
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=handlers
    )
    
    return logging.getLogger('agenticbench')

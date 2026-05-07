"""Directly test LangChainAdapter.initialize_agent to surface any error."""
import os, traceback
from pathlib import Path

for line in Path(".env").read_text(encoding="utf-8").splitlines():
    line = line.strip()
    if line and not line.startswith("#") and "=" in line:
        k, _, v = line.partition("=")
        os.environ[k.strip()] = v.strip().strip('"').strip("'")

from frameworks.langchain_adapter import LangChainAdapter

config = {
    "model": "gpt-oss",
    "temperature": 0.0,
    "api_key": os.environ.get("OPENAI_API_KEY"),
    "api_base": "https://ellm.nrp-nautilus.io/v1",
    "tools": ["wikipedia_search", "python_calculator"],
    "max_iterations": 4,
}

adapter = LangChainAdapter()
print(f"Before init: agent={adapter.agent}, executor={adapter.executor}")
try:
    adapter.initialize_agent(config)
    print(f"After init: agent={adapter.agent}, executor={adapter.executor}, legacy={adapter._use_legacy}")
except Exception as e:
    print(f"INIT FAILED: {e}")
    traceback.print_exc()

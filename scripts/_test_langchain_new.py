"""Quick smoke test for the new LangChain 1.2 create_agent API."""
import os
from pathlib import Path

# Load .env
for directory in [Path("."), *Path(".").parents]:
    candidate = directory / ".env"
    if candidate.exists():
        for line in candidate.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, _, v = line.partition("=")
            v = v.strip().strip('"').strip("'")
            os.environ.setdefault(k.strip(), v)
        break

from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langchain_core.tools import StructuredTool


def add(a: float, b: float) -> float:
    """Add two numbers."""
    return a + b


tool = StructuredTool.from_function(func=add, name="add", description="Add two numbers")
llm = ChatOpenAI(model="gpt-oss", base_url="https://ellm.nrp-nautilus.io/v1", temperature=0)
graph = create_agent(model=llm, tools=[tool], system_prompt="You are a helpful assistant.")
result = graph.invoke({"messages": [{"role": "user", "content": "What is 2 + 3?"}]})
msgs = result.get("messages", [])
print("Last message:", msgs[-1].content if msgs else "none")
print("Num messages:", len(msgs))
# Show tool calls
for m in msgs:
    role = getattr(m, "type", type(m).__name__)
    content = getattr(m, "content", "")
    tool_calls = getattr(m, "tool_calls", [])
    if tool_calls:
        print(f"  [{role}] tool_calls={tool_calls}")
    elif content:
        print(f"  [{role}] {content[:80]}")

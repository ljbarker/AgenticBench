"""Test create_agent directly to debug initialization."""
import os
from pathlib import Path

# Load .env
for line in Path(".env").read_text(encoding="utf-8").splitlines():
    line = line.strip()
    if line and not line.startswith("#") and "=" in line:
        k, _, v = line.partition("=")
        os.environ[k.strip()] = v.strip().strip('"').strip("'")

from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langchain_core.tools import tool

llm = ChatOpenAI(
    model="gpt-oss",
    temperature=0.0,
    api_key=os.environ["OPENAI_API_KEY"],
    base_url="https://ellm.nrp-nautilus.io/v1",
)

@tool("calculator", description="evaluate a math expression")
def calc(expr: str) -> str:
    return str(eval(expr))  # noqa: S307

print("Building agent...")
agent = create_agent(model=llm, tools=[calc])
print("Agent built. Invoking...")

result = agent.invoke({"messages": [{"role": "user", "content": "What is 2+2? Use the calculator."}]})
msgs = result.get("messages", [])
print(f"Got {len(msgs)} messages:")
for m in msgs:
    content = getattr(m, "content", "")
    print(f"  [{type(m).__name__}] {str(content)[:120]}")

"""Quick smoke test for the AutoGen 0.4.x API."""
import asyncio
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

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.conditions import TextMentionTermination
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.messages import TextMessage
from autogen_ext.models.openai import OpenAIChatCompletionClient


async def main():
    client = OpenAIChatCompletionClient(
        model="gpt-oss",
        base_url="https://ellm.nrp-nautilus.io/v1",
        api_key=os.environ["OPENAI_API_KEY"],
        model_info={
            "vision": False,
            "function_calling": True,
            "json_output": True,
            "family": "unknown",
            "structured_output": False,
        },
    )
    agent = AssistantAgent(
        name="assistant",
        model_client=client,
        system_message="You are a helpful assistant. Reply with TERMINATE when done.",
    )
    termination = TextMentionTermination("TERMINATE")
    team = RoundRobinGroupChat([agent], termination_condition=termination)
    result = await team.run(task="What is 2 + 2?")
    print("Messages:")
    for msg in result.messages:
        print(f"  [{msg.source}]: {getattr(msg, 'content', '')[:100]}")
    print("Stop reason:", result.stop_reason)


asyncio.run(main())

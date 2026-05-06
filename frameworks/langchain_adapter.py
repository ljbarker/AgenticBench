"""LangChain framework adapter."""
import time
from typing import Any, Dict, List

from .base_adapter import BaseAdapter
from core.models import BenchmarkTask, TaskResult
from utils.tool_registry import resolve_tools


class LangChainAdapter(BaseAdapter):
    """Adapter for LangChain framework."""

    def __init__(self):
        self.agent = None
        self.executor = None
        self.trace: List[Dict[str, Any]] = []

    def initialize_agent(self, config: Dict[str, Any]) -> None:
        try:
            from langchain.agents import AgentExecutor, create_react_agent
            from langchain.prompts import PromptTemplate
            from langchain.tools import Tool
            from langchain_openai import ChatOpenAI
        except ImportError as exc:
            raise ImportError(
                "LangChain not installed. Install with: pip install langchain langchain-openai"
            ) from exc

        llm = ChatOpenAI(
            model=config.get("model", "gpt-4"),
            temperature=config.get("temperature", 0.7),
            api_key=config.get("api_key"),
        )

        tool_specs = resolve_tools(config.get("tools", []))
        tools = [
            Tool(name=spec.name, func=spec.func, description=spec.description)
            for spec in tool_specs.values()
        ]

        prompt = PromptTemplate.from_template(
            "Answer the following prompt as an autonomous agent.\n\n"
            "Prompt: {input}\n\n"
            "{agent_scratchpad}"
        )

        self.agent = create_react_agent(llm, tools, prompt)
        self.executor = AgentExecutor(
            agent=self.agent,
            tools=tools,
            verbose=False,
            max_iterations=config.get("max_iterations", 10),
            return_intermediate_steps=True,
            handle_parsing_errors=True,
        )

    def execute_task(self, task: BenchmarkTask) -> TaskResult:
        if self.executor is None:
            raise RuntimeError("LangChainAdapter must be initialized before executing tasks")

        start_time = time.time()
        try:
            result = self.executor.invoke({"input": task.prompt})
            intermediate_steps = result.get("intermediate_steps", [])
            self.trace = [
                {"tool": getattr(action, "tool", None), "tool_input": getattr(action, "tool_input", None), "observation": observation}
                for action, observation in intermediate_steps
            ]
            output = result.get("output", "")
            return TaskResult(
                task_id=task.id,
                output=output,
                success=False,
                score=0.0,
                num_turns=len(intermediate_steps),
                trace=self.trace,
                latency=time.time() - start_time,
                tokens=self._estimate_tokens(output, intermediate_steps),
                tool_calls=len(intermediate_steps),
            )
        except Exception as exc:
            return TaskResult(
                task_id=task.id,
                output="",
                success=False,
                score=0.0,
                num_turns=0,
                trace=[],
                latency=time.time() - start_time,
                error=str(exc),
            )

    def get_trace(self) -> List[Dict[str, Any]]:
        return list(self.trace)

    def reset(self) -> None:
        self.trace = []
        self.executor = None
        self.agent = None

    def _estimate_tokens(self, output: str, steps: List[Any]) -> int:
        intermediate_chars = sum(len(str(step)) for step in steps)
        return (len(output) + intermediate_chars) // 4

"""LangChain framework adapter.

Supports LangChain >=1.0 (LangGraph-based create_agent) as well as the
legacy 0.x AgentExecutor API.  The adapter detects which is installed at
runtime so the codebase stays compatible across versions.
"""
import time
from typing import Any, Dict, List

from .base_adapter import BaseAdapter
from core.models import BenchmarkTask, TaskResult
from utils.tool_registry import resolve_tools


class LangChainAdapter(BaseAdapter):
    """Adapter for LangChain framework."""

    def __init__(self):
        self.agent = None
        self.executor = None   # legacy AgentExecutor (langchain <1.0)
        self.trace: List[Dict[str, Any]] = []
        self._use_legacy: bool = False

    def initialize_agent(self, config: Dict[str, Any]) -> None:
        try:
            from langchain_openai import ChatOpenAI
        except ImportError as exc:
            raise ImportError(
                "langchain-openai not installed. "
                "Install with: pip install langchain langchain-openai"
            ) from exc

        llm = ChatOpenAI(
            model=config.get("model", "gpt-4"),
            temperature=config.get("temperature", 0.7),
            api_key=config.get("api_key"),
            base_url=config.get("api_base") or None,
        )

        tool_specs = resolve_tools(config.get("tools", []))

        # ------------------------------------------------------------------ #
        # Try the modern LangChain >=1.0 API first (create_agent / LangGraph) #
        # ------------------------------------------------------------------ #
        try:
            from langchain.agents import create_agent
            from langchain_core.tools import StructuredTool

            lc_tools = []
            for spec in tool_specs.values():
                lc_tools.append(
                    StructuredTool.from_function(
                        func=spec.func,
                        name=spec.name,
                        description=spec.description,
                    )
                )

            self.agent = create_agent(
                model=llm,
                tools=lc_tools,
                system_prompt=(
                    "You are a helpful assistant. Use the available tools when needed. "
                    "Always provide a final answer."
                ),
            )
            self._use_legacy = False
            return
        except ImportError:
            pass  # fall through to legacy path
        except Exception as exc:
            raise RuntimeError(f"Failed to initialize LangChain agent: {exc}") from exc

        # ------------------------------------------------------------------ #
        # Legacy LangChain 0.x path (AgentExecutor + create_react_agent)     #
        # ------------------------------------------------------------------ #
        try:
            from langchain.agents import AgentExecutor, create_react_agent
            from langchain.prompts import PromptTemplate
            from langchain.tools import Tool

            tools = [
                Tool(name=spec.name, func=spec.func, description=spec.description)
                for spec in tool_specs.values()
            ]

            prompt = PromptTemplate.from_template(
                "Answer the following prompt as an autonomous agent.\n\n"
                "Prompt: {input}\n\n"
                "{agent_scratchpad}"
            )

            react_agent = create_react_agent(llm, tools, prompt)
            self.executor = AgentExecutor(
                agent=react_agent,
                tools=tools,
                verbose=False,
                max_iterations=config.get("max_iterations", 10),
                return_intermediate_steps=True,
                handle_parsing_errors=True,
            )
            self._use_legacy = True
        except ImportError as exc:
            raise ImportError(
                "LangChain not installed. "
                "Install with: pip install langchain langchain-openai"
            ) from exc

    def execute_task(self, task: BenchmarkTask) -> TaskResult:
        if self.executor is None and self.agent is None:
            raise RuntimeError("LangChainAdapter must be initialized before executing tasks")

        if self._use_legacy:
            return self._execute_legacy(task)
        return self._execute_modern(task)

    def _execute_modern(self, task: BenchmarkTask) -> TaskResult:
        """Execute using the LangGraph-based create_agent API (LangChain >=1.0)."""
        start_time = time.time()
        try:
            result = self.agent.invoke({"messages": [{"role": "user", "content": task.prompt}]})
            messages = result.get("messages", [])
            self.trace = [
                {"role": getattr(m, "type", "unknown"), "content": getattr(m, "content", "")}
                for m in messages
            ]
            # Last AI message is the final answer
            output = ""
            for m in reversed(messages):
                content = getattr(m, "content", "")
                if content and getattr(m, "type", "") in ("ai", "assistant"):
                    output = content if isinstance(content, str) else str(content)
                    break

            tool_calls = sum(
                1 for m in messages
                if getattr(m, "type", "") == "tool"
            )
            return TaskResult(
                task_id=task.id,
                output=output,
                success=False,
                score=0.0,
                num_turns=len(messages),
                trace=self.trace,
                latency=time.time() - start_time,
                tokens=self._estimate_tokens_from_messages(messages),
                tool_calls=tool_calls,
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

    def _execute_legacy(self, task: BenchmarkTask) -> TaskResult:
        """Execute using the legacy AgentExecutor API (LangChain 0.x)."""
        start_time = time.time()
        try:
            result = self.executor.invoke({"input": task.prompt})
            intermediate_steps = result.get("intermediate_steps", [])
            self.trace = [
                {
                    "tool": getattr(action, "tool", None),
                    "tool_input": getattr(action, "tool_input", None),
                    "observation": observation,
                }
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

    # ---------------------------------------------------------------------- #
    # Token estimation helpers                                                 #
    # ---------------------------------------------------------------------- #

    def _estimate_tokens(self, output: str, steps: List[Any]) -> int:
        intermediate_chars = sum(len(str(step)) for step in steps)
        return (len(output) + intermediate_chars) // 4

    def _estimate_tokens_from_messages(self, messages: List[Any]) -> int:
        total_chars = sum(len(str(getattr(m, "content", "") or "")) for m in messages)
        return total_chars // 4

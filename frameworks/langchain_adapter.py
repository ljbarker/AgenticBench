"""LangChain framework adapter.

Supports LangChain 1.x (LangGraph-based ``create_agent``) as the primary path,
with a legacy fallback for older LangChain 0.x installs that still expose
``AgentExecutor`` / ``create_openai_tools_agent``.
"""
from __future__ import annotations

import logging
import time
from typing import Any, Dict, List

from .base_adapter import BaseAdapter
from core.models import BenchmarkTask, TaskResult
from utils.tool_registry import resolve_tools

logger = logging.getLogger(__name__)


class LangChainAdapter(BaseAdapter):
    """Adapter for LangChain framework.

    Public attributes (used by tests and external code):
      ``agent``    — LangChain 1.x compiled StateGraph (primary path)
      ``executor`` — LangChain 0.x AgentExecutor (legacy fallback)
      ``trace``    — list of tool-call dicts from the last task
    """

    def __init__(self) -> None:
        self.agent = None           # LangChain 1.x compiled StateGraph
        self.executor = None        # LangChain 0.x AgentExecutor (legacy)
        self._use_legacy: bool = False
        self.trace: List[Dict[str, Any]] = []
        self._config: Dict[str, Any] = {}

    # ---------------------------------------------------------------------- #
    # Initialization                                                           #
    # ---------------------------------------------------------------------- #

    def initialize_agent(self, config: Dict[str, Any]) -> None:
        self._config = config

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
            max_tokens=config.get("max_tokens", 4096),
        )

        tool_specs = resolve_tools(config.get("tools", []))

        # ------------------------------------------------------------------ #
        # Primary path: LangChain 1.x  create_agent  (LangGraph-based)       #
        # ------------------------------------------------------------------ #
        try:
            from langchain.agents import create_agent
            from langchain_core.tools import StructuredTool

            lc_tools = [
                StructuredTool.from_function(
                    func=spec.func,
                    name=spec.name,
                    description=spec.description,
                )
                for spec in tool_specs.values()
            ]

            self.agent = create_agent(
                model=llm,
                tools=lc_tools,
                system_prompt=(
                    "You are a helpful assistant. Use the available tools when needed. "
                    "Always provide a clear final answer."
                ),
            )
            self._use_legacy = False
            logger.debug("LangChainAdapter: using LangChain 1.x create_agent path")
            return
        except (ImportError, AttributeError):
            pass  # fall through to legacy path

        # ------------------------------------------------------------------ #
        # Legacy path: LangChain 0.x  AgentExecutor  (function-calling)      #
        # ------------------------------------------------------------------ #
        try:
            from langchain.agents import AgentExecutor, create_openai_tools_agent
            from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
            from langchain_core.tools import StructuredTool

            lc_tools = [
                StructuredTool.from_function(
                    func=spec.func,
                    name=spec.name,
                    description=spec.description,
                )
                for spec in tool_specs.values()
            ]

            prompt = ChatPromptTemplate.from_messages([
                ("system", (
                    "You are a helpful assistant. Use the available tools when needed. "
                    "Always provide a clear final answer."
                )),
                ("human", "{input}"),
                MessagesPlaceholder(variable_name="agent_scratchpad"),
            ])

            agent = create_openai_tools_agent(llm, lc_tools, prompt)
            self.executor = AgentExecutor(
                agent=agent,
                tools=lc_tools,
                verbose=False,
                max_iterations=config.get("max_iterations", 10),
                return_intermediate_steps=True,
                handle_parsing_errors=True,
            )
            self._use_legacy = True
            logger.debug("LangChainAdapter: using LangChain 0.x AgentExecutor path")
            return
        except (ImportError, AttributeError):
            pass

        raise ImportError(
            "Could not initialize LangChain agent. "
            "Install with: pip install langchain langchain-openai"
        )

    # ---------------------------------------------------------------------- #
    # Task execution                                                           #
    # ---------------------------------------------------------------------- #

    def execute_task(self, task: BenchmarkTask) -> TaskResult:
        if self.agent is None and self.executor is None:
            raise RuntimeError("LangChainAdapter must be initialized before executing tasks")

        if self._use_legacy:
            return self._execute_legacy(task)
        return self._execute_graph(task)

    def _execute_graph(self, task: BenchmarkTask) -> TaskResult:
        """Execute using the LangChain 1.x LangGraph-based agent."""
        import concurrent.futures
        import threading
        start_time = time.time()
        timeout = self._config.get("timeout", 120)

        result_holder: list = []
        error_holder: list = []

        def _invoke():
            try:
                r = self.agent.invoke(
                    {"messages": [{"role": "user", "content": task.prompt}]},
                    config={"recursion_limit": self._config.get("max_iterations", 10) * 4 + 10},
                )
                result_holder.append(r)
            except Exception as exc:
                error_holder.append(exc)

        try:
            # Use a daemon thread so it doesn't block process exit if it hangs.
            t = threading.Thread(target=_invoke, daemon=True)
            t.start()
            t.join(timeout=timeout)

            if t.is_alive():
                # Thread is still running after timeout — it's stuck
                logger.warning("Task %s timed out after %ss", task.id, timeout)
                return TaskResult(
                    task_id=task.id,
                    output="",
                    success=False,
                    score=0.0,
                    num_turns=0,
                    trace=[],
                    latency=time.time() - start_time,
                    error=f"Task timed out after {timeout}s",
                )

            if error_holder:
                raise error_holder[0]

            result = result_holder[0] if result_holder else {}

            messages = result.get("messages", [])

            # Build a flat trace from the message list
            self.trace = []
            tool_calls_count = 0
            for msg in messages:
                msg_type = getattr(msg, "type", type(msg).__name__)
                content = getattr(msg, "content", "")
                tool_calls = getattr(msg, "tool_calls", [])
                if tool_calls:
                    tool_calls_count += len(tool_calls)
                    for tc in tool_calls:
                        self.trace.append({
                            "tool": tc.get("name") if isinstance(tc, dict) else getattr(tc, "name", None),
                            "tool_input": tc.get("args") if isinstance(tc, dict) else getattr(tc, "args", None),
                            "observation": None,  # filled in by ToolMessage below
                        })
                elif msg_type == "tool":
                    # Pair the observation with the last trace entry that has no observation
                    for entry in reversed(self.trace):
                        if entry["observation"] is None:
                            entry["observation"] = content
                            break

            # Final answer is the last AI message
            output = ""
            for msg in reversed(messages):
                msg_type = getattr(msg, "type", type(msg).__name__)
                if msg_type == "ai":
                    content = getattr(msg, "content", "") or ""
                    if content.strip():
                        output = content
                        break

            return TaskResult(
                task_id=task.id,
                output=output,
                success=False,
                score=0.0,
                num_turns=len(messages),
                trace=self.trace,
                latency=time.time() - start_time,
                tokens=self._estimate_tokens_from_messages(messages),
                tool_calls=tool_calls_count,
            )
        except Exception as exc:
            logger.exception("LangChain graph execution failed for task %s", task.id)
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
        """Execute using the LangChain 0.x AgentExecutor."""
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
            logger.exception("LangChain legacy execution failed for task %s", task.id)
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

    # ---------------------------------------------------------------------- #
    # Lifecycle                                                                #
    # ---------------------------------------------------------------------- #

    def get_trace(self) -> List[Dict[str, Any]]:
        return list(self.trace)

    def reset(self) -> None:
        """Clear per-task trace between tasks; preserve the agent."""
        self.trace = []

    def teardown(self) -> None:
        """Release agent resources at the end of a trial."""
        self.trace = []
        self.agent = None
        self.executor = None

    # ---------------------------------------------------------------------- #
    # Helpers                                                                  #
    # ---------------------------------------------------------------------- #

    def _estimate_tokens_from_messages(self, messages: list) -> int:
        total_chars = sum(len(getattr(m, "content", "") or "") for m in messages)
        return total_chars // 4

    def _estimate_tokens(self, output: str, steps: List[Any]) -> int:
        intermediate_chars = sum(len(str(step)) for step in steps)
        return (len(output) + intermediate_chars) // 4

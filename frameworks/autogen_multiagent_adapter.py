"""AutoGen multi-agent adapter.

Implements a two-agent Planner + Executor pattern using AutoGen 0.4.x.

Architecture
------------
Two AssistantAgents collaborate in a RoundRobinGroupChat:

  Planner  — decomposes the task into a step-by-step plan, identifies which
             tools to use and in what order, and delegates execution steps.
  Executor — carries out the plan, invokes tools, and reports results back.

The Planner speaks first, then the Executor, alternating until the
termination condition fires (TERMINATE keyword or max-turns limit).

This is the canonical multi-agent comparison point for the thesis:
it uses the same model, same tools, and same benchmarks as the single-agent
AutoGen adapter, but adds a second agent with a distinct role.  Any
performance or energy difference between the two configurations is therefore
attributable to the multi-agent coordination overhead and the division of
labour between Planner and Executor.

Usage
-----
Register as ``autogen_multiagent`` in frameworks/__init__.py.
Config files should set ``agent_pattern: autogen_planner_executor``.
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import threading
import time
import warnings
from typing import Any, Dict, List, Optional

from .base_adapter import BaseAdapter
from .autogen_adapter import _LoopThread, _DEFAULT_MODEL_INFO
from core.models import BenchmarkTask, TaskResult

logger = logging.getLogger(__name__)

warnings.filterwarnings("ignore", message=".*Resolved model mismatch.*", category=UserWarning)
warnings.filterwarnings(
    "ignore",
    category=UserWarning,
    module=r"autogen_agentchat\.agents\._assistant_agent",
)

# Suppress AutoGen's internal error logging for expected CancelledError
logging.getLogger("autogen_core").setLevel(logging.CRITICAL)


class MultiAgentAutoGenAdapter(BaseAdapter):
    """Two-agent Planner + Executor adapter using AutoGen 0.4.x.

    Provides a direct multi-agent comparison point against the single-agent
    AutoGenAdapter.  Both adapters use the same model, tools, and benchmarks;
    the only difference is the number of agents and their role specialisation.
    """

    def __init__(self) -> None:
        self._loop_thread: Optional[_LoopThread] = None
        self._client = None         # shared OpenAIChatCompletionClient
        self._planner = None        # AssistantAgent — plans and delegates
        self._executor = None       # AssistantAgent — executes and reports
        self.trace: List[Dict[str, Any]] = []
        self._config: Dict[str, Any] = {}

    # ---------------------------------------------------------------------- #
    # Initialization                                                           #
    # ---------------------------------------------------------------------- #

    def initialize_agent(self, config: Dict[str, Any]) -> None:
        self._config = config

        warnings.filterwarnings("ignore", message=".*Resolved model mismatch.*",
                                category=UserWarning)
        warnings.filterwarnings("ignore", category=UserWarning,
                                module=r"autogen_agentchat\.agents\._assistant_agent")

        try:
            from autogen_ext.models.openai import OpenAIChatCompletionClient
            from autogen_agentchat.agents import AssistantAgent
        except ImportError as exc:
            raise ImportError(
                "autogen-agentchat / autogen-ext[openai] not installed."
            ) from exc

        if self._loop_thread is None or not self._loop_thread._thread.is_alive():
            self._loop_thread = _LoopThread()
            self._loop_thread.start()

        tools = self._build_tools(config.get("tools", []))
        task_timeout = float(config.get("timeout", 120))

        client_kwargs: Dict[str, Any] = {
            "model": config.get("model", "gpt-4"),
            "api_key": config.get("api_key"),
            "model_info": _DEFAULT_MODEL_INFO,
            "max_tokens": config.get("max_tokens", 4096),
            "temperature": config.get("temperature", 0.0),
            "timeout": max(task_timeout - 20.0, 30.0),
        }
        if config.get("api_base"):
            client_kwargs["base_url"] = config["api_base"]

        async def _create_client():
            return OpenAIChatCompletionClient(**client_kwargs)

        self._client = self._loop_thread.run(_create_client(), timeout=30)
        self._planner, self._executor = self._make_agents(tools)

    def _make_agents(self, tools: List[Any]):
        from autogen_agentchat.agents import AssistantAgent

        planner = AssistantAgent(
            name="planner",
            model_client=self._client,
            tools=None,  # Planner reasons and delegates; Executor uses tools
            system_message=(
                "You are a planning agent. Your role is to:\n"
                "1. Analyse the task carefully.\n"
                "2. Break it into clear, numbered steps.\n"
                "3. Specify which tools the executor should use at each step.\n"
                "4. After the executor reports results, verify the answer and "
                "provide the final response.\n"
                "When the task is complete, end your message with:\n"
                "[ANSWER] <your final answer>\n"
                "Then write TERMINATE on the last line."
            ),
        )

        executor = AssistantAgent(
            name="executor",
            model_client=self._client,
            tools=tools if tools else None,
            system_message=(
                "You are an execution agent. Your role is to:\n"
                "1. Follow the planner's instructions step by step.\n"
                "2. Use the available tools to gather information or compute results.\n"
                "3. Report your findings clearly back to the planner.\n"
                "Do NOT provide a final answer — that is the planner's responsibility."
            ),
        )

        return planner, executor

    def _build_tools(self, tool_names: List[str]) -> List[Any]:
        if not tool_names:
            return []
        try:
            from autogen_core.tools import FunctionTool
            from utils.tool_registry import resolve_tools
            specs = resolve_tools(tool_names)
            return [FunctionTool(s.func, name=s.name, description=s.description)
                    for s in specs.values()]
        except Exception as exc:
            logger.warning("Could not build AutoGen tools: %s", exc)
            return []

    # ---------------------------------------------------------------------- #
    # Task execution                                                           #
    # ---------------------------------------------------------------------- #

    def execute_task(self, task: BenchmarkTask) -> TaskResult:
        if self._planner is None or self._loop_thread is None:
            raise RuntimeError("MultiAgentAutoGenAdapter must be initialized before executing tasks")

        task_timeout = self._config.get("timeout", 120)
        start_time = time.time()

        try:
            result = self._loop_thread.run(
                self._execute_task_async(task),
                timeout=task_timeout + 60,
            )
            return result
        except TimeoutError:
            logger.warning("Task %s hit outer safety timeout (%ss + 60s)", task.id, task_timeout)
            return TaskResult(
                task_id=task.id, output="", success=False, score=0.0,
                num_turns=0, trace=[], latency=time.time() - start_time,
                error=f"Task timed out after {task_timeout}s",
            )
        except Exception as exc:
            logger.exception("MultiAgent execute_task failed for task %s", task.id)
            return TaskResult(
                task_id=task.id, output="", success=False, score=0.0,
                num_turns=0, trace=[], latency=time.time() - start_time,
                error=str(exc),
            )

    async def _execute_task_async(self, task: BenchmarkTask) -> TaskResult:
        from autogen_agentchat.conditions import TextMentionTermination, MaxMessageTermination
        from autogen_agentchat.teams import RoundRobinGroupChat
        from autogen_core import CancellationToken
        import re as _re

        start_time = time.time()
        task_timeout = self._config.get("timeout", 120)
        team: Any = None
        cancel_token = CancellationToken()

        cancel_handle = self._loop_thread._loop.call_later(
            task_timeout,
            cancel_token.cancel,
        )

        try:
            # Allow more turns for multi-agent: planner + executor alternate,
            # so each "round" uses 2 turns.  max_iterations × 2 rounds × 2 agents.
            max_turns = self._config.get("max_iterations", 10) * 4 + 4
            termination = (
                TextMentionTermination("TERMINATE")
                | MaxMessageTermination(max_turns)
            )
            # Both agents in the group; planner speaks first (listed first).
            team = RoundRobinGroupChat(
                [self._planner, self._executor],
                termination_condition=termination,
            )

            result = await team.run(
                task=task.prompt,
                cancellation_token=cancel_token,
            )
            messages = result.messages

            # Build trace from tool-call messages
            self.trace = []
            tool_calls_count = 0
            for msg in messages:
                msg_type = type(msg).__name__
                if "ToolCallRequest" in msg_type:
                    for call in (getattr(msg, "content", []) or []):
                        tool_calls_count += 1
                        self.trace.append({
                            "tool": getattr(call, "name", None),
                            "tool_input": getattr(call, "arguments", None),
                            "observation": None,
                        })
                elif "ToolCallExecution" in msg_type:
                    for res in (getattr(msg, "content", []) or []):
                        for entry in reversed(self.trace):
                            if entry["observation"] is None:
                                entry["observation"] = getattr(res, "content", str(res))
                                break

            def _str(msg) -> str:
                raw = getattr(msg, "content", "") or ""
                return "" if isinstance(raw, list) else str(raw)

            # Extract final answer from planner messages (planner owns the answer)
            output = ""
            for msg in messages:
                if getattr(msg, "source", "") == "planner":
                    raw = _str(msg)
                    if _re.search(r"\[ANSWER\]", raw, _re.IGNORECASE):
                        output = raw.replace("TERMINATE", "").strip()
                        break
            # Fallback: last non-empty message from any source
            if not output:
                for msg in reversed(messages):
                    raw = _str(msg)
                    cleaned = raw.replace("TERMINATE", "").strip()
                    if cleaned:
                        output = cleaned
                        break

            return TaskResult(
                task_id=task.id, output=output, success=False, score=0.0,
                num_turns=len(messages), trace=self.trace,
                latency=time.time() - start_time,
                tokens=sum(len(str(getattr(m, "content", "") or "")) for m in messages) // 4,
                tool_calls=tool_calls_count,
            )

        except asyncio.CancelledError:
            elapsed = time.time() - start_time
            logger.warning("Task %s timed out after %.0fs (multi-agent)", task.id, elapsed)
            return TaskResult(
                task_id=task.id, output="", success=False, score=0.0,
                num_turns=0, trace=[], latency=elapsed,
                error=f"Task timed out after {task_timeout}s",
            )
        except Exception as exc:
            logger.exception("MultiAgent async execution failed for task %s", task.id)
            return TaskResult(
                task_id=task.id, output="", success=False, score=0.0,
                num_turns=0, trace=[], latency=time.time() - start_time,
                error=str(exc),
            )
        finally:
            cancel_handle.cancel()
            if team is not None:
                try:
                    runtime = getattr(team, "_runtime", None)
                    if runtime is not None and hasattr(runtime, "stop"):
                        await runtime.stop()
                except Exception:
                    pass

    # ---------------------------------------------------------------------- #
    # Lifecycle                                                                #
    # ---------------------------------------------------------------------- #

    def get_trace(self) -> List[Dict[str, Any]]:
        return list(self.trace)

    def reset(self) -> None:
        """Clear message history on both agents between tasks."""
        self.trace = []
        if self._loop_thread is None:
            return
        try:
            from autogen_core import CancellationToken
            async def _reset_both():
                if self._planner:
                    await self._planner.on_reset(CancellationToken())
                if self._executor:
                    await self._executor.on_reset(CancellationToken())
            self._loop_thread.run(_reset_both(), timeout=5)
        except Exception as exc:
            logger.warning("MultiAgent reset failed: %s", exc)

    def teardown(self) -> None:
        """Close the shared LLM client and stop the loop thread."""
        self.trace = []
        self._planner = None
        self._executor = None

        if self._loop_thread is not None and self._client is not None:
            async def _close():
                try:
                    close = getattr(self._client, "aclose", None)
                    if close is not None:
                        await close()
                except Exception as exc:
                    logger.debug("Client aclose error: %s", exc)
            try:
                self._loop_thread.run(_close(), timeout=5)
            except Exception:
                pass

        self._client = None
        if self._loop_thread is not None:
            self._loop_thread.stop()
            self._loop_thread = None

"""AutoGen framework adapter.

Supports AutoGen 0.4.x (autogen-agentchat / autogen-ext) as the primary path.
The 0.4.x API is async-first; we bridge to the synchronous BenchmarkRunner
interface via ``asyncio.run()`` (or a running loop if one already exists).
"""
from __future__ import annotations

import asyncio
import logging
import time
import warnings
from typing import Any, Dict, List

from .base_adapter import BaseAdapter
from core.models import BenchmarkTask, TaskResult

logger = logging.getLogger(__name__)

# Suppress AutoGen's "Resolved model mismatch" warning — fires once per task
# for every non-standard model name (qwen3, gpt-oss, llama3.2:3b, etc.).
# The warning is cosmetic: AutoGen falls back to the default model info we
# already supply via _DEFAULT_MODEL_INFO, so behaviour is unaffected.
warnings.filterwarnings("ignore", message="Resolved model mismatch", category=UserWarning)
warnings.filterwarnings("ignore", message=".*Resolved model mismatch.*", category=UserWarning)
# Also suppress via module path in case the filter above doesn't catch it
warnings.filterwarnings(
    "ignore",
    category=UserWarning,
    module=r"autogen_agentchat\.agents\._assistant_agent",
)

# Default model capabilities for non-standard model names.
# AutoGen 0.4.x requires this when the model is not in its built-in registry.
_DEFAULT_MODEL_INFO: Dict[str, Any] = {
    "vision": False,
    "function_calling": True,
    "json_output": True,
    "family": "unknown",
    "structured_output": False,
}


def _run_async(coro):
    """Run a coroutine synchronously, handling already-running event loops."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop is not None and loop.is_running():
        # We're inside an existing event loop (e.g. Jupyter).
        # Use a new thread to avoid blocking.
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(asyncio.run, coro)
            return future.result()
    else:
        return asyncio.run(coro)


def _close_client_sync(client) -> None:
    """Close an AutoGen OpenAIChatCompletionClient synchronously.

    The client holds an httpx AsyncClient internally. If we just set the
    reference to None, Python's GC calls __del__ which tries to schedule
    async cleanup on an already-closed event loop, producing:
        RuntimeError: Event loop is closed

    Fix: run aclose() in a fresh event loop before dropping the reference.
    """
    if client is None:
        return
    try:
        close_coro = getattr(client, "aclose", None) or getattr(client, "close", None)
        if close_coro is not None and asyncio.iscoroutinefunction(close_coro):
            loop = asyncio.new_event_loop()
            try:
                loop.run_until_complete(close_coro())
            finally:
                loop.close()
    except Exception as exc:
        logger.debug("AutoGen client close error (harmless): %s", exc)


class AutoGenAdapter(BaseAdapter):
    """Adapter for Microsoft AutoGen 0.4.x framework."""

    def __init__(self) -> None:
        self._client = None         # OpenAIChatCompletionClient
        self._agent = None          # AssistantAgent
        self.trace: List[Dict[str, Any]] = []
        self._config: Dict[str, Any] = {}

    # ---------------------------------------------------------------------- #
    # Initialization                                                           #
    # ---------------------------------------------------------------------- #

    def initialize_agent(self, config: Dict[str, Any]) -> None:
        self._config = config

        try:
            from autogen_ext.models.openai import OpenAIChatCompletionClient
        except ImportError as exc:
            raise ImportError(
                "autogen-ext[openai] not installed. "
                "Install with: pip install autogen-agentchat autogen-ext[openai]"
            ) from exc

        try:
            from autogen_agentchat.agents import AssistantAgent
        except ImportError as exc:
            raise ImportError(
                "autogen-agentchat not installed. "
                "Install with: pip install autogen-agentchat autogen-ext[openai]"
            ) from exc

        # Build tool list from the tool registry
        tools = self._build_tools(config.get("tools", []))

        client_kwargs: Dict[str, Any] = {
            "model": config.get("model", "gpt-4"),
            "api_key": config.get("api_key"),
            "model_info": _DEFAULT_MODEL_INFO,
            "max_tokens": config.get("max_tokens", 4096),
            "temperature": config.get("temperature", 0.0),
        }
        if config.get("api_base"):
            client_kwargs["base_url"] = config["api_base"]

        self._client = OpenAIChatCompletionClient(**client_kwargs)
        self._agent = AssistantAgent(
            name="assistant",
            model_client=self._client,
            tools=tools if tools else None,
            system_message=(
                "You are a helpful assistant. Use the available tools when needed. "
                "When solving math problems, always end your response with:\n"
                "[ANSWER] <your final answer>\n"
                "When answering questions, always end with:\n"
                "[ANSWER] <your answer>\n"
                "Reply with TERMINATE after providing your answer."
            ),
        )

    def _build_tools(self, tool_names: List[str]) -> List[Any]:
        """Convert tool registry entries to AutoGen FunctionTool objects."""
        if not tool_names:
            return []
        try:
            from autogen_core.tools import FunctionTool
            from utils.tool_registry import resolve_tools
            tool_specs = resolve_tools(tool_names)
            return [
                FunctionTool(spec.func, name=spec.name, description=spec.description)
                for spec in tool_specs.values()
            ]
        except Exception as exc:
            logger.warning("Could not build AutoGen tools: %s", exc)
            return []

    # ---------------------------------------------------------------------- #
    # Task execution                                                           #
    # ---------------------------------------------------------------------- #

    def execute_task(self, task: BenchmarkTask) -> TaskResult:
        if self._agent is None:
            raise RuntimeError("AutoGenAdapter must be initialized before executing tasks")
        return _run_async(self._execute_task_async(task))

    async def _execute_task_async(self, task: BenchmarkTask) -> TaskResult:
        from autogen_agentchat.conditions import TextMentionTermination, MaxMessageTermination
        from autogen_agentchat.teams import RoundRobinGroupChat

        start_time = time.time()
        task_timeout = self._config.get("timeout", 120)

        try:
            max_turns = self._config.get("max_iterations", 10) * 2 + 2
            termination = (
                TextMentionTermination("TERMINATE")
                | MaxMessageTermination(max_turns)
            )
            team = RoundRobinGroupChat([self._agent], termination_condition=termination)

            result = await asyncio.wait_for(
                team.run(task=task.prompt),
                timeout=task_timeout,
            )
            messages = result.messages

            # Build trace from message list
            self.trace = []
            tool_calls_count = 0
            for msg in messages:
                msg_type = type(msg).__name__
                if "ToolCallRequest" in msg_type:
                    calls = getattr(msg, "content", [])
                    for call in (calls if isinstance(calls, list) else []):
                        tool_calls_count += 1
                        self.trace.append({
                            "tool": getattr(call, "name", None),
                            "tool_input": getattr(call, "arguments", None),
                            "observation": None,
                        })
                elif "ToolCallExecution" in msg_type:
                    results = getattr(msg, "content", [])
                    for res in (results if isinstance(results, list) else []):
                        for entry in reversed(self.trace):
                            if entry["observation"] is None:
                                entry["observation"] = getattr(res, "content", str(res))
                                break

            import re as _re

            def _content_as_str(msg) -> str:
                raw = getattr(msg, "content", "") or ""
                if isinstance(raw, list):
                    return ""
                return str(raw)

            output = ""
            for msg in messages:
                if getattr(msg, "source", "") == "assistant":
                    raw = _content_as_str(msg)
                    m = _re.search(r"\[ANSWER\]\s*(.+?)(?:\n|TERMINATE|$)", raw, _re.IGNORECASE)
                    if m:
                        output = raw.replace("TERMINATE", "").strip()
                        break
            if not output:
                for msg in reversed(messages):
                    if getattr(msg, "source", "") == "assistant":
                        raw = _content_as_str(msg)
                        output = raw.replace("TERMINATE", "").strip()
                        if output:
                            break

            return TaskResult(
                task_id=task.id,
                output=output,
                success=False,
                score=0.0,
                num_turns=len(messages),
                trace=self.trace,
                latency=time.time() - start_time,
                tokens=self._estimate_tokens(messages),
                tool_calls=tool_calls_count,
            )

        except (asyncio.TimeoutError, TimeoutError):
            # Task exceeded the per-task timeout — expected for hard problems.
            # Log as WARNING (not ERROR) since this is handled gracefully.
            logger.warning("Task %s timed out after %ss", task.id, task_timeout)
            return TaskResult(
                task_id=task.id,
                output="",
                success=False,
                score=0.0,
                num_turns=0,
                trace=[],
                latency=time.time() - start_time,
                error=f"Task timed out after {task_timeout}s",
            )

        except asyncio.CancelledError:
            logger.warning("Task %s was cancelled", task.id)
            return TaskResult(
                task_id=task.id,
                output="",
                success=False,
                score=0.0,
                num_turns=0,
                trace=[],
                latency=time.time() - start_time,
                error="Task cancelled",
            )

        except Exception as exc:
            logger.exception("AutoGen execution failed for task %s", task.id)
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
        """Clear per-task state between tasks.

        AutoGen's AssistantAgent accumulates message history internally.
        Rebuild the agent from scratch to prevent context bleed between tasks.
        """
        self.trace = []
        if self._config and self._client is not None:
            try:
                from autogen_agentchat.agents import AssistantAgent
                tools = self._build_tools(self._config.get("tools", []))
                self._agent = AssistantAgent(
                    name="assistant",
                    model_client=self._client,
                    tools=tools if tools else None,
                    system_message=(
                        "You are a helpful assistant. Use the available tools when needed. "
                        "When solving math problems, always end your response with:\n"
                        "[ANSWER] <your final answer>\n"
                        "When answering questions, always end with:\n"
                        "[ANSWER] <your answer>\n"
                        "Reply with TERMINATE after providing your answer."
                    ),
                )
            except Exception as exc:
                logger.warning("AutoGen agent reset failed: %s", exc)

    def teardown(self) -> None:
        """Release agent resources at the end of a trial.

        Explicitly closes the httpx async client before dropping the reference.
        Without this, the GC calls __del__ which tries to schedule async
        cleanup on an already-closed event loop, producing:
            RuntimeError: Event loop is closed
        """
        self.trace = []
        self._agent = None
        _close_client_sync(self._client)
        self._client = None

    # ---------------------------------------------------------------------- #
    # Helpers                                                                  #
    # ---------------------------------------------------------------------- #

    def _estimate_tokens(self, messages: list) -> int:
        total_chars = sum(len(str(getattr(m, "content", "") or "")) for m in messages)
        return total_chars // 4

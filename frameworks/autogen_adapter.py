"""AutoGen framework adapter.

Supports AutoGen 0.4.x (autogen-agentchat / autogen-ext) as the primary path.

Async/sync bridge design
------------------------
AutoGen's OpenAIChatCompletionClient wraps an httpx.AsyncClient whose
connection pool is bound to the event loop that is *running* when the first
HTTP request is made.  The naive approach of calling ``asyncio.run()`` once
per task creates a new event loop for each call and closes it afterwards.
On the second task the httpx pool is still bound to the first (now-closed)
loop and hangs indefinitely waiting for it.

The correct fix is to run **one persistent event loop** for the entire
lifetime of the adapter — from ``initialize_agent`` through ``teardown`` —
and dispatch every coroutine to that loop from the synchronous caller.

Implementation: a dedicated daemon thread owns the event loop.  The
synchronous ``execute_task`` posts work via ``asyncio.run_coroutine_threadsafe``
and blocks on the ``concurrent.futures.Future`` result with a wall-clock
timeout.  This keeps the httpx connection pool on a single, never-closed loop
for its entire lifetime.

Runtime lifecycle
-----------------
AutoGen's ``SingleThreadedAgentRuntime`` (owned by ``RoundRobinGroupChat``)
is not safe to reuse after a ``CancelledError`` or ``APITimeoutError``.
When ``asyncio.wait_for`` cancels the team coroutine, the runtime's internal
queue can end up with ``task_done()`` called too many times, and dangling
``RunContext._run()`` tasks accumulate on the event loop.

Fix: create a fresh ``RoundRobinGroupChat`` (and therefore a fresh runtime)
for every task, and explicitly call ``runtime.stop()`` in a ``finally`` block
after each task — whether it succeeded, timed out, or raised an exception.

HTTP timeout alignment
----------------------
``OpenAIChatCompletionClient`` accepts a ``timeout`` parameter that sets the
httpx read timeout for each API call.  Without it, the openai SDK default
(600 s) applies.  For models with extended chain-of-thought (qwen3), a single
inference can take 300+ seconds.  If the HTTP call outlives our
``asyncio.wait_for`` deadline, ``APITimeoutError`` is raised *inside*
AutoGen's runtime message handler, which corrupts the queue state.

Fix: set ``timeout`` on the client to match the per-task budget so the HTTP
call fails cleanly before ``asyncio.wait_for`` fires.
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
from core.models import BenchmarkTask, TaskResult

logger = logging.getLogger(__name__)

# Suppress AutoGen's internal error logging for CancelledError during task
# cancellation.  When CancellationToken fires, AutoGen's _on_message handler
# logs the resulting CancelledError at ERROR level with a full traceback.
# This is expected behaviour (it's the cancellation propagating through the
# async stack to the blocking network read), not a real error.
logging.getLogger("autogen_core").setLevel(logging.CRITICAL)

# ---------------------------------------------------------------------------
# Warning suppression
# ---------------------------------------------------------------------------
# AutoGen fires "Resolved model mismatch" once per LLM call for every model
# name not in its built-in registry (qwen3, gpt-oss, llama3.2:3b, ...).
# The warning is cosmetic — we already supply _DEFAULT_MODEL_INFO so AutoGen
# uses the correct capabilities regardless.
warnings.filterwarnings("ignore", message=".*Resolved model mismatch.*", category=UserWarning)
warnings.filterwarnings(
    "ignore",
    category=UserWarning,
    module=r"autogen_agentchat\.agents\._assistant_agent",
)

# ---------------------------------------------------------------------------
# Default model capabilities
# ---------------------------------------------------------------------------
_DEFAULT_MODEL_INFO: Dict[str, Any] = {
    "vision": False,
    "function_calling": True,
    "json_output": True,
    "family": "unknown",
    "structured_output": False,
}


# ---------------------------------------------------------------------------
# Persistent event-loop thread
# ---------------------------------------------------------------------------

class _LoopThread:
    """A daemon thread that owns a single asyncio event loop.

    All coroutines submitted via ``run()`` execute on this loop.  Because the
    loop is never closed between tasks, any async client (httpx, AutoGen's
    OpenAIChatCompletionClient) that binds to it on first use remains valid
    for the entire lifetime of the adapter.
    """

    def __init__(self) -> None:
        self._loop: asyncio.AbstractEventLoop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._run_forever,
            daemon=True,
            name="autogen-event-loop",
        )

    def start(self) -> None:
        self._thread.start()
        # Wait until the loop is actually running before returning.
        ready = threading.Event()
        self._loop.call_soon_threadsafe(ready.set)
        ready.wait(timeout=5)

    def _run_forever(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    def run(self, coro, timeout: float = 120) -> Any:
        """Submit *coro* to the loop thread and block until done or timeout.

        Raises ``TimeoutError`` if *timeout* seconds elapse before the
        coroutine completes.  Any exception raised inside the coroutine is
        re-raised here.
        """
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        try:
            return future.result(timeout=timeout)
        except concurrent.futures.TimeoutError:
            future.cancel()
            raise TimeoutError(f"Coroutine timed out after {timeout}s")

    def stop(self) -> None:
        """Stop the event loop and join the thread."""
        if self._loop.is_running():
            self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=3)


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------

class AutoGenAdapter(BaseAdapter):
    """Adapter for Microsoft AutoGen 0.4.x framework."""

    def __init__(self) -> None:
        self._loop_thread: Optional[_LoopThread] = None
        self._client = None       # OpenAIChatCompletionClient
        self._agent = None        # AssistantAgent
        self.trace: List[Dict[str, Any]] = []
        self._config: Dict[str, Any] = {}

    # ---------------------------------------------------------------------- #
    # Initialization                                                           #
    # ---------------------------------------------------------------------- #

    def initialize_agent(self, config: Dict[str, Any]) -> None:
        """Start the event-loop thread and create the LLM client inside it."""
        self._config = config

        # Re-apply warning suppression — autogen registers warnings after import.
        warnings.filterwarnings("ignore", message=".*Resolved model mismatch.*",
                                category=UserWarning)
        warnings.filterwarnings("ignore", category=UserWarning,
                                module=r"autogen_agentchat\.agents\._assistant_agent")

        try:
            from autogen_ext.models.openai import OpenAIChatCompletionClient
            from autogen_agentchat.agents import AssistantAgent
        except ImportError as exc:
            raise ImportError(
                "autogen-agentchat / autogen-ext[openai] not installed. "
                "Install with: pip install autogen-agentchat autogen-ext[openai]"
            ) from exc

        # Start the persistent loop thread.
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
            # Set the HTTP-level timeout slightly under the per-task budget so
            # the HTTP call fails cleanly (openai.APITimeoutError) before
            # asyncio.wait_for fires its CancelledError.  This gives AutoGen's
            # runtime a chance to handle the error gracefully rather than
            # receiving a CancelledError mid-queue-operation.
            "timeout": max(task_timeout - 20.0, 30.0),
        }
        if config.get("api_base"):
            client_kwargs["base_url"] = config["api_base"]

        # Create the client *inside* the loop thread so httpx binds to it.
        async def _create_client():
            return OpenAIChatCompletionClient(**client_kwargs)

        self._client = self._loop_thread.run(_create_client(), timeout=30)
        self._agent = self._make_agent(tools)

    def _make_agent(self, tools: List[Any]) -> Any:
        from autogen_agentchat.agents import AssistantAgent
        return AssistantAgent(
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
        if self._agent is None or self._loop_thread is None:
            raise RuntimeError("AutoGenAdapter must be initialized before executing tasks")

        task_timeout = self._config.get("timeout", 120)
        start_time = time.time()

        try:
            # Outer timeout is task_timeout + 60s — a safety net for cases
            # where the CancellationToken-based inner timeout doesn't fire
            # (e.g. the loop thread itself is stuck).  Normal timeouts are
            # handled inside _execute_task_async via CancellationToken.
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
            logger.exception("AutoGen execute_task failed for task %s", task.id)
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

        # Schedule cancellation via the token after task_timeout seconds.
        # This uses AutoGen's own cancellation mechanism rather than
        # asyncio.wait_for, which sends a raw CancelledError into the middle
        # of the runtime's _process_publish coroutine and causes it to call
        # task_done() twice (once in the finally block, once from runtime.stop()).
        cancel_handle = self._loop_thread._loop.call_later(
            task_timeout,
            cancel_token.cancel,
        )

        try:
            max_turns = self._config.get("max_iterations", 10) * 2 + 2
            termination = (
                TextMentionTermination("TERMINATE")
                | MaxMessageTermination(max_turns)
            )
            # Fresh team = fresh SingleThreadedAgentRuntime for every task.
            team = RoundRobinGroupChat([self._agent], termination_condition=termination)

            result = await team.run(
                task=task.prompt,
                cancellation_token=cancel_token,
            )
            messages = result.messages

            # Build tool-call trace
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

            output = ""
            for msg in messages:
                if getattr(msg, "source", "") == "assistant":
                    raw = _str(msg)
                    if _re.search(r"\[ANSWER\]", raw, _re.IGNORECASE):
                        output = raw.replace("TERMINATE", "").strip()
                        break
            if not output:
                for msg in reversed(messages):
                    if getattr(msg, "source", "") == "assistant":
                        raw = _str(msg)
                        output = raw.replace("TERMINATE", "").strip()
                        if output:
                            break

            return TaskResult(
                task_id=task.id, output=output, success=False, score=0.0,
                num_turns=len(messages), trace=self.trace,
                latency=time.time() - start_time,
                tokens=self._estimate_tokens(messages),
                tool_calls=tool_calls_count,
            )

        except asyncio.CancelledError:
            # Fired when cancel_token.cancel() propagates through the runtime.
            elapsed = time.time() - start_time
            if elapsed >= task_timeout - 1:
                logger.warning("Task %s timed out after %.0fs", task.id, elapsed)
                error_msg = f"Task timed out after {task_timeout}s"
            else:
                logger.warning("Task %s was cancelled after %.0fs", task.id, elapsed)
                error_msg = "Task cancelled"
            return TaskResult(
                task_id=task.id, output="", success=False, score=0.0,
                num_turns=0, trace=[], latency=elapsed,
                error=error_msg,
            )
        except Exception as exc:
            logger.exception("AutoGen async execution failed for task %s", task.id)
            return TaskResult(
                task_id=task.id, output="", success=False, score=0.0,
                num_turns=0, trace=[], latency=time.time() - start_time,
                error=str(exc),
            )
        finally:
            # Cancel the timer if the task finished before the deadline.
            cancel_handle.cancel()
            # Stop the team's runtime to drain any pending asyncio tasks.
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
        """Clear the agent's model context between tasks.

        Calls ``AssistantAgent.on_reset()`` which clears the accumulated
        message history via ``model_context.clear()``.  This is the correct
        API for clearing per-conversation state without rebuilding the agent
        object or creating new objects that could bind to a different loop.
        """
        self.trace = []
        if self._agent is None or self._loop_thread is None:
            return
        try:
            from autogen_core import CancellationToken
            self._loop_thread.run(
                self._agent.on_reset(CancellationToken()),
                timeout=5,
            )
        except Exception as exc:
            logger.warning("AutoGen agent reset failed: %s", exc)

    def teardown(self) -> None:
        """Close the LLM client cleanly inside the loop, then stop the thread.

        Closing the client *inside* the loop it was created on lets httpx drain
        its connection pool gracefully without 'Event loop is closed' errors.
        """
        self.trace = []
        self._agent = None

        if self._loop_thread is not None and self._client is not None:
            async def _close():
                try:
                    close = getattr(self._client, "aclose", None)
                    if close is not None:
                        await close()
                except Exception as exc:
                    logger.debug("Client aclose error (harmless): %s", exc)

            try:
                self._loop_thread.run(_close(), timeout=5)
            except Exception:
                pass  # best-effort close

        self._client = None

        if self._loop_thread is not None:
            self._loop_thread.stop()
            self._loop_thread = None

    # ---------------------------------------------------------------------- #
    # Helpers                                                                  #
    # ---------------------------------------------------------------------- #

    def _estimate_tokens(self, messages: list) -> int:
        return sum(len(str(getattr(m, "content", "") or "")) for m in messages) // 4

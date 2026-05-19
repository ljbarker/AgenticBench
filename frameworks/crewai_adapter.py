"""CrewAI framework adapter.

Uses a single-agent crew (one Agent + one Task per benchmark task) to keep
execution comparable to the LangChain and AutoGen single-agent setups.

Requires crewai >= 0.80.0:
    pip install 'crewai>=0.80.0'
"""
from __future__ import annotations

import concurrent.futures
import logging
import time
from typing import Any, Dict, List

from .base_adapter import BaseAdapter
from core.models import BenchmarkTask, TaskResult
from utils.tool_registry import resolve_tools

logger = logging.getLogger(__name__)

# Guard all crewai imports so a missing install gives a clear error message.
try:
    import crewai  # noqa: F401 — presence check only
    _CREWAI_AVAILABLE = True
except ImportError:
    _CREWAI_AVAILABLE = False


def _require_crewai() -> None:
    if not _CREWAI_AVAILABLE:
        raise ImportError(
            "crewai is not installed. "
            "Install with: pip install 'crewai>=0.80.0'"
        )


class CrewAIAdapter(BaseAdapter):
    """Adapter for the CrewAI multi-agent orchestration framework.

    Public attributes (used by tests and external code):
      ``trace``   — list of trace dicts from the last task execution
    """

    def __init__(self) -> None:
        self._llm = None
        self._crewai_tools: list = []   # built once at initialize_agent time
        self._config: Dict[str, Any] = {}
        self.trace: List[Dict[str, Any]] = []

    # ---------------------------------------------------------------------- #
    # Initialization                                                           #
    # ---------------------------------------------------------------------- #

    def initialize_agent(self, config: Dict[str, Any]) -> None:
        """Create the LangChain LLM and resolve tools that CrewAI will use."""
        _require_crewai()

        try:
            from langchain_openai import ChatOpenAI
        except ImportError as exc:
            raise ImportError(
                "langchain-openai is not installed. "
                "Install with: pip install langchain-openai"
            ) from exc

        self._config = config
        self._llm = ChatOpenAI(
            model=config.get("model", "gpt-4"),
            temperature=config.get("temperature", 0.7),
            api_key=config.get("api_key"),
            base_url=config.get("api_base") or None,
        )

        # Build tools once at initialization — not on every task execution.
        # This catches tool resolution errors early and avoids repeated overhead.
        from langchain_core.tools import StructuredTool
        tool_specs = resolve_tools(config.get("tools", []))
        self._crewai_tools = [
            StructuredTool.from_function(
                func=spec.func,
                name=spec.name,
                description=spec.description,
            )
            for spec in tool_specs.values()
        ]

    # ---------------------------------------------------------------------- #
    # Task execution                                                           #
    # ---------------------------------------------------------------------- #

    def execute_task(self, task: BenchmarkTask) -> TaskResult:
        """Execute a single benchmark task using a single-agent CrewAI crew."""
        if self._llm is None:
            raise RuntimeError(
                "CrewAIAdapter must be initialized before executing tasks"
            )

        _require_crewai()

        from crewai import Agent, Crew, Task as CrewTask

        start_time = time.time()
        timeout = self._config.get("timeout", 120)

        # Use pre-built tools from initialize_agent (not rebuilt per task).
        crewai_tools = self._crewai_tools

        def _kickoff() -> Any:
            # A fresh Agent is created per task to ensure no state leakage
            # between tasks (ABC checklist T.4).
            agent = Agent(
                role="Research Assistant",
                goal="Complete the assigned task accurately",
                backstory="You are a helpful AI assistant.",
                llm=self._llm,
                tools=crewai_tools,
                verbose=False,
                allow_delegation=False,
            )
            crew_task = CrewTask(
                description=task.prompt,
                expected_output="A clear, direct answer",
                agent=agent,
            )
            crew = Crew(
                agents=[agent],
                tasks=[crew_task],
                verbose=False,
            )
            return crew.kickoff()

        try:
            executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            future = executor.submit(_kickoff)
            executor.shutdown(wait=False)

            try:
                result = future.result(timeout=timeout)
            except concurrent.futures.TimeoutError:
                logger.warning("Task %s timed out after %ss", task.id, timeout)
                future.cancel()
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

            # Extract the text output from CrewOutput.
            output = _extract_output(result)

            return TaskResult(
                task_id=task.id,
                output=output,
                success=False,
                score=0.0,
                num_turns=1,
                trace=list(self.trace),
                latency=time.time() - start_time,
                tokens=len(output) // 4,
                tool_calls=0,
            )

        except Exception as exc:
            logger.exception("CrewAI execution failed for task %s", task.id)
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
        """Clear per-task trace between tasks; preserve the LLM and tools.

        CrewAI creates a fresh Agent per task inside _kickoff(), so there is
        no persistent agent state to clear here beyond the trace list.
        """
        self.trace = []

    def teardown(self) -> None:
        """Release resources at the end of a trial."""
        self.trace = []
        self._crewai_tools = []
        self._llm = None


# --------------------------------------------------------------------------- #
# Helpers                                                                      #
# --------------------------------------------------------------------------- #

def _extract_output(result: Any) -> str:
    """Extract a plain-text string from a CrewAI CrewOutput object.

    Tries, in order:
      1. str(result)          — CrewOutput.__str__ usually returns the final answer
      2. result.raw           — raw string attribute (crewai >= 0.80)
      3. result.tasks_output[0].raw  — first task's raw output
    """
    # 1. str() conversion
    try:
        text = str(result)
        if text and text not in ("<CrewOutput>", "None", ""):
            return text
    except Exception:
        pass

    # 2. .raw attribute
    try:
        raw = getattr(result, "raw", None)
        if raw:
            return str(raw)
    except Exception:
        pass

    # 3. tasks_output[0].raw
    try:
        tasks_output = getattr(result, "tasks_output", None)
        if tasks_output:
            first = tasks_output[0]
            raw = getattr(first, "raw", None)
            if raw:
                return str(raw)
    except Exception:
        pass

    return ""

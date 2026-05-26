"""CrewAI framework adapter.

Uses a single-agent crew (one Agent + one Task per benchmark task) to keep
execution comparable to the LangChain and AutoGen single-agent setups.

Requires crewai >= 1.0.0:
    pip install 'crewai>=1.0.0'

CrewAI 1.x uses its own native LLM wrapper (crewai.LLM) and tool base class
(crewai.tools.BaseTool) rather than LangChain objects.
"""
from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional, Type

from .base_adapter import BaseAdapter
from core.models import BenchmarkTask, TaskResult
from utils.tool_registry import TOOL_REGISTRY

logger = logging.getLogger(__name__)

# Disable CrewAI's interactive tracing prompt — it blocks automated runs.
import os as _os
_os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")

# Suppress litellm's startup warnings about optional AWS/SageMaker dependencies.
# These fire because litellm tries to pre-load boto3/botocore response shapes at
# import time. We don't use AWS backends; the warnings are noise.
# LITELLM_LOG=ERROR suppresses INFO/WARNING-level startup messages globally.
_os.environ.setdefault("LITELLM_LOG", "ERROR")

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
            "Install with: pip install 'crewai>=1.0.0'"
        )


def _make_crewai_tools(tool_names: List[str]) -> List[Any]:
    """Convert AgenticBench ToolSpec entries to CrewAI 1.x BaseTool subclasses.

    CrewAI 1.x requires tools to be instances of crewai.tools.BaseTool.
    We create a concrete subclass for each tool using a factory function
    so that Pydantic v2 can properly inspect the class definition.
    """
    if not tool_names:
        return []

    try:
        from crewai.tools import BaseTool
        from pydantic import BaseModel, Field
    except ImportError as exc:
        raise ImportError("crewai[tools] not installed") from exc

    crewai_tools = []
    for name in tool_names:
        if name not in TOOL_REGISTRY:
            logger.warning("Tool '%s' not in registry — skipping for CrewAI", name)
            continue
        spec = TOOL_REGISTRY[name]
        tool = _build_crewai_tool(spec.name, spec.description, spec.func, BaseTool, BaseModel, Field)
        if tool is not None:
            crewai_tools.append(tool)

    return crewai_tools


def _build_crewai_tool(tool_name: str, tool_desc: str, tool_func, BaseTool, BaseModel, Field):
    """Build a single CrewAI BaseTool instance using a proper class definition."""
    try:
        class _ToolInput(BaseModel):
            query: str = Field(description="Input query or expression for the tool")

        class _AgenticBenchTool(BaseTool):
            name: str = tool_name
            description: str = tool_desc
            args_schema: type = _ToolInput

            def _run(self, query: str) -> str:
                return tool_func(query)

        return _AgenticBenchTool()
    except Exception as exc:
        logger.warning("Could not create CrewAI tool '%s': %s", tool_name, exc)
        return None


class CrewAIAdapter(BaseAdapter):
    """Adapter for the CrewAI multi-agent orchestration framework (v1.x).

    Uses a single-agent crew (one Agent + one Task per benchmark task) to keep
    execution comparable to the LangChain and AutoGen single-agent setups.

    Public attributes:
      ``trace``   — list of trace dicts from the last task execution
    """

    def __init__(self) -> None:
        self._llm = None          # crewai.LLM instance
        self._config: Dict[str, Any] = {}
        self.trace: List[Dict[str, Any]] = []

    # ---------------------------------------------------------------------- #
    # Initialization                                                           #
    # ---------------------------------------------------------------------- #

    def initialize_agent(self, config: Dict[str, Any]) -> None:
        """Create the CrewAI LLM wrapper."""
        _require_crewai()

        try:
            from crewai import LLM
        except ImportError as exc:
            raise ImportError(
                "crewai is not installed or outdated. "
                "Install with: pip install 'crewai>=1.0.0'"
            ) from exc

        self._config = config
        model_name = config.get("model", "gpt-4")
        api_base = config.get("api_base") or None
        api_key = config.get("api_key") or "ollama"

        # CrewAI 1.x uses LiteLLM under the hood. For OpenAI-compatible
        # endpoints (Ollama, custom API), prefix the model with "openai/".
        # For standard OpenAI models, use the name as-is.
        if api_base and "openai.com" not in api_base:
            litellm_model = f"openai/{model_name}"
        else:
            litellm_model = model_name

        self._llm = LLM(
            model=litellm_model,
            base_url=api_base,
            api_key=api_key,
            temperature=config.get("temperature", 0.0),
            max_tokens=config.get("max_tokens", 4096),
        )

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
        timeout = self._config.get("timeout", 180)

        # Build native CrewAI tools
        tool_names = self._config.get("tools", [])
        crewai_tools = _make_crewai_tools(tool_names)

        def _kickoff() -> Any:
            agent = Agent(
                role="Research Assistant",
                goal="Complete the assigned task accurately and concisely",
                backstory=(
                    "You are a helpful AI assistant with access to tools. "
                    "You always provide clear, direct answers."
                ),
                llm=self._llm,
                tools=crewai_tools,
                verbose=False,
                allow_delegation=False,
                max_iter=self._config.get("max_iterations", 8),
            )
            crew_task = CrewTask(
                description=task.prompt,
                expected_output=(
                    "A clear, direct answer. "
                    "For math/reasoning tasks, end with [ANSWER] <answer>. "
                    "For code tasks, provide the implementation after [CODE]."
                ),
                agent=agent,
            )
            crew = Crew(
                agents=[agent],
                tasks=[crew_task],
                verbose=False,
            )
            return crew.kickoff()

        try:
            import threading
            result_holder: list = []
            error_holder: list = []

            def _run_kickoff():
                try:
                    result_holder.append(_kickoff())
                except Exception as exc:
                    error_holder.append(exc)

            # Use a daemon thread so it doesn't block process exit if it hangs.
            t = threading.Thread(target=_run_kickoff, daemon=True)
            t.start()
            t.join(timeout=timeout)

            if t.is_alive():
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

            result = result_holder[0] if result_holder else None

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
        """Clear per-task trace between tasks; preserve the LLM."""
        self.trace = []

    def teardown(self) -> None:
        """Release resources at the end of a trial."""
        self.trace = []
        self._llm = None


# --------------------------------------------------------------------------- #
# Helpers                                                                      #
# --------------------------------------------------------------------------- #

def _extract_output(result: Any) -> str:
    """Extract a plain-text string from a CrewAI CrewOutput object.

    Tries, in order:
      1. result.raw           — raw string attribute (crewai >= 1.0)
      2. str(result)          — CrewOutput.__str__
      3. result.tasks_output[0].raw  — first task's raw output
    """
    # 1. .raw attribute (most reliable in crewai 1.x)
    try:
        raw = getattr(result, "raw", None)
        if raw and str(raw) not in ("None", ""):
            return str(raw)
    except Exception:
        pass

    # 2. str() conversion
    try:
        text = str(result)
        if text and text not in ("<CrewOutput>", "None", ""):
            return text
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

"""AutoGen framework adapter."""
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

from .base_adapter import BaseAdapter
from core.models import BenchmarkTask, TaskResult


class AutoGenAdapter(BaseAdapter):
    """Adapter for Microsoft AutoGen framework."""

    def __init__(self):
        self.assistant = None
        self.user_proxy = None
        self.trace: List[Dict[str, Any]] = []

    def initialize_agent(self, config: Dict[str, Any]) -> None:
        try:
            from autogen import AssistantAgent, UserProxyAgent
        except ImportError as exc:
            raise ImportError("AutoGen not installed. Install with: pip install pyautogen") from exc

        llm_config = {
            "model": config.get("model", "gpt-4"),
            "api_key": config.get("api_key"),
            "temperature": config.get("temperature", 0.7),
        }
        if config.get("api_base"):
            llm_config["base_url"] = config["api_base"]

        self.assistant = AssistantAgent(name="assistant", llm_config=llm_config)

        # work_dir must be an existing directory on all platforms; use a
        # per-process temp directory so parallel runs don't collide and the
        # path is always valid on Windows, macOS, and Linux.
        work_dir = Path(tempfile.gettempdir()) / "agenticbench_autogen"
        work_dir.mkdir(parents=True, exist_ok=True)

        self.user_proxy = UserProxyAgent(
            name="user_proxy",
            human_input_mode="NEVER",
            code_execution_config={
                "use_docker": False,
                "work_dir": str(work_dir),
            },
        )

    def execute_task(self, task: BenchmarkTask) -> TaskResult:
        if self.assistant is None or self.user_proxy is None:
            raise RuntimeError("AutoGenAdapter must be initialized before executing tasks")

        start_time = time.time()
        try:
            self.user_proxy.initiate_chat(self.assistant, message=task.prompt)
            messages = list(self.user_proxy.chat_messages.get(self.assistant, []))
            self.trace = messages
            final_response = messages[-1].get("content", "") if messages else ""
            return TaskResult(
                task_id=task.id,
                output=final_response,
                success=False,
                score=0.0,
                num_turns=len(messages),
                trace=messages,
                latency=time.time() - start_time,
                tokens=self._estimate_tokens(messages),
                tool_calls=self._count_tool_calls(messages),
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
        if self.user_proxy is not None:
            self.user_proxy.reset()

    def _estimate_tokens(self, messages: List[Dict[str, Any]]) -> int:
        total_chars = sum(len(message.get("content", "") or "") for message in messages)
        return total_chars // 4

    def _count_tool_calls(self, messages: List[Dict[str, Any]]) -> int:
        return sum(1 for message in messages if message.get("role") in {"function", "tool"})
